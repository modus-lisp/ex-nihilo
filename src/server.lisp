;;;; server.lisp — OpenAI's image API in front of GENERATE, on cl-transport/http-server
;;;; and illatio's RESPOND; and the ex-nihilo command, MAIN.
;;;;
;;;;   GET  /health                 -> {"status":"ok"}
;;;;   GET  /v1/models              -> the one model
;;;;   POST /v1/images/generations  -> {"created":..., "data":[{"b64_json":...}, ...]}
;;;;   GET  /                       -> a page to try it from a browser
;;;;
;;;; The request's fields: prompt (required); size "WxH" (default
;;;; 1024x1024, sides multiples of 16 from 256 to 2048, at most 1536x1024's
;;;; pixels; "auto" is the default); n, 1 to 4 pictures; response_format
;;;; "b64_json" (default) or "url" (a data: URL); background "transparent"
;;;; for RGBA rather than RGB; and, beyond OpenAI's, seed (n pictures take
;;;; seed, seed + 1, ...; random when absent).  model, quality, style and
;;;; output_format (png only) are accepted and otherwise ignored.  One
;;;; picture at a time: the GPU is one engine's.

(in-package #:ex-nihilo)

(defparameter *model-id* "qwen-image-2.1-turbo")
(defparameter +max-pixels+ (* 1536 1024))

(defvar *engine* nil)
(defvar *gpu-lock* (sb-thread:make-mutex :name "ex-nihilo engine"))

(defvar *on-gpu* (lambda (fn) (sb-thread:with-mutex (*gpu-lock*) (funcall fn)))
  "How a request's pictures get the GPU: a function called with a thunk.
   Alone, a lock; in illatio's server, its devices lent (tenant.lisp).")

;;; --- base64 -----------------------------------------------------------------

(defparameter +base64+ "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")

(defun base64-encode (octets)
  (let* ((n (length octets)) (out (make-string (* 4 (ceiling n 3)) :initial-element #\=)))
    (loop for i from 0 below n by 3
          for o from 0 by 4
          do (let* ((k (min 3 (- n i)))
                    (w (logior (ash (aref octets i) 16)
                               (if (> k 1) (ash (aref octets (+ i 1)) 8) 0)
                               (if (> k 2) (aref octets (+ i 2)) 0))))
               (dotimes (j (1+ k))
                 (setf (char out (+ o j)) (char +base64+ (ldb (byte 6 (- 18 (* 6 j))) w))))))
    out))

;;; --- requests -----------------------------------------------------------------

(define-condition bad-request (error) ((message :initarg :message :reader bad-request-message))
  (:report (lambda (c s) (write-string (bad-request-message c) s))))

(defun bad (fmt &rest args) (error 'bad-request :message (apply #'format nil fmt args)))

(defun parse-size (size)
  "(values width height) for SIZE, \"WxH\" or \"auto\"."
  (if (or (null size) (string-equal size "auto"))
      (values 1024 1024)
      (let* ((x (position #\x size :test #'char-equal))
             (w (and x (parse-integer size :end x :junk-allowed t)))
             (h (and x (parse-integer size :start (1+ x) :junk-allowed t))))
        (unless (and w h) (bad "size must be WIDTHxHEIGHT, e.g. 1024x1024, not ~S" size))
        (unless (and (<= 256 w 2048) (<= 256 h 2048) (zerop (mod w 16)) (zerop (mod h 16)))
          (bad "size ~S: each side a multiple of 16 from 256 to 2048" size))
        (when (> (* w h) +max-pixels+)
          (bad "size ~S: at most ~D pixels (1536x1024)" size +max-pixels+))
        (values w h))))

(defun source-size (img)
  "A picture's size for one made from IMG: its shape, its pixels or a
   megapixel if fewer, each side a multiple of 16 from 256."
  (let* ((sw (il::rgb-image-width img)) (sh (il::rgb-image-height img))
         (k (sqrt (/ (min (* sw sh) (* 1024 1024)) (* sw sh))))
         (w (max 256 (* 16 (round (* sw k) 16)))) (h (max 256 (* 16 (round (* sh k) 16)))))
    (loop while (> (* w h) +max-pixels+) do (decf w 16) (decf h 16))
    (values w h)))

(defun edit-size (img)
  "A picture's size for editing it: a megapixel of its shape, each side a
   multiple of 32 (diffusers' calculate_dimensions)."
  (let* ((sw (il::rgb-image-width img)) (sh (il::rgb-image-height img)) (ratio (/ sw sh))
         (w (max 256 (* 32 (round (sqrt (* 1024 1024 ratio)) 32))))
         (h (max 256 (* 32 (round (/ (sqrt (* 1024 1024 ratio)) ratio) 32)))))
    (loop while (> (* w h) +max-pixels+) do (if (> w h) (decf w 32) (decf h 32)))
    (values w h)))

(defun request-source (req)
  "REQ's source picture, \"image\": a data: URL or bare base64 (PNG, JPEG or
   WebP), as illatio's RGB-IMAGE; or NIL."
  (let ((v (il::jget req "image")))
    (when v
      (unless (stringp v) (bad "image must be a data: URL or base64 of a PNG, JPEG or WebP"))
      (let ((comma (and (eql 0 (search "data:" v)) (position #\, v))))
        (handler-case (il::decode-picture (il::base64-octets v :start (if comma (1+ comma) 0)))
          (error (e) (bad "image: ~A" e)))))))

(defun image-request (req)
  "REQ's fields checked: (values prompt width height n seed format alpha
   source strength edit), SOURCE a picture to make one from (RGBA floats at
   the size) or NIL; EDIT, a picture to edit, (PX W H), or NIL.  A picture
   with \"strength\", or with no vision tower to see it, is a SOURCE; else
   one to edit."
  (let ((prompt (il::jget req "prompt")) (n (or (il::jget req "n") 1))
        (seed (il::jget req "seed")) (format (or (il::jget req "response_format") "b64_json"))
        (output (il::jget req "output_format")))
    (unless (and (stringp prompt) (plusp (length (string-trim " " prompt))))
      (bad "prompt must be a non-empty string"))
    (unless (and (integerp n) (<= 1 n 4)) (bad "n must be an integer from 1 to 4"))
    (unless (or (null seed) (and (integerp seed) (<= 0 seed (1- (expt 2 32)))))
      (bad "seed must be an integer from 0 to 2^32 - 1"))
    (unless (member format '("b64_json" "url") :test #'equal)
      (bad "response_format must be \"b64_json\" or \"url\""))
    (unless (member output '(nil "png") :test #'equal) (bad "output_format: only \"png\""))
    (let* ((src (request-source req)) (asked (il::jget req "strength")) (strength (or asked 0.8))
           (edit (and src (null asked) *engine* (engine-vision *engine*))))
      (unless (and (realp strength) (< 0 strength) (<= strength 1)) (bad "strength must be a number in (0, 1]"))
      (multiple-value-bind (w h) (cond ((il::jget req "size") (parse-size (il::jget req "size")))
                                       (edit (edit-size src))
                                       (src (source-size src))
                                       (t (parse-size nil)))
        (values prompt w h n (or seed (random (expt 2 32) (make-random-state t))) format
                (equal (il::jget req "background") "transparent")
                (and src (not edit) (picture-floats src w h)) (float strength 1d0)
                (and edit (multiple-value-bind (ew eh) (edit-size src) (list (picture-floats src ew eh) ew eh))))))))

(defun images-object (req)
  (multiple-value-bind (prompt w h n seed format alpha source strength edit) (image-request req)
    (let* ((pngs (let ((made '()))      ; the n pictures in one turn on the GPU
                   (funcall *on-gpu*
                            (lambda ()
                              (dotimes (k n)
                                (multiple-value-bind (px pw ph)
                                    (if edit
                                        (destructuring-bind (epx ew eh) edit
                                          (edit *engine* prompt epx ew eh :width w :height h :seed (+ seed k)))
                                        (generate *engine* prompt :width w :height h :seed (+ seed k)
                                                  :init source :strength strength))
                                  (push (list px pw ph) made)))))
                   (mapcar (lambda (m)
                             (destructuring-bind (px pw ph) m
                               (png-pure:encode-png (rgba-octets px :alpha alpha) pw ph :channels (if alpha 4 3))))
                           (nreverse made))))
           (data (loop for k below n
                      for png in pngs
                      collect (if (equal format "url")
                                    (il::hobj "url" (concatenate 'string "data:image/png;base64," (base64-encode png))
                                              "revised_prompt" prompt "seed" (+ seed k))
                                    (il::hobj "b64_json" (base64-encode png) "revised_prompt" prompt
                                              "seed" (+ seed k))))))
      (il::hobj "created" (- (get-universal-time) #.(encode-universal-time 0 0 0 1 1 1970 0))
                "data" (coerce data 'vector)
                "size" (format nil "~Dx~D" w h) "output_format" "png"))))

;;; --- the page -------------------------------------------------------------------

(defparameter +page+ "<!doctype html>
<html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>
<title>ex nihilo</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mute:#6b6b66;--line:#d9d9d4;--accent:#3d5a80}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ececea;--mute:#9a9a94;--line:#33332f;--accent:#8fb3e0}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,sans-serif}
main{max-width:1040px;margin:0 auto;padding:24px 16px}
h1{font-weight:600;font-size:20px;margin:0 0 16px}
textarea{width:100%;box-sizing:border-box;min-height:72px;font:inherit;padding:10px;border:1px solid var(--line);border-radius:6px;background:transparent;color:inherit}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:10px 0 18px}
select,input,button{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:transparent;color:inherit}
input{width:110px} button{background:var(--accent);color:var(--bg);border-color:var(--accent);cursor:pointer}
button:disabled{opacity:.5;cursor:wait} #status{color:var(--mute);font-size:14px}
#out img{max-width:100%;height:auto;display:block;margin:0 0 16px;border-radius:4px}
</style></head><body><main>
<h1>ex nihilo</h1>
<textarea id=p placeholder='a red apple on a wooden table, photograph'></textarea>
<div class=row>
<select id=s><option>1024x1024<option>512x512<option>768x768<option>1536x1024<option>1024x1536<option>1280x720<option>720x1280</select>
<input id=seed type=number min=0 placeholder=seed>
<button id=go>Generate</button><span id=status></span></div>
<div id=out></div>
<script>
const $=id=>document.getElementById(id);
async function go(){
  const prompt=$('p').value.trim(); if(!prompt) return;
  const body={prompt,size:$('s').value}; if($('seed').value!=='') body.seed=+$('seed').value;
  $('go').disabled=true; const t0=performance.now(); $('status').textContent='generating…';
  try{
    const r=await fetch('/v1/images/generations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const j=await r.json(); if(!r.ok) throw new Error(j.error?j.error.message:r.status);
    const d=j.data[0], img=new Image(); img.src='data:image/png;base64,'+d.b64_json; img.alt=prompt; img.title='seed '+d.seed;
    $('out').prepend(img); $('status').textContent=`seed ${d.seed}, ${((performance.now()-t0)/1000).toFixed(1)} s`;
  }catch(e){$('status').textContent=String(e.message||e)}
  finally{$('go').disabled=false}
}
$('go').onclick=go; $('p').onkeydown=e=>{if(e.key==='Enter'&&(e.metaKey||e.ctrlKey)) go()};
</script></main></body></html>")

;;; --- the listener -----------------------------------------------------------------

(defparameter +images-paths+ '("/v1/images/generations" "/images/generations"))

(defun handle-images (s body)
  "POST /v1/images/generations: BODY answered on S."
  (let ((req (ignore-errors (json-simple:parse body))))
    (if (hash-table-p req)
        (handler-case (il::respond s "200 OK" (images-object req))
          (bad-request (e) (il::respond s "400 Bad Request" (il::error-object (princ-to-string e)))))
        (il::respond s "400 Bad Request" (il::error-object "the body is not a JSON object")))))

(defun handle-request (request)
  "Answer REQUEST (a cl-transport.http-server request)."
  (let* ((s (cl-transport.http-server:request-stream request))
         (method (cl-transport.http-server:request-method request))
         (path (cl-transport.http-server:request-path request)))
    ;; everything below writes the response to S itself
    (setf (cl-transport.http-server:request-responded-p request) t)
    (handler-case
        (cond
          ((and (string= method "GET") (string= path "/health"))
           (il::respond s "200 OK" (il::hobj "status" "ok")))
          ((and (string= method "GET") (string= path "/v1/models"))
           (il::respond s "200 OK" (il::hobj "object" "list"
                                             "data" (vector (il::hobj "id" *model-id* "object" "model"
                                                                      "owned_by" "ex-nihilo")))))
          ((and (string= method "GET") (string= path "/"))
           (il::respond s "200 OK" +page+ :type "text/html; charset=utf-8"))
          ((and (string= method "POST") (member path +images-paths+ :test #'string=))
           (handle-images s (cl-transport.http-server:request-body-string request)))
          (t (il::respond s "404 Not Found"
                          (il::error-object (format nil "no route for ~A ~A" method path) "not_found"))))
      (stream-error () nil)               ; the client went away
      (error (e)
        (ignore-errors (il::respond s "500 Internal Server Error"
                                    (il::error-object (princ-to-string e) "server_error")))))))

(defun serve (engine &key (host "127.0.0.1") (port 9940))
  "Answer OpenAI image generations with ENGINE on HOST:PORT; returns a
   function that stops the server, and the server (cl-transport/http-server's;
   PORT 0 binds an ephemeral port, which SERVER-PORT reads back).  Loopback by
   default: there is no authentication in front of it."
  (setf *engine* engine)
  (let ((server (cl-transport.http-server:start-server
                 :host host :port port :name "ex-nihilo"
                 :handler (lambda (request) (handle-request request) t))))
    (values (lambda () (cl-transport.http-server:stop-server server))
            server)))

;;; --- the command ----------------------------------------------------------------
;;;
;;; MAIN takes the argument list and RETURNS an exit code; it never quits.  bin/ex-nihilo
;;; quits with what it returns, and the tests call it in the image -- which is also how a
;;; Lisp machine with no shell runs it: (ex-nihilo:main '("--help")).

(defun usage (stream)
  (format stream "usage: ex-nihilo [--host H] [--port P] [--weights DIR] [--encoder FILE]
                 [--device N] [--encoder-device N|cpu]

Serve OpenAI's image API (POST /v1/images/generations, and a page to try it at /)
with Qwen-Image-2.1-Turbo, on an NVIDIA GPU (Linux) or Apple silicon (Metal), until
interrupted.  No authentication: it listens on loopback unless told otherwise.

options:
  --host H                listen on H (default: 127.0.0.1)
  --port P                listen on P (default: 9940)
  --weights DIR           dit-q8_0.gguf, vae.safetensors, te-q8_0.gguf, mmproj-f16.gguf
                          (default: ~A)
  --encoder FILE          another Qwen3-VL-8B GGUF in place of DIR's te-q8_0.gguf
  --device N              the CUDA device for the DiT and decoder (default: 0)
  --encoder-device N|cpu  where the prompt encoder runs (default: ~A)
  -h, --help              this text

environment:
  EXN_HEAP_MB             SBCL's heap for bin/ex-nihilo, in MB (default: 16384)
  LISP                    the Lisp bin/ex-nihilo runs on (default: sbcl)
" (namestring *weights*) #+darwin "the GPU" #-darwin 1))

(defun parse-args (args)
  "ARGS as a plist (:host :port :weights :encoder :device :encoder-device), or a
   BAD-REQUEST naming what is wrong with them."
  (let ((host "127.0.0.1") (port 9940) (dir (namestring *weights*)) (encoder nil) (device 0)
        (encoder-device #+darwin t #-darwin 1))
    (flet ((int (flag v) (or (ignore-errors (parse-integer v)) (bad "~A wants a number, not ~S" flag v))))
      (loop while args
            do (let ((flag (pop args)) (v (pop args)))
                 (unless (member flag '("--host" "--port" "--weights" "--encoder" "--device" "--encoder-device")
                                 :test #'string=)
                   (bad "unknown argument ~S" flag))
                 (unless v (bad "~A wants a value" flag))
                 (cond ((string= flag "--host") (setf host v))
                       ((string= flag "--port") (setf port (int flag v)))
                       ((string= flag "--weights") (setf dir (uiop:ensure-directory-pathname v)))
                       ((string= flag "--encoder") (setf encoder v))
                       ((string= flag "--device") (setf device (int flag v)))
                       ((string= flag "--encoder-device")
                        (setf encoder-device (if (string-equal v "cpu") nil (int flag v))))))))
    (list :host host :port port :weights dir :encoder encoder :device device :encoder-device encoder-device)))

(defun main (args)
  "bin/ex-nihilo: load the models and serve them until interrupted.  Returns an exit
   code: 0 for --help, 2 for a bad argument, 1 when the models or the port fail."
  (when (intersection args '("-h" "--help") :test #'string=)
    (usage *standard-output*)
    (return-from main 0))
  (let ((opts (handler-case (parse-args args)
                (bad-request (e)
                  (format *error-output* "ex-nihilo: ~A~%~%" e)
                  (usage *error-output*)
                  (return-from main 2)))))
    (destructuring-bind (&key host port weights encoder device encoder-device) opts
      (handler-case
          (progn
            (when (and encoder (not (probe-file encoder))) (error "--encoder ~A: no such file" encoder))
            (let ((e (load-engine :dit (namestring (merge-pathnames "dit-q8_0.gguf" weights))
                                  :vae (namestring (merge-pathnames "vae.safetensors" weights))
                                  :encoder (or encoder (namestring (merge-pathnames "te-q8_0.gguf" weights)))
                                  :vision (namestring (merge-pathnames "mmproj-f16.gguf" weights))
                                  :device device :encoder-device encoder-device)))
              (serve e :host host :port port)
              (format *error-output* "ex-nihilo: listening on http://~A:~D/~%" host port)
              (loop (sleep 3600))))
        (error (e)
          (format *error-output* "ex-nihilo: ~A~%" e)
          1)))))
