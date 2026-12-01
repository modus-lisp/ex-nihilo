;;;; inspect/offline-test.lisp — what ex-nihilo does without weights or a GPU: the
;;;; safetensors reader on a file written here, the request checks, and the server's
;;;; routes on 127.0.0.1 with no engine behind them.

(defpackage #:ex-nihilo.test (:use #:cl) (:export #:run))
(in-package #:ex-nihilo.test)

(defvar *fails* 0)
(defun check (name ok) (format t "  ~:[FAIL~;ok  ~]  ~a~%" ok name) (unless ok (incf *fails*)) ok)

(defun octets (&rest parts)
  (let ((out (make-array 0 :element-type '(unsigned-byte 8) :adjustable t :fill-pointer 0)))
    (dolist (p parts (coerce out '(simple-array (unsigned-byte 8) (*))))
      (map nil (lambda (b) (vector-push-extend b out))
           (if (stringp p) (sb-ext:string-to-octets p :external-format :utf-8) p)))))

(defun le (n bytes) (loop for i below bytes collect (ldb (byte 8 (* 8 i)) n)))

(defun safetensors-test ()
  ;; a: F32 [2 2] = 1 -2 0.5 3; b: F16 [3] = 1 -2 0.5; c: BF16 [1] = 1
  (let* ((data (octets (loop for x in '(1.0 -2.0 0.5 3.0) append (le (sb-kernel:single-float-bits x) 4))
                       (append (le #x3C00 2) (le #xC000 2) (le #x3800 2))
                       (le #x3F80 2)))
         (header (format nil "{\"__metadata__\":{\"format\":\"pt\"},~
                              \"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},~
                              \"b\":{\"dtype\":\"F16\",\"shape\":[3],\"data_offsets\":[16,22]},~
                              \"c\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[22,24]}}"))
         (path (uiop:tmpize-pathname (merge-pathnames "exn-test.safetensors" (uiop:temporary-directory)))))
    (unwind-protect
         (progn
           (with-open-file (s path :direction :output :element-type '(unsigned-byte 8) :if-exists :supersede)
             (write-sequence (octets (le (length header) 8) header data) s))
           (let ((st (exn:read-safetensors path)))
             (check "safetensors: names" (equal (exn:st-names st) '("a" "b" "c")))
             (check "safetensors: shape and dtype" (and (equal (exn:st-shape st "a") '(2 2))
                                                        (equal (exn:st-dtype st "b") "F16")))
             (check "safetensors: F32" (equalp (coerce (exn:st-f32 st "a") 'list) '(1.0 -2.0 0.5 3.0)))
             (check "safetensors: F16" (equalp (coerce (exn:st-f32 st "b") 'list) '(1.0 -2.0 0.5)))
             (check "safetensors: BF16" (equalp (coerce (exn:st-f32 st "c") 'list) '(1.0)))
             (check "safetensors: an unknown name signals"
                    (handler-case (progn (exn:st-shape st "nope") nil) (error () t)))))
      (ignore-errors (delete-file path)))))

(defun requests-test ()
  (check "size: auto is 1024x1024" (equal (multiple-value-list (exn::parse-size "auto")) '(1024 1024)))
  (check "size: 1536x1024" (equal (multiple-value-list (exn::parse-size "1536x1024")) '(1536 1024)))
  (dolist (bad '("big" "1000x1000" "4096x4096" "128x128"))
    (check (format nil "size: ~s is refused" bad)
           (handler-case (progn (exn::parse-size bad) nil) (exn::bad-request () t))))
  (check "base64" (string= (exn::base64-encode (octets "any carnal pleas")) "YW55IGNhcm5hbCBwbGVhcw==")))

(defun http (port method path &optional (body ""))
  "(values status-line body) for one request to 127.0.0.1:PORT."
  (let* ((ts (cl-transport.sockets:tcp-connect "127.0.0.1" port :timeout-secs 5))
         (s (cl-transport.sockets:tcp-socket-stream ts :timeout 10))
         (b (sb-ext:string-to-octets body :external-format :utf-8)))
    (unwind-protect
         (progn
           (write-sequence (octets (format nil "~a ~a HTTP/1.1~c~cHost: x~c~cConnection: close~c~c~
                                                Content-Length: ~d~c~c~c~c"
                                           method path #\Return #\Newline #\Return #\Newline
                                           #\Return #\Newline (length b) #\Return #\Newline #\Return #\Newline)
                                   b)
                           s)
           (finish-output s)
           (let* ((all (let ((out (make-array 0 :element-type '(unsigned-byte 8) :adjustable t :fill-pointer 0)))
                         (loop for x = (read-byte s nil) while x do (vector-push-extend x out))
                         out))
                  (text (sb-ext:octets-to-string (coerce all '(simple-array (unsigned-byte 8) (*)))
                                                 :external-format :utf-8))
                  (eol (search (coerce '(#\Return #\Newline) 'string) text))
                  (gap (search (coerce '(#\Return #\Newline #\Return #\Newline) 'string) text)))
             (values (subseq text 0 eol) (if gap (subseq text (+ gap 4)) ""))))
      (cl-transport.sockets:tcp-close ts))))

(defun server-test ()
  (multiple-value-bind (stop server) (exn:serve nil :port 0)
    (unwind-protect
         (let ((port (cl-transport.http-server:server-port server)))
           (multiple-value-bind (status body) (http port "GET" "/health")
             (check "GET /health: 200, ok" (and (search "200" status) (search "\"ok\"" body))))
           (multiple-value-bind (status body) (http port "GET" "/v1/models")
             (check "GET /v1/models: the model" (and (search "200" status) (search "qwen-image-2.1-turbo" body))))
           (multiple-value-bind (status body) (http port "GET" "/")
             (check "GET /: the page" (and (search "200" status) (search "<html" body))))
           (multiple-value-bind (status) (http port "GET" "/nowhere")
             (check "GET /nowhere: 404" (search "404" status)))
           (multiple-value-bind (status body) (http port "POST" "/v1/images/generations" "[1,2]")
             (check "POST a non-object: 400" (and (search "400" status) (search "JSON object" body))))
           (multiple-value-bind (status) (http port "POST" "/v1/images/generations"
                                               "{\"prompt\":\"x\",\"size\":\"big\"}")
             (check "POST a bad size: 400, before the engine" (search "400" status))))
      (funcall stop))))

(defun run ()
  (setf *fails* 0)
  (format t "~&=== ex-nihilo offline ===~%")
  (safetensors-test)
  (requests-test)
  (server-test)
  (when (plusp *fails*) (error "ex-nihilo offline: ~d failures" *fails*))
  t)
