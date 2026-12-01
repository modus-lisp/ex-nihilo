;;;; inspect/cli-test.lisp — the ex-nihilo command's argument handling, in the image.
;;;;
;;;; Calls EX-NIHILO:MAIN the way bin/ex-nihilo does, minus the process: no weights are
;;;; read and no GPU is touched, because every case here returns before loading them.

(defpackage #:ex-nihilo.cli-test (:use #:cl) (:export #:run))
(in-package #:ex-nihilo.cli-test)

(defun call (&rest args)
  "MAIN on ARGS => (values exit-code stdout stderr)."
  (let* ((err (make-string-output-stream))
         (code nil)
         (out (with-output-to-string (*standard-output*)
                (let ((*error-output* err)) (setf code (ex-nihilo:main args))))))
    (values code out (get-output-stream-string err))))

(defun run ()
  (let ((fails 0))
    (flet ((check (name ok) (format t "  ~:[FAIL~;ok  ~]  ~a~%" ok name) (unless ok (incf fails))))
      (format t "~&=== ex-nihilo command ===~%")
      (dolist (flag '("--help" "-h"))
        (multiple-value-bind (code out) (call flag)
          (check (format nil "~a: usage on stdout, exit 0" flag)
                 (and (eql code 0) (search "usage: ex-nihilo" out)))))
      (multiple-value-bind (code out err) (call "--frobnicate" "1")
        (check "an unknown flag: usage on stderr, exit 2"
               (and (eql code 2) (string= out "") (search "usage: ex-nihilo" err))))
      (multiple-value-bind (code) (call "--port" "ninety")
        (check "--port not a number: exit 2" (eql code 2)))
      (multiple-value-bind (code) (call "--port")
        (check "--port without a value: exit 2" (eql code 2)))
      (multiple-value-bind (code out err) (call "--encoder" "/nonexistent/te.gguf")
        (check "a missing encoder file: a message, exit 1"
               (and (eql code 1) (string= out "") (search "no such file" err)))))
    (when (plusp fails) (error "ex-nihilo command: ~d failures" fails))
    t))
