# Test server: serves the repo and writes whatever the test page POSTs to /result into tests/local/result.txt
import http.server, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("content-length", 0)); open("tests/local/" + ("shot.b64" if self.path == "/shot" else "result.txt"), "wb").write(self.rfile.read(n))
        self.send_response(204); self.end_headers()
    def end_headers(self):
        self.send_header("Cache-Control", "no-store"); super().end_headers()   # always test the files on disk
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8766), H).serve_forever()
