
import os
import json
import sys
import http.server
import time
import socket
import threading

args = None
model = None
generate = None

start_time = time.time()
last_req_time = time.time()

modelbusy = threading.Lock()

def is_port_in_use(portNum):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(('localhost', portNum)) == 0

#################################################################
### A hacky simple HTTP server simulating a kobold api by Concedo
### we are intentionally NOT using flask, because we want MINIMAL dependencies
#################################################################
class KcppServerRequestHandler(http.server.SimpleHTTPRequestHandler):
    sys_version = ""
    server_version = "Server"

    def __init__(self, addr, port):
        self.addr = addr
        self.port = port

    def __call__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global last_req_time, start_time

        self.path = self.path.rstrip('/')
        response_body = None
        content_type = 'application/json'

        if self.path == '':
            content_type = 'text/html'
            with open("index.html", mode='rb') as f:
                response_body = f.read()

        elif self.path.endswith('/api/v1/watermark'):
            uptime = time.time() - start_time
            idletime = time.time() - last_req_time
            response_body = (json.dumps({
                "context": args.ctx,
                "model": args.model_path,
                "idle": modelbusy.locked(),
                "uptime": uptime,
                "idletime": idletime
            }).encode())

        else:
            self.send_response(404)
            self.send_header('content-length', '0')
            self.end_headers()
            return

        self.send_response(200)
        self.send_header('content-length', str(len(response_body)))
        self.end_headers(content_type=content_type)
        self.wfile.write(response_body)
        return

    def do_POST(self):
        content_length = 0
        body = None
        max_pl = 1

        contlenstr = self.headers['content-length']
        if contlenstr:
            content_length = int(contlenstr)
            if content_length > (1024*1024*max_pl): #payload size limit
                self.send_response(500)
                self.end_headers(content_type='application/json')
                self.wfile.write(json.dumps({
                    "text": f"Payload is too big. Max payload size is {max_pl}MB.",
                    "stop_reason": "bad_input",
                }).encode())
                return
            body = self.rfile.read(content_length)
        elif self.headers.get('transfer-encoding', '').lower()=="chunked":
            content_length = 0
            chunklimit = 0  # do not process more than 512 chunks, prevents bad actors
            body = b''
            try:
                while True:
                    chunklimit += 1
                    line = self.rfile.readline().strip()
                    if line:
                        chunk_length = max(0,int(line, 16))
                        content_length += chunk_length
                    if not line or chunklimit > 512 or content_length > (1024*1024*max_pl):
                        self.send_response(500)
                        self.end_headers(content_type='application/json')

                        self.wfile.write(json.dumps({
                            "text": f"Payload is too big. Max payload size is {max_pl}MB.",
                            "stop_reason": "bad_input",
                        }).encode())
                        return
                    if chunk_length != 0:
                        chunk = self.rfile.read(chunk_length)
                        body += chunk
                    self.rfile.readline()
                    if chunk_length == 0:
                        break
            except Exception:
                self.send_response(500)
                self.end_headers(content_type='application/json')
                self.wfile.write(json.dumps({
                    "text": "Failed to parse chunked request.",
                    "stop_reason": "bad_input",
                }).encode())
                return

        self.path = self.path.rstrip('/')
        response_body = None
        response_code = 200
        err = None

        if self.path.endswith('/api/v1/watermark/abort'):
            model.abort = True

            counter = 0
            while model.abort and counter < 10:
                time.sleep(0.1)
                counter += 1

            response_body = (json.dumps({"success": ("true" if not model.abort else "false")}).encode())

        elif self.path.endswith(('/api/v1/watermark/embed', '/api/v1/watermark/extract', '/api/v1/watermark/generate')):
            genparams = None
            try:
                genparams = json.loads(body)
            except Exception:
                genparams = None

            if not genparams:
                self.send_response(500)
                self.end_headers(content_type='application/json')
                self.wfile.write(json.dumps({
                    "text": "Error parsing input.",
                    "stop_reason": "bad_input",
                }).encode())
                return

            global modelbusy
            if not modelbusy.acquire(blocking=False):
                self.send_response(503)
                self.end_headers(content_type='application/json')
                self.wfile.write(json.dumps({
                    "text": "Server is busy; please try again later.",
                    "stop_reason": "service_unavailable",
                }).encode())
                return

            global last_req_time
            last_req_time = time.time()

            try:
                gen = generate(genparams, self.path[18:], self)
                if gen == None:
                    return
                response_body = json.dumps(gen, ensure_ascii=False).encode()
            except BaseException as e:
                response_body = json.dumps({
                    "text": str(e),
                    "stop_reason": "error"
                }, ensure_ascii=False).encode()
                err = e
            finally:
                modelbusy.release()

        if response_body is not None:
            self.send_response(response_code)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self.wfile.write(response_body)

            if err:
                raise err
            return

        self.send_response(404)
        self.end_headers(content_type='text/html')


    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers(content_type='text/html')

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers(content_type='text/html')

    def end_headers(self, content_type=None):
        self.send_header('access-control-allow-origin', '*')
        self.send_header('access-control-allow-methods', '*')
        self.send_header("cache-control", "no-store")
        if content_type is not None:
            self.send_header('content-type', content_type)
        return super(KcppServerRequestHandler, self).end_headers()


def browse(target_url):
    try:
        if os.name == "posix" and "DISPLAY" in os.environ:  # UNIX-like systems
            clean_env = os.environ.copy()
            clean_env.pop("LD_LIBRARY_PATH", None)
            clean_env["PATH"] = "/usr/bin:/bin"
            result = subprocess.run(["/usr/bin/env", "xdg-open", target_url], check=True, env=clean_env)
            if result.returncode == 0:
                return True
        raise RuntimeError("no xdg-open")
    except Exception:
        try:
            import webbrowser as wb
            if wb.open(target_url, autoraise=True):
                return True
            raise RuntimeError("wb.open failed")
        except Exception:
            pass
    return False


def serve(args, model):
    addr = args.host
    port = args.port

    if is_port_in_use(port):
        print(f"Warning: Port {port} already used by another program.")
        return

    numThreads = 4

    ipv4_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ipv4_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        ipv4_sock.bind((addr, port))
        ipv4_sock.listen(numThreads)
    except Exception:
        print("IPv4 Socket Failed to Bind.")

    class Thread(threading.Thread):
        def __init__(self):
            threading.Thread.__init__(self)
            self.daemon = True
            self.start()

        def run(self):
            handler = KcppServerRequestHandler(addr, port)
            with http.server.HTTPServer((addr, port), handler, False) as httpd:
                httpd.socket = ipv4_sock
                httpd.server_bind = lambda self: None
                httpd.serve_forever()

    for i in range(numThreads):
        Thread()

    print(f"browse http://{addr}:{port}/api/ ")
    browse(f"http://{addr}:{port}/")

    while 1:
        try:
            time.sleep(86400)
        except:
            sys.exit(0)