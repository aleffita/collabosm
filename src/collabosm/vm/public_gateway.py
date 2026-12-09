"""VM loopback gateway published by Cloudflare; never exposes Control API."""

import argparse
import http.client
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from credentials import accepts, rotate

KEYS = Path("/content/public-keys.json")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass  # No request URLs or credentials in process logs.

    def do_GET(self):
        self.relay()

    def do_POST(self):
        self.relay()

    def relay(self):
        if not self.path.startswith("/v1/"):
            self.send_error(404)
            return
        try:
            manifest = json.loads(KEYS.read_text())
            token = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not accepts(manifest, token):
                self.send_error(401, "Invalid API key")
                return
            key = Path("/content/api-key.txt").read_text().strip()
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("authorization", "host", "connection", "transfer-encoding")}
            headers["Authorization"] = "Bearer " + key
            upstream = http.client.HTTPConnection("127.0.0.1", self.server.runtime_port, timeout=600)
            upstream.request(self.command, self.path, body, headers)
            response = upstream.getresponse()
            self.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                upstream.close()
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--runtime-port", type=int, default=8090)
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()
    if args.rotate:
        manifest, key = rotate(KEYS)
        path = Path("/content/public-default-key.txt")
        path.write_text(key)
        path.chmod(0o600)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.runtime_port = args.runtime_port
    server.serve_forever()
