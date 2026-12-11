"""
Web server under test.

A fixed pool of WORKERS threads serves the requests (like Apache's
MaxRequestWorkers). Connections accepted while all workers are busy wait in a
FIFO queue: past saturation the queue grows and so does the response time.
Each worker sends data at BANDWIDTH_PER_WORKER bytes/s, emulating the network
link, so the mean service time is known:

    E[S] = OVERHEAD_S + E[size] / BANDWIDTH_PER_WORKER
    theoretical capacity = WORKERS / E[S]
"""

import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

from config import (BANDWIDTH_PER_WORKER, FILES, FILES_DIR, HOST,
                    OVERHEAD_S, PORT, WORKERS)

CHUNK = 64 * 1024


class FileHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        name = self.path.removeprefix("/files/")
        if name not in FILES:
            self.send_error(404)
            return
        data = (FILES_DIR / name).read_bytes()
        time.sleep(OVERHEAD_S)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        # Send in chunks, sleeping so the rate stays at BANDWIDTH_PER_WORKER
        for i in range(0, len(data), CHUNK):
            chunk = data[i:i + CHUNK]
            self.wfile.write(chunk)
            time.sleep(len(chunk) / BANDWIDTH_PER_WORKER)

    def log_message(self, format, *args):
        pass  # no per-request logging: it would slow the server down


class PoolHTTPServer(HTTPServer):
    request_queue_size = 1024  # listen backlog

    def __init__(self, address, handler, workers):
        super().__init__(address, handler)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def process_request(self, request, client_address):
        # Hand the connection to the pool; it waits in the queue if all are busy
        self.pool.submit(self._serve, request, client_address)

    def _serve(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            pass  # client gone (timeout): nothing to do
        finally:
            self.shutdown_request(request)


def main():
    sizes = list(FILES.values())
    es = OVERHEAD_S + sum(sizes) / len(sizes) / BANDWIDTH_PER_WORKER
    print(f"Server on http://{HOST}:{PORT}  workers={WORKERS}  "
          f"E[S]={es * 1000:.1f} ms  theoretical capacity={WORKERS / es:.1f} req/s",
          flush=True)
    with PoolHTTPServer((HOST, PORT), FileHandler, WORKERS) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
