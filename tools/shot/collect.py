#!/usr/bin/env python3
"""Static server plus capture collector for the screenshot harness.

Serves the harness page and the built wasm package from --root. A single
POST /shot carries the page's JSON report: the backend name, the frame size
and the base64 RGBA pixels. A successful report becomes the capture container
read by the Rust golden; a failed one becomes the error file. The driver
watches both files and kills this server.

The container layout (little endian):
    8  bytes  magic b"CLNSHOT\\0"
    4  bytes  version
    4  bytes  width
    4  bytes  height
    4  bytes  backend-name length
    n  bytes  backend name (UTF-8)
    w*h*4     RGBA8 pixels, rows packed tightly

Standard library only, deliberately: this is a local gate, not a service.
"""

import argparse
import base64
import json
import struct
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

MAGIC = b"CLNSHOT\x00"
VERSION = 1


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory=None, out=None, error=None, **kwargs):
        self.out = out
        self.error = error
        super().__init__(*args, directory=directory, **kwargs)

    def do_POST(self):
        if self.path != "/shot":
            self.send_error(404, "only /shot accepts a report")
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            report = json.loads(body)
        except Exception as error:  # noqa: BLE001 - report a malformed harness, never crash
            self._write_error(f"malformed report: {error}")
            self._ok()
            return
        if not report.get("ok"):
            self._write_error(str(report.get("error", "the harness reported no error text")))
            self._ok()
            return
        try:
            width = int(report["width"])
            height = int(report["height"])
            end = str(report["end"]).encode("utf-8")
            if not end:
                raise ValueError("the harness sent an empty backend name")
            pixels = base64.b64decode(report["rgba"], validate=True)
            expected = width * height * 4
            if len(pixels) != expected:
                raise ValueError(f"pixels are {len(pixels)} bytes, {width}x{height} needs {expected}")
            capture = (
                MAGIC
                + struct.pack("<IIII", VERSION, width, height, len(end))
                + end
                + pixels
            )
            with open(self.out, "wb") as file:
                file.write(capture)
        except Exception as error:  # noqa: BLE001 - a bad report is red, not a crash
            self._write_error(f"bad capture: {error}")
        self._ok()

    def _ok(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _write_error(self, message):
        with open(self.error, "w", encoding="utf-8") as file:
            file.write(message)

    def log_message(self, format, *args):
        sys.stderr.write("collector: " + format % args + "\n")


Handler.extensions_map = {
    **SimpleHTTPRequestHandler.extensions_map,
    ".html": "text/html",
    ".js": "text/javascript",
    ".wasm": "application/wasm",
}


def main():
    parser = argparse.ArgumentParser(description="screenshot harness collector")
    parser.add_argument("--root", required=True, help="static files to serve")
    parser.add_argument("--out", required=True, help="capture container path")
    parser.add_argument("--error", required=True, help="harness error report path")
    parser.add_argument("--port-file", required=True, help="file the chosen port is written to")
    args = parser.parse_args()

    def handler(*handler_args, **handler_kwargs):
        return Handler(
            *handler_args,
            directory=args.root,
            out=args.out,
            error=args.error,
            **handler_kwargs,
        )

    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    with open(args.port_file, "w", encoding="ascii") as file:
        file.write(str(server.server_address[1]))
    server.serve_forever()


if __name__ == "__main__":
    main()
