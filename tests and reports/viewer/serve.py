"""Launch the local KAN-GNN benchmark report viewer."""

import argparse
import gzip
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from report_data import Reports


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, reports, **kwargs):
        self.reports = reports
        super().__init__(*args, **kwargs)

    def do_GET(self):
        url = urlsplit(self.path)
        params = {key: values[0] for key, values in parse_qs(url.query).items()}
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            self.send_content((HERE / name).read_bytes(), mime)
            return
        try:
            if url.path == "/api/experiments":
                data = self.reports.experiments()
            elif url.path == "/api/experiment":
                data = self.reports.experiment(params["experiment"])
            elif url.path == "/api/seed":
                data = self.reports.detail(params["experiment"], params["dataset"], params["model"], int(params["seed"]))
            else:
                self.send_error(404)
                return
        except KeyError:
            self.send_json({"error": "Experiment or seed result not found."}, 404)
        except (OSError, ValueError) as error:
            self.send_json({"error": f"Could not read report data: {error}"}, 422)
        else:
            self.send_json(data)

    def send_json(self, payload, status=200):
        data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        self.send_content(data, "application/json", status)

    def send_content(self, data, mime, status=200):
        compressed = len(data) > 4096 and "gzip" in self.headers.get("Accept-Encoding", "")
        if compressed:
            data = gzip.compress(data, compresslevel=3)
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Address to bind the HTTP server to")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--reports-dir", type=Path, default=BENCHMARK / "reports")
    parser.add_argument("--paper-csv", type=Path, default=BENCHMARK / "reference/paper_results.csv")
    args = parser.parse_args()
    reports = Reports(args.reports_dir, args.paper_csv)
    with ThreadingHTTPServer((args.host, args.port), partial(Handler, reports=reports)) as server:
        print(f"KAN-GNN reports | http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
