"""Loopback-only support agent dashboard. Run with the project's Python."""
import argparse
import json
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Dashboard(BaseHTTPRequestHandler):
    def reply(self, data, status=200, html=False):
        body = data if html else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply((ROOT / "dashboard.html").read_bytes(), html=True)
        elif self.path == "/api/reviews":
            rows = self.server.db.execute("SELECT id,record,status FROM reviews ORDER BY id DESC LIMIT 30")
            self.reply([dict(json.loads(r), id=i, status=s) for i,r,s in rows])
        else:
            self.reply({"error": "Page unavailable"}, 404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != self.server.address or (origin and origin != "http://" + self.server.address):
            return self.reply({"error":"Open the dashboard using its local address."}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 10000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a short JSON request.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            db = self.server.db
            if self.path == "/api/ask":
                q = data.get("question")
                if not isinstance(q,str) or not 1 <= len(q.strip()) <= 1000:
                    raise ValueError("Enter a question of up to 1,000 characters.")
                from support_cache import ask
                record = ask(q.strip(), self.server.state)
                with db:
                    row = db.execute("INSERT INTO reviews (record) VALUES (?)", (json.dumps(record),))
                return self.reply(dict(record, id=row.lastrowid, status="Pending"))
            if self.path == "/api/review":
                status = data.get("status")
                if status not in ("Accepted","Dismissed") or type(data.get("id")) is not int:
                    raise ValueError("Invalid review.")
                with db:
                    changed = db.execute("UPDATE reviews SET status=? WHERE id=?", (status,data["id"])).rowcount
                return self.reply({"status":status} if changed else {"error":"Request not found."}, 200 if changed else 404)
            self.reply({"error":"Unknown action"},404)
        except ValueError as exc:
            self.reply({"error":str(exc)},400)
        except Exception:
            import traceback
            traceback.print_exc()
            self.reply({"error":"The local engine could not finish. Check the terminal and retry."},500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--state-dir", type=Path, default=ROOT / "dashboard_state")
    args = parser.parse_args()
    args.state_dir.mkdir(exist_ok=True, parents=True)
    with HTTPServer(("127.0.0.1", args.port), Dashboard) as server, closing(sqlite3.connect(args.state_dir / "reviews.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, record TEXT, status TEXT DEFAULT 'Pending')")
        server.db, server.state = db, args.state_dir
        server.address = f"127.0.0.1:{server.server_port}"
        print("Open http://" + server.address, flush=True)
        server.serve_forever()
