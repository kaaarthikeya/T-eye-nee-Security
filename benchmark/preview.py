#!/usr/bin/env python3
"""Live benchmark preview (stdlib only; formats in FORMATS.md).

  ... | python3 benchmark/preview.py [--port 8000]       echo every non-VIEW stdin line, show VIEW json in the browser
  python3 benchmark/preview.py --replay benchmark/results/<run>/ticks.jsonl [--interval 1.0]   loop a finished run's ticks instead
"""
import argparse, base64, http.server, json, os, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
QS = ("is_emergency", "is_expected_activity", "requires_employee_intervention")
latest, version, cond = None, 0, threading.Condition()


def publish(view):
    global latest, version
    with cond:
        latest, version = view, version + 1
        cond.notify_all()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the terminal for the board's lines
        pass

    def do_GET(self):
        if self.path == "/":
            with open(os.path.join(HERE, "preview.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            seen = 0
            try:
                while True:
                    with cond:
                        cond.wait_for(lambda: version != seen, timeout=15)
                        v, seen = latest, version
                    msg = f"data: {json.dumps(v)}\n\n" if v is not None else ": ping\n\n"  # ping finds dead clients
                    self.wfile.write(msg.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


def tick_to_view(row, run_dir, rows, score, model):
    """One ticks.jsonl row -> one VIEW json (mode live); `score` is updated in place."""
    exp, ans = row.get("expected"), row.get("answers")
    if exp and ans:
        score["correct"] += sum((ans[q] >= 0.5) == exp[q] for q in QS)
        score["total"] += len(QS)
    scenes = list(dict.fromkeys(r.get("scene") for r in rows))
    jpeg, path = None, os.path.join(run_dir, row.get("frame") or "")
    if row.get("frame") and os.path.isfile(path):
        with open(path, "rb") as f:
            jpeg = base64.b64encode(f.read()).decode()
    sc = row.get("scene")
    return {
        "mode": "live", "tick": row.get("tick"), "scene": sc,
        "title": sc.replace("_", " ").capitalize() if sc else None,
        "scene_index": scenes.index(sc) + 1, "scenes": len(scenes),
        "scene_tick": row.get("scene_tick"),
        "scene_ticks": max((r.get("scene_tick") or 0 for r in rows if r.get("scene") == sc), default=None),
        "round": row.get("round"), "rounds": max((r.get("round") or 1 for r in rows), default=1),
        "state": row.get("state"), "boxes": row.get("boxes") or [], "answers": ans, "expected": exp,
        "model": model, "ms": row.get("ms") or {}, "score": dict(score), "fps": None,
        "rss_mb": row.get("rss_mb"), "temp_c": row.get("temp_c"),
        "warnings": [], "jpeg": jpeg,
    }


def replay(ticks, interval):
    run_dir = os.path.dirname(os.path.abspath(ticks))
    with open(ticks) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    model = None
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            model = (json.load(f).get("model") or {}).get("name")
    except (OSError, ValueError, AttributeError):
        pass
    while True:
        score = {"correct": 0, "total": 0}
        for row in rows:
            publish(tick_to_view(row, run_dir, rows, score, model))
            time.sleep(interval)


def read_stdin():
    for line in sys.stdin:
        if line.startswith("VIEW "):
            try:
                publish(json.loads(line[5:]))
            except ValueError as e:
                print(f"preview.py: bad VIEW line ({e})", file=sys.stderr)
        else:
            sys.stdout.write(line)
            sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--replay", metavar="TICKS_JSONL")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    sys.stdin.reconfigure(errors="replace")
    try:
        srv = http.server.ThreadingHTTPServer(("localhost", a.port), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"viewer: http://localhost:{a.port}", file=sys.stderr, flush=True)
    except OSError as e:  # never break the board pipe over a busy port
        if a.replay:
            raise
        print(f"preview.py: no viewer ({e})", file=sys.stderr, flush=True)
    try:
        replay(a.replay, a.interval) if a.replay else read_stdin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
