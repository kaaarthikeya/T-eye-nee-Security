"""Board benchmark on the UNO Q: camera -> YOLO11n + ByteTrack -> tracker state -> one Laya ONNX model.

Three modes (formats in FORMATS.md, plan in docs/superpowers/specs/2026-12-05-board-benchmark-design.md):
  frame   live view for framing: track every frame, no Laya          python live_bench.py frame
  live    scripted scenes: 3 s clip -> state -> model, saves clips     python live_bench.py live --model DIR --scenes scenes.json --repeat 2
  replay  same states through one model: speed, RAM, power            python live_bench.py replay --model DIR --states a.jsonl b.jsonl
Run from the Mac via ./run.sh (speaks SAY: lines, clicks on CAPTURE, shows VIEW lines in the browser).
Smoke test without a camera: --camera some_clip.mp4
"""
import argparse, base64, hashlib, json, os, platform, statistics, sys, time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import cv2, numpy as np, onnxruntime as ort

HERE = Path(__file__).resolve().parent
QS = ("is_emergency", "is_expected_activity", "requires_employee_intervention")

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["frame", "live", "replay"])
ap.add_argument("--model", type=Path, help="bundle dir: laya.onnx (or --onnx), rl_agent_config.json, tokenizer/, questions.json")
ap.add_argument("--onnx", type=Path, help="default: <model>/laya.onnx")
ap.add_argument("--name", help="model name shown and saved (default: model dir name)")
ap.add_argument("--threads", type=int, default=4, help="ORT intra-op threads for Laya")
ap.add_argument("--yolo", default=str(HERE / "yolo11n.onnx"), help="YOLO11n weights exported by Ultralytics at imgsz 640")
ap.add_argument("--camera", default="2", help="V4L2 index, or a video file path")
ap.add_argument("--scenes", type=Path, help="live: scene script")
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--settle", type=float, default=25.0, help="live: seconds between a scene prompt and its first capture")
ap.add_argument("--wait", action="store_true", help="live: instead of --settle, start each scene when a line arrives on "
                "stdin (Return in the Mac terminal, or a macOS Voice Control command that presses Return)")
ap.add_argument("--ticks", type=int, default=0, help="frame: stop after N frames (0 = until Ctrl-C); live without --scenes: N captures")
ap.add_argument("--clip-s", type=float, default=3.0, help="live: seconds per clip (= state window)")
ap.add_argument("--track-frames", type=int, default=5, help="live: frames of each clip that get tracked on the board")
ap.add_argument("--states", type=Path, nargs="+", help="replay: jsonl files (board_sample.jsonl, a live run's ticks.jsonl)")
ap.add_argument("--idle-s", type=float, default=60.0, help="replay: idle power baseline before loading")
ap.add_argument("--out", type=Path, default=HERE / "results")
args = ap.parse_args()
if args.mode != "frame" and not args.model:
    ap.error("--model is required for live and replay")
if args.mode == "replay" and not args.states:
    ap.error("--states is required for replay")


# ---------------------------------------------------------------- board readings (None off Linux)
def mem_mb(key):  # VmRSS = now, VmHWM = process peak
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None


def temp_c():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return None


def power_w():
    """Sum of hwmon power sensors (microwatts) if the board has any, else None."""
    vals = [int(p.read_text()) for p in Path("/sys/class/hwmon").glob("hwmon*/power*_input")] if Path("/sys/class/hwmon").exists() else []
    return round(sum(vals) / 1e6, 3) if vals else None


def cpu_s():
    t = os.times()
    return t.user + t.system


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:12]


def say(text):  # run.sh speaks lines starting with "SAY: " and clicks on "CAPTURE"
    print(f"\n{'=' * 70}\nSAY: {text}\n{'=' * 70}", flush=True)


def view(**v):  # one line for view.py; printed after the timed section
    print("VIEW " + json.dumps(v), flush=True)


def jpeg_b64(img):
    return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()


def boxes_of(dets):  # only what build_state can mention: people + its object classes
    from clipstate import OBJECT_CLASSES
    return [{"box": d["box"], "id": d["id"], "cls": d["cls"], "label": f"{d['id']} · {d['cls']}"}
            for d in dets if "box" in d and (d["cls"] == "person" or d["cls"] in OBJECT_CLASSES)]


def edge_warnings(boxes):
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        sides = [s for s, hit in (("left", x1 < 0.01), ("right", x2 > 0.99), ("bottom", y2 > 0.99)) if hit]
        if sides and b["cls"] == "person":
            out.append(f"{b['id']} touches {'/'.join(sides)} edge")
    return out


# ---------------------------------------------------------------- run folder
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
name = args.name or (args.model.name if args.model else None)
run = args.out / f"{stamp}_{args.mode}{'_' + name if name else ''}_t{args.threads}"
meta = {"run_id": run.name, "mode": args.mode, "started_utc": stamp, "threads": args.threads, "model": None,
        "camera": args.camera, "scenes": None, "repeat": args.repeat, "host": platform.node(),
        "platform": platform.platform(), "temp_c_at_start": temp_c(), "idle_watts": None,
        "versions": {"onnxruntime": ort.__version__, "opencv": cv2.__version__, "numpy": np.__version__}}
if args.mode != "frame":
    (run / "frames").mkdir(parents=True)
    (run / "clips").mkdir()


def save_meta():
    (run / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


# ---------------------------------------------------------------- model
agent = questions = None


def load_model():
    global agent, questions
    from laya.onnx_agent import ONNXAgent
    meta["versions"]["laya"] = version("laya")
    onnx = args.onnx or args.model / "laya.onnx"
    questions = json.loads((args.model / "questions.json").read_text())
    assert tuple(questions) == QS, f"unexpected questions {list(questions)}"
    real = ort.SessionOptions

    def opts():
        so = real()
        so.intra_op_num_threads = args.threads
        return so
    r0, t0 = mem_mb("VmRSS"), time.perf_counter()
    ort.SessionOptions = opts  # ponytail: ONNXAgent has no threads arg; it builds ort.SessionOptions() in __init__
    try:
        agent = ONNXAgent(str(args.model), onnx_path=str(onnx))
    finally:
        ort.SessionOptions = real
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    agent.predict("Window: 3s | People: 0 | Objects: none | Motion: none", questions)
    meta["model"] = {"name": name, "dir": str(args.model), "onnx": str(onnx), "sha12": sha12(onnx),
                     "size_mb": round(sum(f.stat().st_size for f in onnx.parent.glob(onnx.name + "*")) / 2**20, 1),
                     "load_s": round(load_s, 2), "warmup_s": round(time.perf_counter() - t0, 2),
                     "rss_delta_mb": None if r0 is None else round(mem_mb("VmRSS") - r0, 1)}
    print("loaded", meta["model"], flush=True)


def predict(state):
    t0, c0 = time.perf_counter(), cpu_s()
    r = agent.predict(state, questions)
    wall = time.perf_counter() - t0
    return ({q: round(float(r["answers"][q]["noul"]), 6) for q in QS}, round(wall * 1000, 1),
            round(100 * (cpu_s() - c0) / wall / os.cpu_count(), 1))


# ---------------------------------------------------------------- camera
def open_camera():
    live = args.camera.isdigit()
    cap = cv2.VideoCapture(int(args.camera), cv2.CAP_V4L2) if live else cv2.VideoCapture(args.camera)
    if live:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"camera {args.camera} failed to open; check `v4l2-ctl --list-devices`")
    return cap, live


def read_clip(cap, live):
    """args.clip_s of video thinned to ~15 fps (the training rate). Returns (frames, fps)."""
    frames, t0 = [], time.perf_counter()
    if live:
        for _ in range(3):
            cap.grab()                                   # drop frames buffered while we were busy
        while time.perf_counter() - t0 < args.clip_s:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        src_fps = len(frames) / max(time.perf_counter() - t0, 1e-6)
    else:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        for _ in range(round(args.clip_s * src_fps)):
            ok, f = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)      # loop the file
                ok, f = cap.read()
            frames.append(f)
    step = max(1, round(src_fps / 15))
    return frames[::step], src_fps / step


def load_yolo():
    from ultralytics import YOLO
    import ultralytics
    meta["versions"]["ultralytics"] = ultralytics.__version__
    meta["yolo"] = {"path": args.yolo, "sha12": sha12(args.yolo)}
    return YOLO(args.yolo, task="detect")


# ---------------------------------------------------------------- modes
def frame_mode():
    yolo, (cap, live) = load_yolo(), open_camera()
    from clipstate import TRACK, dets_from_result
    say("Framing view is on. Open the viewer on the Mac. Press control C when the camera is placed.")
    n, t_last = 0, time.perf_counter()
    try:
        while not args.ticks or n < args.ticks:
            if live:
                cap.grab()
            ok, f = cap.read()
            if not ok:
                if live:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            t0 = time.perf_counter()
            r = yolo.track(f, **TRACK)[0]
            ms = (time.perf_counter() - t0) * 1000
            dets = dets_from_result(r, yolo.names)
            for d, b in zip(dets, r.boxes.xyxyn.tolist() if dets else []):
                d["box"] = [round(v, 4) for v in b]
            now = time.perf_counter()
            fps, t_last, n = 1 / (now - t_last), now, n + 1
            boxes = boxes_of(dets)
            view(mode="frame", tick=n, boxes=boxes, people=sum(b["cls"] == "person" for b in boxes),
                 ms={"track": round(ms)}, fps=round(fps, 2), rss_mb=mem_mb("VmRSS"), temp_c=temp_c(),
                 watts=power_w(), warnings=edge_warnings(boxes), jpeg=jpeg_b64(f))
            print(f"[{n}] {ms:.0f} ms  {fps:.2f} fps  people {sum(b['cls'] == 'person' for b in boxes)}", flush=True)
    except KeyboardInterrupt:
        pass
    cap.release()


def wait_for_cue():
    import select
    while select.select([0], [], [], 0)[0] and os.read(0, 4096):  # drop Returns sent during the last scene
        pass
    print("waiting for the cue (Return)", flush=True)
    os.read(0, 4096)  # ponytail: any line is the cue; EOF (no terminal) returns at once


def live_mode():
    from clipstate import clip_state, subsample
    scenes = json.loads(args.scenes.read_text()) if args.scenes else None
    plan = ([(s, k, rnd) for rnd in range(1, args.repeat + 1) for s in scenes for k in range(1, s["ticks"] + 1)]
            if scenes else [(None, 0, 1)] * (args.ticks or 3))
    meta["scenes"] = scenes
    say(f"Benchmark starting. Loading the model {name}. This takes about a minute, nothing is being captured yet."
        + (f" The first scene is: {scenes[0]['do']}" if scenes else ""))
    yolo = load_yolo()
    load_model()
    cap, live = open_camera()
    save_meta()
    log = (run / "ticks.jsonl").open("w")
    correct = total = 0
    tick_s = 20.0
    try:
        for tick, (scene, k, rnd) in enumerate(plan, 1):
            if scene and k == 1:
                i = scenes.index(scene)
                lead = "Models loaded. " if tick == 1 else ("Round complete. " if i == 0 else "Scene complete. ")
                rtxt = f"Round {rnd} of {args.repeat}, " if args.repeat > 1 else ""
                say(f"{lead}{rtxt}scene {i + 1} of {len(scenes)}. {scene['title']}. {scene['do']} "
                    f"Capturing starts when you hear: capturing now. It lasts about {scene['ticks'] * tick_s:.0f} seconds, "
                    f"{scene['ticks']} clicks. Keep doing this until the next announcement."
                    + (" Get in place, then give the cue." if args.wait else ""))
                if args.wait:
                    wait_for_cue()
                else:
                    time.sleep(args.settle)
                say(f"Capturing now. {scene['title']}.")
            print("CAPTURE", flush=True)
            t0 = time.perf_counter()
            frames, fps = read_clip(cap, live)
            if not frames:
                print("frame capture failed", flush=True)
                break
            t1 = time.perf_counter()
            sub = subsample(frames, args.track_frames)
            state, dets = clip_state(yolo, sub, fps * len(sub) / len(frames), window_s=args.clip_s)
            t2 = time.perf_counter()
            answers, model_ms, cpu = predict(state)
            ms = {"capture": round((t1 - t0) * 1000), "track": round((t2 - t1) * 1000), "model": model_ms,
                  "total": round((time.perf_counter() - t0) * 1000)}
            tick_s = 0.8 * tick_s + 0.2 * (ms["total"] / 1000 + 1)
            # not timed: saving clip + frame
            clip_rel, frame_rel = f"clips/{tick:04d}.mp4", f"frames/{tick:04d}.jpg"
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(str(run / clip_rel), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in frames:
                vw.write(f)
            vw.release()
            cv2.imwrite(str(run / frame_rel), sub[-1])
            expected = scene and scene.get("expected")
            if expected:
                correct += sum((answers[q] >= 0.5) == expected[q] for q in QS)
                total += len(QS)
            boxes = boxes_of(dets[-1])
            row = {"tick": tick, "t": round(time.time(), 3), "scene": scene and scene["name"], "scene_tick": k,
                   "round": rnd, "expected": expected, "detect": scene and scene.get("detect"),
                   "frame": frame_rel, "clip": clip_rel, "clip_fps": round(fps, 2), "track_frames": len(sub),
                   "ms": ms, "people": sum(b["cls"] == "person" for b in boxes), "boxes": boxes,
                   "track_boxes": [boxes_of(d) for d in dets], "state": state,
                   "answers": answers, "cpu_pct": cpu, "rss_mb": mem_mb("VmRSS"), "peak_rss_mb": mem_mb("VmHWM"),
                   "temp_c": temp_c(), "watts": power_w()}
            log.write(json.dumps(row) + "\n")
            log.flush()
            view(mode="live", tick=tick, scene=row["scene"], title=scene and scene["title"],
                 scene_index=scene and scenes.index(scene) + 1, scenes=scenes and len(scenes), scene_tick=k,
                 scene_ticks=scene and scene["ticks"], round=rnd, rounds=args.repeat, state=state, boxes=boxes,
                 answers=answers, expected=expected, model=name, ms=ms,
                 score={"correct": correct, "total": total} if total else None, fps=None,
                 rss_mb=row["rss_mb"], temp_c=row["temp_c"], watts=row["watts"], warnings=edge_warnings(boxes),
                 jpeg=jpeg_b64(sub[-1]))
            where = f" {scene['name']} {k}/{scene['ticks']}" if scene else ""
            print(f"[{tick}/{len(plan)}]{where} capture {ms['capture']} track {ms['track']} model {model_ms:.0f} ms | {state}\n"
                  f"    {answers}", flush=True)
    finally:
        cap.release()
        log.close()
        done = sum(1 for _ in open(run / "ticks.jsonl"))
        end = f"Finished. All {len(plan)} captures done" if done == len(plan) else f"Stopped after {done} of {len(plan)} captures"
        say(f"{end}. You can relax, nothing more is being captured." + (f" Score {correct} of {total}." if total else ""))
        print("results:", run, flush=True)


def replay_mode():
    rows = []
    for path in args.states:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"id": r.get("id") or f"tick{r['tick']:04d}", "source": "live" if "tick" in r else "board_sample",
                             "state": r["state"], "expected": r.get("expected")})
    sensor = power_w() is not None
    say(f"Replay of {len(rows)} states on {name}. Idle baseline for {args.idle_s:.0f} seconds."
        + ("" if sensor else " No power sensor: read the meter now, idle."))
    samples = []
    t_end = time.perf_counter() + args.idle_s
    while time.perf_counter() < t_end:
        samples.append(power_w())
        time.sleep(1)
    meta["idle_watts"] = round(statistics.mean(samples), 3) if sensor else None
    load_model()
    save_meta()
    if not sensor:
        say("Model loaded. Read the meter now, loaded and idle. Inference starts in 15 seconds.")
        time.sleep(15)
        say("Inference running. Read the meter now, and once more before it finishes.")
    with (run / "replay.jsonl").open("w") as log:
        for i, r in enumerate(rows, 1):
            answers, ms, cpu = predict(r["state"])
            out = {"i": i, **r, "answers": answers, "ms": ms, "cpu_pct": cpu, "rss_mb": mem_mb("VmRSS"),
                   "peak_rss_mb": mem_mb("VmHWM"), "temp_c": temp_c(), "watts": power_w()}
            log.write(json.dumps(out) + "\n")
            log.flush()
            view(mode="replay", tick=i, state=r["state"], answers=answers, expected=r["expected"], model=name,
                 ms={"model": ms}, rss_mb=out["rss_mb"], temp_c=out["temp_c"], watts=out["watts"], boxes=[], jpeg=None)
            print(f"[{i}/{len(rows)}] {r['source']} {ms:.0f} ms {out['temp_c']}°C", flush=True)
    meds = statistics.median(json.loads(l)["ms"] for l in open(run / "replay.jsonl"))
    say(f"Replay finished. {name} took {meds / 1000:.1f} seconds per decision.")
    print("results:", run, flush=True)


{"frame": frame_mode, "live": live_mode, "replay": replay_mode}[args.mode]()
