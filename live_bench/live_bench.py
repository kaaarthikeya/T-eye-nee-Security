"""Live A/B benchmark on the UNO Q: camera -> YOLO11n -> text state -> BOTH Laya models.

Each tick grabs one frame, runs YOLO, builds the same text state ~/laya/src/pipeline.py builds,
then feeds that identical state to every model (order alternates per tick). A live scene can't be
replayed, so running both models on the same frames is the fair way to compare them live.

Run on the board, from this directory (or from the Mac via ./run.sh, which speaks the scene prompts):
  ~/laya-env/bin/python live_bench.py --scenes scenes.json --repeat 2   # scripted scenes, scored
  ~/laya-env/bin/python live_bench.py --threads 1 --ticks 20             # latency only
  ~/laya-env/bin/python live_bench.py --camera clip.mp4 --ticks 3       # smoke test without a camera
Output: results/<run_id>/  (layout documented in report.py)
"""
import argparse, hashlib, json, platform, sys, textwrap, time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import cv2, numpy as np, onnxruntime as ort
from report import summarize

LAYA = Path.home() / "laya"
# ~/laya/models ships laya_config.json (JS export format), but ONNXAgent needs rl_agent_config.json.
# default_bundle/ = convaiinnovations/laya's rl_agent_config.json (its max_len and temperatures match
# laya_config.json exactly) + a symlink tokenizer -> ~/laya/models/tokenizer. Rebuild with:
#   hf download convaiinnovations/laya rl_agent_config.json --local-dir default_bundle
#   ln -s ~/laya/models/tokenizer default_bundle/tokenizer
MODELS = {  # name -> (bundle dir with tokenizer + config, onnx graph)
    "default": (Path(__file__).resolve().parent / "default_bundle", LAYA / "models" / "laya.onnx"),
    "uca_int8": (LAYA / "UCA_INT8_Test", LAYA / "UCA_INT8_Test" / "laya.int8.onnx"),
}
QUESTIONS = LAYA / "UCA_INT8_Test" / "questions.json"
YOLO = LAYA / "models" / "yolo11n.onnx"
POLICY = ("Site policy: no open flames; heaters and hot plates must not run unattended; "
          "goggles required at benches; the lab must be empty after hours. Observation: ")
# ponytail: thresholds + detect_people/describe copied from src/pipeline.py (it runs on import, so it
# can't be imported). Tune both together; share the code once pipeline.py gets a main().
LYING_ASPECT, MOTION_THRESH = 1.3, 2.0

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=4, help="ORT intra-op threads for Laya (YOLO stays at 4)")
ap.add_argument("--ticks", type=int, default=50, help="ignored with --scenes")
ap.add_argument("--scenes", type=Path, help="scene script; prompts you and tags each tick with expected answers")
ap.add_argument("--repeat", type=int, default=1, help="run the scene script N times")
ap.add_argument("--settle", type=float, default=25.0,
                help="seconds between a scene prompt and its first tick; covers ~15 s of speech + getting in position")
ap.add_argument("--camera", default="2", help="V4L2 index, or a video file path")
ap.add_argument("--no-policy", action="store_true")
ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
ap.add_argument("--out", type=Path, default=Path("results"))
args = ap.parse_args()


def mem_mb(key):  # VmRSS = now, VmHWM = process peak
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return round(int(line.split()[1]) / 1024, 1)


def temp_c():
    return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:12]


SPOKEN = {"default": "the default model", "uca_int8": "your teammate's model"}


def say(text):  # run.sh on the Mac speaks lines starting with "SAY: " and clicks on "CAPTURE"
    print(f"\n{'=' * 70}\nSAY: {text}\n{'=' * 70}", flush=True)


def secs(s):
    return f"{s / 60:.0f} minutes" if s >= 90 else f"{s:.0f} seconds"


def detect_people(frame):
    img = cv2.cvtColor(cv2.resize(frame, (640, 480)), cv2.COLOR_BGR2RGB)
    t = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    out = yolo.run(None, {yin: t})[0][0].T                 # (6300, 84), class 0 = person
    p = out[out[:, 4] > 0.5]
    if len(p) == 0:
        return []
    boxes = [[int(cx - w / 2), int(cy - h / 2), int(w), int(h)] for cx, cy, w, h in p[:, :4]]
    idx = cv2.dnn.NMSBoxes(boxes, p[:, 4].tolist(), 0.5, 0.45)
    return [boxes[i] for i in np.array(idx).flatten()]


def describe(n, lying, still_s, empty_s):
    if n == 0:
        s = "The room is empty."
        return s + (f" No one has been in the room for {int(empty_s // 60)} minutes." if empty_s >= 120 else "")
    s = f"{n} {'person is' if n == 1 else 'people are'} in the room."
    if lying:
        s += " A person appears to be lying on the floor."
    s += f" There has been no movement for {int(still_s)} seconds." if still_s >= 10 else " People are moving normally."
    return s


def annotate(frame, row):
    img = frame.copy()
    sx, sy = img.shape[1] / 640, img.shape[0] / 480       # boxes are in YOLO's 640x480 space
    for x, y, w, h in row["boxes"]:
        cv2.rectangle(img, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (0, 255, 0), 2)
    short = lambda q: q.split("_")[1]                      # is_emergency -> emergency, ...
    head = f"#{row['tick']} {row['scene'] + ' | ' if row['scene'] else ''}{row['state']}"
    lines = textwrap.wrap(head, 105)
    lines += [f"{n:9s}{m['ms'] / 1000:5.1f}s  " + "  ".join(f"{short(q)} {p:.2f}" for q, p in m["probs"].items())
              for n, m in row["models"].items()]
    if row["expected"]:
        lines.append(f"{'truth':16s}" + "  ".join(f"{short(q)} {'yes' if v else 'no'}" for q, v in row["expected"].items()))
    # small translucent strip along the top: the camera looks down at the floor, so the bottom is where
    # people lie and the top is mostly wall. Plain text on the strip: an outline at a different thickness
    # gets different glyph spacing and ghosts.
    lh, top = 13, 0
    strip = img.copy()
    cv2.rectangle(strip, (0, top), (img.shape[1], 6 + lh * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(strip, 0.55, img, 0.45, 0, img)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (6, top + 10 + lh * i), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return img


scenes = json.loads(args.scenes.read_text()) if args.scenes else None
plan = ([(s, k) for _ in range(args.repeat) for s in scenes for k in range(1, s["ticks"] + 1)]
        if scenes else [(None, 0)] * args.ticks)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
kind = "scenes" if scenes else "free"
run = args.out / f"{stamp}_t{args.threads}_{'nopolicy' if args.no_policy else 'policy'}_{kind}"
(run / "frames").mkdir(parents=True)
questions = json.loads(QUESTIONS.read_text())
prefix = "" if args.no_policy else POLICY
meta = {"schema_version": 1, "run_id": run.name, "started_utc": stamp, "threads": args.threads,
        "policy": not args.no_policy, "policy_text": prefix, "camera": args.camera, "questions": questions,
        "scenes": scenes, "repeat": args.repeat if scenes else None, "settle_s": args.settle if scenes else None,
        "host": platform.node(), "platform": platform.platform(),
        "versions": {"laya": version("laya"), "onnxruntime": ort.__version__, "opencv": cv2.__version__,
                     "numpy": np.__version__},
        "yolo": {"onnx": str(YOLO), "sha12": sha12(YOLO), "threads": 4, "input": "640x480"},
        "temp_c_at_start": temp_c(), "models": {}}

_SessionOptions = ort.SessionOptions
yo = _SessionOptions()
yo.intra_op_num_threads = 4
yolo = ort.InferenceSession(str(YOLO), sess_options=yo, providers=["CPUExecutionProvider"])
yin = yolo.get_inputs()[0].name
meta["rss_before_laya_mb"] = mem_mb("VmRSS")


class ActProbsSession:
    """ponytail: the receptron export (default model) outputs `act_probs` (post-softmax) where laya 0.4.8
    asks for `act_logits`. softmax(log p) == p, so log() restores what laya expects. `noul` comes from
    `logits` and is untouched either way."""

    def __init__(self, session):
        self.session = session

    def __getattr__(self, k):
        return getattr(self.session, k)

    def run(self, names, feeds, *a):
        names = ["act_probs" if n == "act_logits" else n for n in names]
        out = self.session.run(names, feeds, *a)
        return [np.log(np.clip(o, 1e-12, None)) if n == "act_probs" else o for n, o in zip(names, out)]


def laya_options():
    so = _SessionOptions()
    so.intra_op_num_threads = args.threads
    return so


first = (f"The first scene is: {scenes[0]['do']}" if scenes
          else "This run only measures speed, so you can do anything, or stay seated.")
say(f"Benchmark starting. Loading {' and '.join(SPOKEN.get(n, n) for n in args.models)}. "
    f"This takes about one minute, nothing is being captured yet. {first}")
from laya.onnx_agent import ONNXAgent
agents = {}
for name in args.models:
    bundle, onnx = MODELS[name]
    r0, t0 = mem_mb("VmRSS"), time.perf_counter()
    ort.SessionOptions = laya_options  # ponytail: ONNXAgent has no threads arg; it builds ort.SessionOptions() in __init__
    try:
        agents[name] = ONNXAgent(str(bundle), onnx_path=str(onnx))
    finally:
        ort.SessionOptions = _SessionOptions
    if "act_logits" not in [o.name for o in agents[name].session.get_outputs()]:
        agents[name].session = ActProbsSession(agents[name].session)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    agents[name].predict(prefix + "The room is empty.", questions)
    meta["models"][name] = {"bundle": str(bundle), "onnx": str(onnx), "sha12": sha12(onnx),
                            "size_mb": round(onnx.stat().st_size / 2**20, 1), "load_s": round(load_s, 2),
                            "warmup_s": round(time.perf_counter() - t0, 2),
                            "rss_delta_mb": round(mem_mb("VmRSS") - r0, 1),
                            "providers": agents[name].session.get_providers()}
    print(f"loaded {name}: {meta['models'][name]}", flush=True)

live = args.camera.isdigit()
cap = cv2.VideoCapture(int(args.camera), cv2.CAP_V4L2) if live else cv2.VideoCapture(args.camera)
if live:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    sys.exit(f"camera {args.camera} failed to open; check `v4l2-ctl --list-devices`")
for _ in range(5):
    cap.read()
(run / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

names = list(agents)
tick_s = 0.7 + sum(m["warmup_s"] for m in meta["models"].values())   # first guess; replaced by measured ticks
if not scenes:
    say(f"Models loaded. Capturing {len(plan)} frames, one every {tick_s:.0f} seconds or so, "
        f"about {secs(len(plan) * tick_s)} in total. You will hear a click at each capture.")
prev, last_motion, last_person = None, time.time(), time.time()
tick_times = []
log = (run / "ticks.jsonl").open("w")
video = None   # annotated.mp4: one frame per tick (1 fps timelapse), costs a few ms per tick
print(f"RUNNING {run} ({len(plan)} ticks, threads={args.threads}, policy={not args.no_policy})", flush=True)
try:
    for tick, (scene, k) in enumerate(plan, 1):
        if scene and k == 1:
            i = scenes.index(scene)
            rnd = (tick - 1) // sum(s["ticks"] for s in scenes) + 1
            rnd_txt = f"Round {rnd} of {args.repeat}, " if args.repeat > 1 else ""
            if tick == 1:
                lead = "Models loaded. "
            elif i == 0:
                lead = f"Round {rnd - 1} complete. "
            else:
                lead = "Scene complete. "
            say(f"{lead}{rnd_txt}scene {i + 1} of {len(scenes)}. {scene.get('title', scene['name'])}. {scene['do']} "
                f"Capturing starts when you hear: capturing now. It lasts about {secs(scene['ticks'] * tick_s)}, "
                f"{scene['ticks']} clicks. Keep doing this until the next announcement.")
            time.sleep(args.settle)
            say(f"Capturing now. {scene.get('title', scene['name'])}.")
        print("CAPTURE", flush=True)
        tc = time.perf_counter()
        for _ in range(3 if live else 0):
            cap.grab()                                      # drop frames buffered during the last slow tick
        ok, frame = cap.read() if not live else cap.retrieve()
        if not ok:
            print("frame capture failed", flush=True)
            break
        capture_ms = (time.perf_counter() - tc) * 1000
        ty = time.perf_counter()
        people = detect_people(frame)
        yolo_ms = (time.perf_counter() - ty) * 1000
        # motion = change since the previous tick (ticks are seconds apart because Laya is slow)
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        motion = float(cv2.absdiff(gray, prev).mean()) if prev is not None else 0.0
        prev, now = gray, time.time()
        if motion > MOTION_THRESH:
            last_motion = now
        if people:
            last_person = now
        still_s, empty_s = now - last_motion, 0.0 if people else now - last_person
        lying = any(w / max(h, 1) > LYING_ASPECT for _, _, w, h in people)
        state = describe(len(people), lying, still_s, empty_s)
        frame_rel = f"frames/{tick:04d}.jpg"
        cv2.imwrite(str(run / frame_rel), frame)

        order = names if tick % 2 else names[::-1]         # alternate who runs first
        res = {}
        for n in order:
            tl = time.perf_counter()
            r = agents[n].predict(prefix + state, questions)
            res[n] = {"ms": round((time.perf_counter() - tl) * 1000, 1),
                      "probs": {q: round(float(r["answers"][q]["noul"]), 4) for q in questions},
                      "truncated": bool(r.get("usage", {}).get("truncated", False))}
        row = {"tick": tick, "t": round(now, 3), "frame": frame_rel,
               "scene": scene and scene["name"], "scene_tick": k,
               "expected": scene and scene.get("expected"), "detect_expected": scene and scene.get("detect"),
               "capture_ms": round(capture_ms, 1), "yolo_ms": round(yolo_ms, 1),
               "people": len(people), "boxes": people, "lying": lying,
               "motion": round(motion, 2), "still_s": round(still_s, 1), "empty_s": round(empty_s, 1),
               "state": state, "order": order, "models": {n: res[n] for n in names},
               "temp_c": temp_c(), "rss_mb": mem_mb("VmRSS"), "peak_rss_mb": mem_mb("VmHWM")}
        log.write(json.dumps(row) + "\n")
        log.flush()
        img = annotate(frame, row)
        if video is None:
            video = cv2.VideoWriter(str(run / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1,
                                    (img.shape[1], img.shape[0]))
        video.write(img)
        tick_times.append(time.perf_counter() - tc)
        tick_s = sum(tick_times[-5:]) / len(tick_times[-5:])
        where = f" {scene['name']} {k}/{scene['ticks']}" if scene else ""
        print(f"[{tick}/{len(plan)}]{where} {temp_c():.0f}°C yolo {yolo_ms:.0f}ms | {state}", flush=True)
        for n in names:
            print(f"    {n:9s} {res[n]['ms']:7.0f} ms  {res[n]['probs']}", flush=True)
finally:
    cap.release()
    log.close()
    if video is not None:
        video.release()
    rows = [json.loads(l) for l in (run / "ticks.jsonl").read_text().splitlines() if l.strip()]
    end = f"Finished. All {len(plan)} captures done" if len(rows) == len(plan) else \
          f"Stopped early after {len(rows)} of {len(plan)} captures"
    speed = ""
    if rows:
        s = summarize(rows)
        (run / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        print(json.dumps({k: s[k] for k in ("ticks", "models", "comparison", "scenes", "peak_rss_mb", "temp_c")},
                         indent=2))
        speed = " ".join(f"{SPOKEN.get(n, n).capitalize()} took {m['laya_ms']['p50'] / 1000:.1f} seconds per decision."
                         for n, m in s["models"].items())
    say(f"{end}. You can relax, nothing more is being captured. {speed} Results are saved.")
    print("results:", run, flush=True)
