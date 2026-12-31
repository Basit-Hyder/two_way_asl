"""
Integration test against a RUNNING server (python run.py in another terminal).

    python -m tests.api_test

Checks every HTTP endpoint end-to-end, including one real prediction through
the pretrained model using a synthetic video clip.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Override with ASL_TEST_BASE=http://127.0.0.1:8010 to test a second server
# instance without disturbing the one already running on port 8000.
BASE = os.environ.get("ASL_TEST_BASE", "http://127.0.0.1:8000").rstrip("/")
FAILURES: list[str] = []


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def post(path: str, payload: dict, timeout: int = 120):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"detail": body}


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    # ---------------------------------------------------------------- status
    try:
        code, status = get("/api/status")
    except Exception as exc:                       # noqa: BLE001
        print(f"[FAIL] server not reachable at {BASE}: {exc}")
        print("       Start it first with:  python run.py")
        return 1

    check("GET /api/status", code == 200)
    check("status lists both pretrained models", len(status.get("models", [])) == 2)
    check("library stats present", bool(status.get("library", {}).get("signs")))
    print(f"       warmup: {status['warmup']['state']} - {status['warmup']['message']}")
    for m in status["models"]:
        print(f"       model {m['key']}: downloaded={m['downloaded']} "
              f"loaded={m['loaded']} top1={m['published_top1']:.3f}")

    # ------------------------------------------------------- sign library
    code, signs = get("/api/signs")
    check("GET /api/signs", code == 200 and "signs" in signs and "alphabet" in signs,
          f"{len(signs.get('signs', {}))} signs, {len(signs.get('alphabet', {}))} letters")

    code, vocab = get("/api/vocabulary")
    total_listed = sum(len(c["signs"]) for c in vocab.get("categories", []))
    check("GET /api/vocabulary covers every sign",
          code == 200 and total_listed == len(signs.get("signs", {})),
          f"{total_listed} listed")

    code, sentences = get("/api/sentences")
    check("GET /api/sentences", code == 200 and sentences["count"] >= 20,
          f"{sentences['count']} sentences")

    # ----------------------------------------------------------- translate
    cases = [
        ("Hello, how are you?", ["HELLO", "YOU", "HOW"]),
        ("What is your name?", ["YOUR", "NAME", "WHAT"]),
        ("I am going to school.", ["ME", "GO", "SCHOOL"]),
        ("Thank you for helping me.", ["HELP", "THANK-YOU"]),
        ("Good morning, everyone.", ["GOOD-MORNING", "EVERYONE"]),
        ("I do not understand.", ["NOT"]),
        ("Can you please help me?", ["HELP"]),
    ]
    for text, expected_tokens in cases:
        code, res = post("/api/translate", {"text": text})
        gloss = res.get("gloss", "")
        ok = code == 200 and all(t in gloss.split() or t in gloss for t in expected_tokens)
        check(f"translate: {text!r}", ok, f"gloss={gloss!r}")

    # unknown word -> must be reported, never faked
    code, res = post("/api/translate", {"text": "I study quantum chromodynamics."})
    check("unknown words are flagged (no fake signs)",
          code == 200 and res.get("fingerspelled_count", 0) > 0,
          f"fingerspelled={res.get('fingerspelled_count')}")

    # empty input -> friendly 400
    code, res = post("/api/translate", {"text": "   "})
    check("empty sentence -> HTTP 400", code == 400, str(res.get("detail", ""))[:60])

    # WH word must stay LAST even when negation is added (rule 2b/2c order)
    code, res = post("/api/translate", {"text": "Why not come?"})
    toks = res.get("gloss", "").split()
    check("negation keeps the WH word last",
          code == 200 and bool(toks) and toks[-1] == "WHY",
          f"gloss={res.get('gloss')!r}")

    # an opening auxiliary in a COMMAND is not a yes/no question
    code, res = post("/api/translate", {"text": "Do not open the door."})
    check("imperative gets no question classification",
          code == 200 and res.get("question") is None,
          f"question={res.get('question')!r}")

    # ----------------------------------------------------------- recognize
    # Build a synthetic 16-frame clip (coloured noise) to exercise the whole
    # pipeline: base64 -> decode -> preprocess -> pretrained model -> JSON.
    print("\nRunning one REAL prediction through the pretrained model "
          "(first one loads the weights, can take ~60 s)...")
    try:
        import cv2
        import numpy as np
    except ImportError:
        check("recognize (needs opencv-python + numpy)", False, "not installed")
    else:
        rng = np.random.default_rng(0)
        frames = []
        for _ in range(16):
            img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
            img = cv2.putText(img, "ASL", (40, 240), cv2.FONT_HERSHEY_SIMPLEX,
                              3, (255, 255, 255), 6)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames.append("data:image/jpeg;base64," +
                          base64.b64encode(buf.tobytes()).decode("ascii"))

        t0 = time.time()
        code, res = post("/api/recognize", {"frames": frames}, timeout=300)
        dt = time.time() - t0
        if code == 200:
            top = res.get("top_k", [])
            total = sum(i["confidence"] for i in top)
            check("POST /api/recognize returns a real prediction",
                  bool(res.get("gloss")) and res.get("num_classes") == 100,
                  f"'{res['gloss']}' {res['confidence']*100:.1f}% in {dt:.1f}s")
            check("top-5 probabilities are real softmax output",
                  0 < total <= 1.0001 and len(top) >= 1,
                  f"sum(top-5)={total*100:.1f}%")
            check("published accuracy included (not invented)",
                  abs(res.get("published_top1", 0) - 0.5697674418604651) < 1e-9)
        else:
            check("POST /api/recognize", False, f"HTTP {code}: {res.get('detail')}")

        # broken frame -> friendly 400, not a crash
        code, res = post("/api/recognize", {"frames": ["data:image/jpeg;base64,not-an-image"]})
        check("corrupt frame -> HTTP 400 with a clear message",
              code == 400 and "detail" in res, str(res.get("detail", ""))[:60])

        # mixed resolutions (only reachable by non-browser clients) used to
        # die inside np.stack as a 500 -> must be a clean 400.
        img2 = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        ok2, buf2 = cv2.imencode(".jpg", img2)
        small = ("data:image/jpeg;base64," +
                 base64.b64encode(buf2.tobytes()).decode("ascii"))
        code, res = post("/api/recognize", {"frames": [frames[0], small]})
        check("mixed frame sizes -> HTTP 400 with a clear message",
              code == 400 and "resolution" in str(res.get("detail", "")),
              str(res.get("detail", ""))[:70])

        # two-window TTA path (temporal_crops=2 used to degenerate into two
        # left-aligned windows) must still run end-to-end.
        code, res = post("/api/recognize", {"frames": frames, "temporal_crops": 2},
                         timeout=300)
        check("temporal_crops=2 (two-window TTA) -> real prediction",
              code == 200 and bool(res.get("gloss")) and res.get("temporal_crops") == 2,
              f"HTTP {code} gloss={res.get('gloss')!r}")

    # --------------------------------------------------- static recognize
    # 21 synthetic landmarks shaped like an open hand (wrist at bottom,
    # fingers pointing up) - enough to exercise normalization + the MLP.
    synth = [[0.50, 0.85, 0.0]]                     # wrist (0)
    for fx in (0.35, 0.42, 0.50, 0.58, 0.65):       # 5 fingers x 4 joints
        for j in range(1, 5):
            synth.append([fx, 0.85 - 0.14 * j, 0.0])
    code, res = post("/api/recognize_static", {"landmarks": synth})
    if code == 200:
        check("POST /api/recognize_static returns a letter",
              res.get("gloss") in [chr(c) for c in range(65, 91)],
              f"'{res.get('gloss')}' {res.get('confidence', 0)*100:.1f}% "
              f"certain={res.get('certain')}")
        check("static model reports 26 classes + real dataset",
              res.get("num_classes") == 26 and "alphabets" in res.get("dataset", ""),
              str(res.get("dataset", ""))[:50])
        top = res.get("top_k", [])
        check("static top-k confidences are bounded probabilities",
              bool(top) and all(0 <= i["confidence"] <= 1 for i in top),
              f"{len(top)} entries")
    else:
        check("POST /api/recognize_static", False,
              f"HTTP {code}: {res.get('detail')}")

    code, res = post("/api/recognize_static", {"landmarks": synth[:10]})
    check("wrong landmark count -> HTTP 400", code == 400,
          str(res.get("detail", ""))[:60])

    # right count but broken inner shape must also be a clean 400 (it used
    # to escape as IndexError -> HTTP 500).
    code, res = post("/api/recognize_static", {"landmarks": [[0.5]] * 21})
    check("malformed landmark row -> HTTP 400", code == 400,
          str(res.get("detail", ""))[:60])

    # --------------------------------------------------------------- model
    code, res = post("/api/model/load", {"key": "does-not-exist"})
    check("unknown model key -> HTTP 400", code == 400)

    # ---------------------------------------------------------------- done
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + ", ".join(FAILURES))
        return 1
    print("ALL API TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
