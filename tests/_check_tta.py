"""Verify POST /api/recognize honours temporal_crops (1 vs 3) and validates it."""
import base64
import json
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

BASE = "http://127.0.0.1:8000"


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
        print("health:", r.status)

    frames = []
    for i in range(16):
        img = np.full((240, 320, 3), 128, np.uint8)
        cv2.circle(img, (160 + i * 2, 120), 40, (200, 80, 60), -1)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        assert ok
        frames.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())

    ok = True
    for crops in (1, 3):
        t = time.time()
        status, res = post("/api/recognize", {"frames": frames, "temporal_crops": crops})
        dt = time.time() - t
        if status != 200:
            print(f"crops={crops} -> HTTP {status} {res}")
            ok = False
            continue
        print(f"crops={crops} -> HTTP {status} top1={res.get('gloss')} "
              f"conf={res.get('confidence', 0):.2f} temporal_crops={res.get('temporal_crops')} "
              f"input_size={res.get('input_size')} {dt:.1f}s")
        if res.get("temporal_crops") != crops:
            print("  FAIL: server did not echo the requested crop count")
            ok = False

    # default must stay 1 (fast path unchanged for old clients)
    status, res = post("/api/recognize", {"frames": frames})
    print(f"default -> HTTP {status} temporal_crops={res.get('temporal_crops')}")
    if res.get("temporal_crops") != 1:
        print("  FAIL: default is no longer 1")
        ok = False

    # out-of-range must be rejected, not silently clamped
    status, res = post("/api/recognize", {"frames": frames, "temporal_crops": 99})
    print(f"crops=99 -> HTTP {status} (expect 422) {str(res)[:120]}")
    if status != 422:
        print("  FAIL: expected 422 for an out-of-range crop count")
        ok = False

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
