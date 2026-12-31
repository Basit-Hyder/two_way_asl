"""Validate the generated Colab notebook.

Two stages:
  1. structure  - JSON/nbformat, every code cell parses, functions are
                  defined before they are used.
  2. behaviour  - executes the dataset cell's helper functions (with stubbed
                  torch/decord/transformers) and asserts on crop_to_box,
                  sample_indices and ensure_local, so what is tested is
                  exactly the source Colab will run.

Run:
    python -m tools.check_notebook
"""
from __future__ import annotations

import ast
import json
import re
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "train" / "colab_train_wlasl.ipynb"


def check_structure() -> bool:
    if not NB.exists():
        print(f"missing {NB}")
        return False

    nb = json.loads(NB.read_text(encoding="utf-8"))
    print(f"nbformat {nb['nbformat']}.{nb['nbformat_minor']}  "
          f"cells {len(nb['cells'])}")

    if nb["nbformat"] != 4:
        print("FAIL: expected nbformat 4")
        return False

    ok = True
    defined: dict[str, int] = {}
    used: list[tuple[str, int]] = []

    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        head = next((l.strip() for l in src.split("\n") if l.strip()), "")
        print(f"  [{i:2d}] {cell['cell_type']:8s} {head[:72]}")

        if cell["cell_type"] != "code":
            continue

        # IPython magics are not valid Python; strip them for the parse check.
        stripped = "\n".join(
            l for l in src.split("\n")
            if not l.lstrip().startswith(("%", "!"))
        )
        try:
            ast.parse(stripped)
        except SyntaxError as exc:
            print(f"      SYNTAX ERROR line {exc.lineno}: {exc.msg}")
            ok = False
            continue

        for m in re.finditer(r"^def (\w+)", stripped, re.M):
            defined.setdefault(m.group(1), i)
        # A `def name(` line is the definition, not a call site - skip it so a
        # function does not appear to be used before it exists.
        for name in ("evaluate", "topk_counts"):
            for line in stripped.split("\n"):
                if re.match(rf"\s*def\s+{name}\s*\(", line):
                    continue
                if re.search(rf"\b{name}\s*\(", line):
                    used.append((name, i))
                    break

    print()
    for name, cell_i in sorted(set(used)):
        d = defined.get(name)
        good = d is not None and d < cell_i
        print(f"{name}: defined in cell {d}, first used in cell {cell_i} -> "
              f"{'OK' if good else 'ORDER PROBLEM'}")
        if not good:
            ok = False

    # Every notebook must be loadable by nbformat if it is installed.
    try:
        import nbformat  # type: ignore
        nbformat.validate(nbformat.read(str(NB), as_version=4))
        print("nbformat.validate: OK")
    except ImportError:
        print("nbformat not installed - skipped schema validation")
    except Exception as exc:                       # noqa: BLE001
        print(f"nbformat.validate FAILED: {exc}")
        ok = False

    return ok


def cell_source(nb: dict, prefix: str) -> str:
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if src.lstrip().startswith(prefix):
            return src
    raise SystemExit(f"cell starting with {prefix!r} not found")


def check_cell_behaviour() -> bool:
    """Run the notebook's own dataset helpers and assert on their output."""
    nb = json.loads(NB.read_text(encoding="utf-8"))
    src5 = cell_source(nb, "# 5) Dataset")
    if "load_dataset" in src5:
        print("FAIL: cell 5 still calls load_dataset (the mirror has no split)")
        return False

    # Stub the heavy imports so only the helper functions execute.
    decord = types.ModuleType("decord")
    decord.bridge = types.SimpleNamespace(set_bridge=lambda *_: None)
    decord.VideoReader = object
    torch_utils = types.ModuleType("torch.utils")
    torch_data = types.ModuleType("torch.utils.data")
    torch_data.Dataset = object
    torch_utils.data = torch_data
    torch = types.ModuleType("torch")
    torch.utils = torch_utils
    torch.tensor = lambda *a, **k: None
    transformers = types.ModuleType("transformers")
    # Mirrors the transformers>=5 signature (first arg renamed from `videos`
    # to `images`): a stub that accepted ANY kwargs would silently hide the
    # notebook calling the old keyword.
    transformers.AutoImageProcessor = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: (lambda images, return_tensors: None))
    sys.modules["decord"] = decord
    sys.modules["torch"] = torch
    sys.modules["torch.utils"] = torch_utils
    sys.modules["torch.utils.data"] = torch_data
    sys.modules["transformers"] = transformers

    urllib = __import__("urllib.request", fromlist=["request"])
    ns = {
        "np": np, "decord": decord, "Dataset": object,
        "AutoImageProcessor": transformers.AutoImageProcessor,
        "Path": Path, "urllib": urllib,
        "CFG": types.SimpleNamespace(base_model="stub"),
        "DATA": ROOT / "datasets", "torch": torch,
        "print": lambda *a, **k: None,
    }
    helpers = src5.split("class WlaslClip")[0]
    exec(compile(helpers, "<cell5>", "exec"), ns)

    crop_to_box = ns["crop_to_box"]
    sample_indices = ns["sample_indices"]
    ensure_local = ns["ensure_local"]

    fails: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"  {'PASS' if cond else 'FAIL'} {name}" + (f" {detail}"
                                                          if not cond else ""))
        if not cond:
            fails.append(name)

    # --- crop_to_box: (T, H, W, C) must be sliced on the SPATIAL axes -----
    frames = np.arange(2 * 480 * 640 * 3, dtype=np.uint8).reshape(2, 480, 640, 3)
    out = crop_to_box(frames, [100, 50, 300, 250])
    check("valid box shape", out.shape == (2, 200, 200, 3), str(out.shape))
    check("valid box content",
          out.shape == (2, 200, 200, 3) and
          np.array_equal(out[0], frames[0, 50:250, 100:300]))

    check("None bbox untouched", crop_to_box(frames, None) is frames)
    check("short bbox untouched", crop_to_box(frames, [1, 2, 3]) is frames)
    check("tiny bbox untouched", crop_to_box(frames, [10, 10, 12, 12]) is frames)
    out_oob = crop_to_box(frames, [-50, -50, 5000, 5000])
    check("out-of-bounds clamped", out_oob.shape == (2, 480, 640, 3),
          str(out_oob.shape))

    # --- sample_indices ---------------------------------------------------
    short = sample_indices(10, 16, None)
    check("short clip padded to 16", len(short) == 16, str(short))
    idx = sample_indices(100, 16, None)
    check("eval deterministic",
          np.array_equal(idx, sample_indices(100, 16, None)))
    check("eval evenly spaced", idx[0] == 0 and idx[-1] == 99, str(idx[:3]))
    jit = sample_indices(100, 16, np.random.default_rng(0))
    check("train jittered in range",
          len(jit) == 16 and jit.min() >= 0 and jit.max() <= 99,
          str((int(jit.min()), int(jit.max()))))
    check("train jittered differs", not np.array_equal(jit, idx))
    check("zero-length clip -> None", sample_indices(0, 16, None) is None)

    # --- ensure_local: a present file is reused, never re-downloaded ------
    fake = ROOT / "datasets" / "wlasl" / "_probe.mp4"
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_bytes(b"x" * 10)
    try:
        got = ensure_local("https://example.invalid/_probe.mp4")
        check("ensure_local reuses cache", got == fake, str(got))
    finally:
        fake.unlink(missing_ok=True)

    return not fails


def main() -> int:
    if not NB.exists():
        print(f"missing {NB}")
        return 1

    ok_structure = check_structure()
    print("\n-- dataset-cell behaviour --")
    ok_behaviour = check_cell_behaviour()

    ok = ok_structure and ok_behaviour
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
