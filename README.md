# 🤟 Two-Way American Sign Language (ASL) Recognition & Translation System

A complete, working AI project that translates **in both directions**:

| Direction | What the user does | What the system does |
|---|---|---|
| **A. Voice/Text → Sign** | Speaks into the microphone (or types an English sentence) | NLP applies real ASL grammar rules → shows the **ASL gloss + ordered sign sequence** (every grammar rule applied, fingerspelling marked) |
| **B. Sign → Text/Voice** | Performs an ASL sign in front of the webcam | A **pretrained VideoMAE transformer** (WLASL weights, auto-downloaded) classifies a 3.2-second clip → shows the word + real confidence → **speaks it aloud** through the speakers |

No training step, no manual dataset collection: the recognition model is a real,
publicly published pretrained checkpoint that downloads and loads automatically
when the app starts.

---

## Table of contents

1. [How it works](#how-it-works)
2. [Installation](#installation)
3. [Running the app](#running-the-app)
4. [Keeping the project updated — Update Center](#keeping-the-project-updated--update-center)
5. [Using Feature A – voice/text to sign sequence](#using-feature-a--voicetext-to-sign-sequence)
6. [Using Feature B – sign to text and speech](#using-feature-b--sign-to-text-and-speech)
7. [Pretrained model details (honest numbers)](#pretrained-model-details-honest-numbers)
8. [Measured accuracy (computed by this project)](#measured-accuracy-computed-by-this-project)
9. [Datasets & sources](#datasets--sources)
10. [Project structure](#project-structure)
11. [API reference](#api-reference)
12. [Tests](#tests)
13. [Limitations (please read)](#limitations-please-read)
14. [Troubleshooting](#troubleshooting)

---

## How it works

```
FEATURE A:  English  →  ASL gloss + sign sequence
┌──────────┐   ┌──────────────────────┐   ┌───────────────────────┐   ┌──────────────┐
│ Mic /    │──▶│ Speech-to-text       │──▶│ NLP: ASL grammar      │──▶│ Sign         │
│ textbox  │   │ (Web Speech API)     │   │ engine + sign library │   │ sequence     │
└──────────┘   └──────────────────────┘   │ topic-comment, WH-    │   │ (ordered     │
                                          │ final, drop articles/ │   │  gloss steps │
                                          │ copula, fingerspelling│   │  + rules)    │
                                          └───────────────────────┘   └──────────────┘

FEATURE B:  ASL sign  →  text + speech
┌──────────┐   ┌──────────────────────┐   ┌───────────────────────┐   ┌──────────────┐
│ Webcam   │──▶│ 16 frames / 3.2 s    │──▶│ Pretrained VideoMAE   │──▶│ Word + top-5 │
│ (browser)│   │ sent as JPEG base64  │   │ (WLASL-100, 100 gloss)│   │ + speech out │
└──────────┘   └──────────────────────┘   └───────────────────────┘   └──────────────┘
```

* **Backend:** Python + FastAPI (`backend/`) – translation engine, model manager, REST API.
* **Frontend:** plain HTML/CSS/JS (`frontend/`) – no build step, no framework.
* **Model:** `Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8` from Hugging Face
  (≈345 MB, CC-BY-NC-4.0), loaded with `transformers` + CPU PyTorch.

---

## Installation

Requirements: **Python 3.10–3.14**, a webcam, Chrome or Edge for speech input/output,
about 1 GB of free disk space (model weights ≈345 MB).

```bash
# 1. Get the code
cd two_way_asl

# 2. (Recommended) virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Recommended on Windows/CPU) smaller CPU-only PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> The first launch downloads the pretrained weights automatically
> (`models/Shawon16__VideoMAE_...`, ≈345 MB) – you never train anything.

---

## Running the app

```bash
python run.py
```

Then open **http://127.0.0.1:8000** in Chrome or Edge.

The dashboard has four tabs in a modern dark-glass UI:

| Tab | What it does |
|---|---|
| 🗣️ **Voice / Text → Sign** | type or speak English → ASL gloss → ordered sign sequence + grammar notes |
| 📷 **Sign → Text & Voice** | webcam → live letter/gesture readout → WLASL prediction → speech |
| 📚 **Vocabulary & Model Info** | every sign in the library (285 signs + 26 letters) + honest model/dataset numbers |
| ⚙ **Update & Health** | project status, `git pull`, one-click retraining (see below) |

On start-up the status pill in the header shows the model downloading/loading
(`⏳ …` → `✅ Model ready: WLASL-100 (fast, recommended)`). Wait for the ✅
before using Feature B. API documentation is at http://127.0.0.1:8000/docs.

---

## Keeping the project updated — Update Center

The **⚙ Update & Health** tab makes the project self-maintaining:

* **Status cards** — current git commit, letter-model top-1 accuracy,
  training-sample count and how many datasets are on disk, plus a one-line
  health check (datasets + model + Python packages).
* **⬇ Pull latest code** — runs `git fetch` + `git pull --ff-only origin main`
  on the project and tells you the new commit. Local edits that would
  conflict are reported instead of being silently overwritten.
* **🧠 Retrain letter model** — re-runs the full 3-source pipeline
  (`python -m tools.build_static_alphabet --skip-refs`) as a background job
  with a **live progress bar and log**. Because landmark extraction is cached
  (`datasets/static_cache/*.npz`), a retrain takes **~1 minute**. The current
  model is backed up first and is **automatically restored if the new model
  scores worse**, and the running server **hot-reloads** the result — no
  restart needed.

Both actions are plain HTTP endpoints (`POST /api/update/run`), so you can
also drive them from a script or CI. Only one job runs at a time.

---

## Using Feature A – voice/text to sign sequence

1. Open the **🗣️ Voice / Text → Sign** tab.
2. Click the **microphone** and say a sentence (e.g. *"Hello, how are you?"*),
   or simply **type** it. Example-sentence chips are provided.
3. Press **Translate to ASL →**.
4. The middle panel shows:
   * the **ASL gloss** (the actual sign order, e.g. `YOUR NAME WHAT`),
   * every **grammar rule** that was applied (phrasebook match, dropped article,
     WH-word moved to the end, negation placed last, …),
   * honest warnings when a word has **no sign animation** (it is
     **fingerspelled** letter by letter – which is real ASL practice – or clearly
     marked *unsupported*; nothing is ever faked).
5. The **Sign sequence** panel lists every step in order — each gloss tagged
   `sign`, `fingerspell` (performed letter by letter) or ⚠ `unsupported`, so
   the gloss order the translator produced stays fully visible.
6. The translation meta shows the **question type** when one applies
   (`wh` / `yes-no`) — WH-word placement at the end is one of the gloss rules
   listed above.

Supported sentences include all the classics (*My name is Ahmed.*, *Thank you for
helping me.*, *Where are you going?*, *Good morning, everyone.*, *See you
tomorrow.*, …) plus arbitrary sentences built from the **285-sign** gloss
library.

---

## Using Feature B – sign to text and speech

1. Open the **📷 Sign → Text & Voice** tab.
2. Press **📷 Start camera** and allow webcam access.
3. Position yourself ~1 m away, **upper body and hand in frame**, palm toward
   the camera, plain background (on-screen instructions repeat this).
4. **No button needed** — detection is fully automatic, in **two steps**:
   hold **still for ~1.5 s** to **arm** the recorder, then **perform the
   full sign** while the **“SIGN NOW”** countdown runs. The app records a
   3.2 s clip (16 frames), sends it to the pretrained model (≈5–35 s on CPU
   depending on the *Better accuracy* setting) and shows the result. After
   each prediction it waits for you to change pose, so the same held sign
   never re-fires. (Arming while still and *moving during* the recording is
   essential — a model trained on video needs the movement, not a frozen
   pose.)
5. **Only 100 words can be predicted** — the model is a 100-class WLASL
   checkpoint. The **chip list beside the camera** shows exactly those words;
   tap a chip to see its reference photo. Signing anything else (HELLO,
   NAME, …) can never come out right, so stick to the chips.
6. **Fingerspelling fallback:** while your hand is tracked, each confident
   letter you hold for ~0.7 s is appended to the **“Fingerspelled:”** row —
   build any word letter by letter, then lower your hand to clear it. This
   works for *words outside* the 100-class vocabulary.
7. The **reference photo of the predicted sign** appears beside the camera —
   copy the pose to improve accuracy. Click any **top-5** row, a **chip**, or
   use the *Practise a sign* dropdown to show a different sign's reference.
8. The result panel shows:
   * the **recognized WLASL gloss** (e.g. `THANK YOU`),
   * the **real softmax confidence** and the **top-5 alternatives** as bars,
     with a clear warning when confidence is low,
   * model details including the **published test accuracy** of the checkpoint,
   * the result **spoken aloud** (optional, toggleable), plus **🔊 Speak**
     and **🔁 Repeat** buttons.
9. A **transcript** builds up and a **prediction history table** (time, sign,
   confidence, model) can be cleared with one button.

---

## Pretrained model details (honest numbers)

These numbers come from each checkpoint's own `test_results.json` / model card
on Hugging Face – they are **not** invented by this project:

| | WLASL-100 (default) | WLASL-2000 |
|---|---|---|
| Purpose | fast, recommended for demos | large vocabulary |
| Hugging Face repo | [`Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8`](https://huggingface.co/Shawon16/VideoMAE_Base_WLASL_100_200_epochs_p20_SR_8) | [`Shawon16/VideoMAE_WLASL_2000_200_epochs_p20_SR_8_kinetics`](https://huggingface.co/Shawon16/VideoMAE_WLASL_2000_200_epochs_p20_SR_8_kinetics) |
| Architecture | VideoMAE-Base (video transformer) | VideoMAE-Base |
| Classes (glosses) | 100 | 2000 |
| Input | 16 video frames | 16 video frames |
| Published **top-1** accuracy | **57.0 %** | 6.9 % |
| Published **top-5** accuracy | 82.2 % | 12.4 % |
| Published F1 | 0.539 | 0.059 |
| Size | ≈345 MB | ≈351 MB |
| License | CC-BY-NC-4.0 (non-commercial) | CC-BY-NC-4.0 |

Switch models from the **📚 Vocabulary & Model Info** tab (*Load this model*).

**What this means in practice:** with WLASL-100 roughly 4 of 10 clips are
classified correctly, and the top-5 list is right ~8 of 10 times – always check
the confidence and top-5 panel. WLASL-2000 ships for scale, but its published
accuracy is low; the UI shows these numbers so expectations stay honest.

---

## Measured accuracy (computed by this project)

Every number below was produced by running the scripts in `tests/` on this
machine — none is copied from a model card.

### Direction A — English text → ASL gloss (`python -m tests.eval_text_to_sign --n 500`, seed 42)

| Metric | Score |
|---|---|
| **Content-word F1** (the words that carry meaning) | **95.25 %** |
| Content-word F1 with dataset-artifact repair | 96.94 % |
| Content-word exact match (whole sentence right) | 57.00 % |
| Raw-gloss F1 (includes dataset quirks like `THE` deletion) | 66.18 % |
| Raw-gloss exact match | 7.40 % |

Held-out rows of `achrafothman/aslg_pc12` (odd rows never touch the lexicon).
The raw/content gap is the dataset's own artifact — 0 of 87,710 gloss tokens
contain `THE`, so any evaluation that scores `THE` punishes the translator for
the corpus's defect; `repair_artifact()` reports the second, labelled number.

### Direction B — sign video → text (`python -m tests.eval_sign_to_text`)

Random sample of the HF mirror (seed 42, requested n = 200):

| Configuration | scored | top-1 | top-5 |
|---|---|---|---|
| plain single pass | 198 | 91.41 % | 96.46 % |
| + signer-bbox crop (`--box`) | 198 | 91.41 % | 96.46 % |
| 3-pass TTA only (`--crops 3`) | 198 | 89.90 % | 96.97 % |
| + bbox + 3-pass TTA (`--box --crops 3`) | 191 | 89.53 % | 96.86 % |

**Read these with care:** the HF mirror has **no split field**, so this sample
mixes the model's own training clips into the set — it is *not* comparable to
the model card's 56.98 %. It is still useful as a *paired* comparison (same
clips across rows) and it established three facts:

* `--box` really changes the input — all 198 confidences and 186 of 198 top-5
  lists differ — but the 7 changed top-1 predictions cancelled exactly
  (−1+1+1+0−1−1+1 = 0), because **WLASL clips are already tightly framed**.
* 3-pass TTA on identical clips (91.41 → 89.90 top-1, 96.46 → 96.97 top-5)
  **trades ~1.5 top-1 points for ~0.5 top-5 points** — it widens the net
  rather than sharpening the single best guess.
* The real problem is the *webcam's* wide shot, which `--box` cannot reproduce
  on dataset clips. `python -m tests.eval_webcam_gap` measures it — see the
  **Webcam domain gap** table below (spoiler: −50 points, fully recovered by
  the capture crop).

### The honest, model-card-comparable number — official WLASL test split

`python -m tests.eval_sign_to_text --official test` against the upstream
`test` assignment joined to the mirror — the retry run scored **all 100
mirrored test clips, zero skipped**:

| pipeline | scored | top-1 | top-5 |
|---|---|---|---|
| plain single pass | 99* | 60.61 % | 83.84 % |
| **bbox crop + 3-pass TTA (what the app ships)** | **100** | **63.00 %** | **89.00 %** |
| model card (same split, same 100 glosses) | ~100 | 56.98 % | 82.17 % |

That is **+6.0 top-1 / +6.8 top-5 points** over the published numbers on the
same official test split, same 100 glosses, with no clips skipped.
(*the plain run lost one clip to a transient download failure — its earlier
attempt with 12 timeouts is superseded by this one.)

### Webcam domain gap — why the capture crop exists (`python -m tests.eval_webcam_gap`)

60 official test clips (seed 42), each shown to the model three ways: its
native tight framing, a simulated **wide webcam shot** (signer shrunk to 40 %
of a 640×480 frame), and that same wide shot **cropped back to the signer** —
exactly what the app's capture box does:

| framing | top-1 | top-5 |
|---|---|---|
| tight (the model's native framing) | 61.67 % | 83.33 % |
| wide (what the app used to send) | **11.67 %** | 28.33 % |
| **cropped (what the app sends now)** | **63.33 %** | **83.33 %** |

A wide shot costs **50 points** of top-1 — and the capture crop recovers
**51.7 points (103 % of the gap)**, ending up *above* the native framing
(the crop is a slightly tighter re-frame than the dataset's own). This is the
single biggest accuracy win in the sign→text direction, and it is on by
default in the UI.

### Live static letters — this project's own trained model (Phase 3)

The full-sign VideoMAE model takes 11–33 s per prediction on CPU, so it can
never drive a *live* readout. Phase 3 therefore trains the project's **own**
classifier (`python -m tools.build_static_alphabet`) on **three pooled public
datasets** and serves it from `POST /api/recognize_static` (**< 1 ms** on CPU):

* **Datasets** (all Hugging Face, auto-downloaded, all A–Z labels):

  | source | what it is | license | test top-1 |
  |---|---|---|---|
  | `Marxulia/asl_sign_languages_alphabets_v03` | 10,873 alphabet images → MediaPipe | card lists no license (non-commercial educational use) | 93.63 % |
  | `sid220/asl-now-fingerspelling` | **real-webcam** fingerspelling: 2,122 JSON files that *already are* 21 MediaPipe landmarks | **MIT** | **96.03 %** |
  | `EitanG98/asl_letters` | Roboflow alphabet photos (672 usable) → MediaPipe | **Unlicense** | 87.30 % (small n) |

* **Method** — MediaPipe extracts 21 hand landmarks per image (the ASLNow!
  source ships landmarks directly, so it needs no extraction) → a shared
  normalization (wrist origin, unit scale, canonical rotation — the *same*
  function runs at train time and at serve time, so the two can never drift)
  → stratified 80/20 split (seed 42) → ×5 geometric augmentation **with
  mirror-flip** on the train side only (no ASL letter is the mirror of a
  different letter, so labels stay valid) → `MLPClassifier(128, 64)`,
  up to 150 iterations with early stopping. Landmark extraction is
  **cached** in `datasets/static_cache/*.npz`, so a full retrain takes
  **~1 minute** (the Update Center below uses exactly this).
* **Result** (honest held-out numbers, `datasets/static_alphabet_eval.json`):

| Metric | Score |
|---|---|
| pooled samples (3 sources) / skipped (no hand) | 11,422 / 2,293 |
| held-out test samples | 2,282 |
| **top-1** | **93.73 %** |
| **top-3** | **98.90 %** |
| hardest letters (recall) | Z 83.0 %, Q 86.7 %, G 87.8 % |

**In the app:** while your hand is tracked, the letter you are forming shows
live next to the gesture readout (green = confident, amber `?` = below the
0.55 confidence threshold), throttled to one request per 700 ms. A confident
letter that stays stable for **0.7 s** is appended to the *Fingerspelled:*
row, so you can spell **any word** outside the 100-class vocabulary; lowering
your hand clears the word after a 1.5 s grace period (so a one-frame tracking
flicker never wipes it). The 26
letter reference photos (`frontend/img/reference/letters/`) merged into the
manifest so you can copy each fingerspelled pose.

**Honest caveats:** the Marxulia card lists **no license** — used here for
non-commercial educational evaluation only (see *License notes*); frames come
from videos, so near-duplicate frames may leak across the split and inflate
the number relative to a real webcam; expect somewhat lower accuracy on your
own camera (the ASLNow! source is real webcam footage and is the best
performer at 96.03 %, which is encouraging). The full-sign WLASL numbers
above remain the primary accuracy claim for sign→text.

---

## Datasets & sources

This project **measures** both directions against real, published datasets —
it does not claim accuracy it has not computed.

### Direction B — sign → text: **WLASL**

* **Dataset** — *WLASL (Word-Level American Sign Language)*, Zhao et al.,
  ACM MM 2020. A public benchmark of English glosses signed on video by many
  different signers with varied speeds, backgrounds and recording conditions.
  <https://github.com/dxli94/WLASL>
  We use the Hugging Face mirror **`Voxel51/WLASL`**
  (<https://huggingface.co/datasets/Voxel51/WLASL>): 11,980 real `.mp4` clips
  with a gloss label and a normalized signer bounding box, cached locally in
  `datasets/wlasl_samples.json` + `datasets/wlasl/`.
  Only the 100 glosses the loaded model claims to recognise are scored, which
  gives **1,013 usable videos (mean 10.1 per gloss)**.
* **Measurement** — `python -m tests.eval_sign_to_text --n 200` samples the
  clips **round-robin over the 100 labels** (seed 42) so no gloss is
  over-represented, decodes each video, and reports top-1 / top-5 against the
  model card's published numbers.
* **⚠ The mirror has no split field** — `Voxel51/WLASL` exposes only
  `_dataset_id, _id, _media_type, _rand, bounding_box, filepath, gloss,
  metadata, tags`: **no train/val/test**. A random sample therefore mixes the
  model's *own training clips* into the eval set and inflates the score, so
  those numbers are **not** comparable to the model card.
  `tools/build_official_split.py` fixes this by joining against the upstream
  release's real assignment (`start_kit/WLASL_v0.3.json`, train 14,289 /
  val 3,916 / test 2,878; the mirror's filename stem *is* the official
  `video_id`). For our 100 glosses that yields
  **train 744 / val 163 / test 100 clips** — the mirror is missing 1,025
  official instances and had 6 more files deleted upstream (the builder
  re-checks against the live HF file list so dead files are never scored).
  Score it with
  `python -m tests.eval_sign_to_text --official test`, which is directly
  comparable to the model card's 56.98 %.
* **Inference improvements measured on the same videos** — `--box` crops to the
  dataset's signer bounding box, `--crops N` averages the softmax over N
  deterministic temporal windows (test-time augmentation).
* **The webcam gap** — `python -m tests.eval_webcam_gap` quantifies the real
  problem: WLASL clips are *already* tightly framed on the signer, but a
  webcam hands the model a wide shot in which the signer is small. It
  reproduces that gap on held-out clips (tight vs. wide vs. crop-recovered) so
  the capture fix can be judged on measured numbers rather than intuition.

### Direction A — text → sign: **ASLG-PC12**

* **Dataset** — *English–ASL Gloss Parallel Corpus 2012*, Othman & Jemni,
  LREC 2012: **87,710 English/ASL-gloss sentence pairs**, cached as
  `datasets/aslg_pc12.parquet`
  (<https://huggingface.co/datasets/achrafothman/aslg_pc12>).
* **Split discipline (no leakage)** — **even rows** build `data/wordlist.txt`
  and `data/lexicon.json` (`tools/build_wordlist.py`,
  `tools/build_lexicon.py`); **odd rows** are the held-out evaluation set used
  only by `tests/eval_text_to_sign.py`. Nothing scored can be learned back.
* **Measurement** — `python -m tests.eval_text_to_sign --n 500` reports
  content-gloss F1 / exact-match (grammar-normalised) and raw gloss F1 /
  exact-match.
* **⚠ Dataset defect, documented not hidden** — the published gloss column has
  had the substring **`"the"` deleted from every token** (`these → SE`,
  `there → RE`, `therefore → REFORE`, `together → TOGER`, `another → ANOR`,
  `whether → WHER`, `strengthen → STRENGN`, …): **0 of 87,710 gloss tokens
  contain "THE"**, while the English column does. The eval therefore prints a
  **second, clearly labelled number** with the reference repaired
  (`repair_artifact()`, using the English sentence to undo the deletion); the
  as-published number stays primary. The lexicon builder additionally
  *rejects* such pairs (`is_the_artifact()`) so the corruption is never learned.

### Other sources

* **Pretrained checkpoints** – Hugging Face (linked in the table above).
  Weights are downloaded automatically; missing files / failed downloads produce
  a clear on-screen error and a *Reload model* button, never fake predictions.
* **Voice/Text → Sign vocabulary & animation library** – `data/asl_signs.json`:
  **285 sign definitions** (handshape, location, movement, palm orientation,
  duration, notes) + **26 fingerspelled letters**, grouped into 15 categories in
  `data/vocabulary.json` (generated from the library, so it can never list a
  sign that does not exist).
* **Sentence phrasebook** – `data/sentences.json`: 30 sentences with authentic
  ASL gloss structure and an explanation of the rules used.
* **Sign references** – ASL University / Lifeprint <https://www.lifeprint.com/asl101/>
  and Gallaudet University <https://www.gallaudet.edu/>.
* **Static alphabet training set (Phase 3, three pooled sources)** –
  all on Hugging Face, all auto-downloaded by
  `python -m tools.build_static_alphabet` (git-ignored):
  `Marxulia/asl_sign_languages_alphabets_v03` (A–Z, 10,873 images, 74 MB
  parquet, ungated — card lists no license → non-commercial educational use),
  `sid220/asl-now-fingerspelling` (**MIT** — real-webcam fingerspelling,
  2,122 JSON files of raw 21-landmark data) and `EitanG98/asl_letters`
  (**Unlicense** — Roboflow alphabet photos).
* **Speech input/output** – the browser's built-in Web Speech API (Chrome/Edge).

---

## Project structure

```
two_way_asl/
├── run.py                     # start everything (backend + UI)
├── requirements.txt
├── README.md
├── backend/
│   ├── config.py              # paths, model registry, published accuracies
│   ├── app.py                 # FastAPI app: REST API + static frontend
│   ├── model_manager.py       # automatic weight download / status / errors
│   ├── recognizer.py          # loads VideoMAE, runs real inference (+ TTA)
│   ├── static_sign.py         # Phase 3: landmark MLP (live letter readout)
│   └── text_to_sign.py        # English → ASL gloss (grammar rules)
├── data/
│   ├── asl_signs.json         # 285-sign animation library + alphabet
│   ├── sentences.json         # sentence phrasebook
│   ├── vocabulary.json        # generated category index of every sign
│   ├── wordlist.txt           # English word list   (even ASLG-PC12 rows)
│   └── lexicon.json           # corpus-trained word → gloss (even rows)
├── datasets/                  # downloaded evaluation data (git-ignored)
│   ├── aslg_pc12.parquet      # 87,710 English/ASL-gloss pairs  (direction A)
│   ├── wlasl_samples.json     # WLASL clip index                (direction B)
│   ├── WLASL_v0.3.json        # upstream release: real train/val/test split
│   ├── wlasl_official_split.json  # split x mirror join (built by tools/)
│   ├── wlasl/                 # cached .mp4 clips
│   ├── asl_alphabet/          # Marxulia A–Z images (letter model)
│   ├── asl_now_fingerspelling/ # ASLNow! real-webcam landmarks (MIT)
│   ├── asl_letters/           # Roboflow A–Z photos (Unlicense)
│   ├── static_cache/          # cached landmark .npz -> ~1 min retrains
│   └── static_alphabet_eval.json # letter-model metrics (top-1/top-3/per-source)
├── tools/
│   ├── build_wordlist.py      # even ASLG rows → data/wordlist.txt
│   ├── build_lexicon.py       # even ASLG rows → data/lexicon.json
│   ├── build_official_split.py # join upstream split with the HF mirror
│   ├── build_static_alphabet.py # Phase 3: train the A–Z landmark model
│   ├── make_reference_images.py # WLASL gloss reference photos for the UI
│   ├── make_colab_notebook.py # regenerates train/colab_train_wlasl.ipynb
│   └── check_notebook.py      # validates it: syntax, cell order, behaviour
├── train/
│   └── colab_train_wlasl.ipynb # GPU fine-tuning notebook for Google Colab
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   ├── js/app.js              # dashboard logic + capture crop + hand overlay
│   ├── js/voice.js            # speech-to-text + text-to-speech
│   ├── img/reference/         # 100 WLASL + 26 letter reference photos
│   ├── js/avatar.js           # legacy 3D avatar (removed from the UI, kept for history)
│   ├── js/signplayer.js       # legacy avatar timeline player (no longer loaded)
│   └── vendor/three.min.js    # legacy Three.js r128 (no longer loaded)
├── models/                    # downloaded weights land here (auto)
├── tests/
│   ├── smoke_test.py          # downloads weights + runs one real prediction
│   ├── api_test.py            # 29 checks against a running server
│   ├── bench.py               # CPU inference timing
│   ├── eval_text_to_sign.py   # ACCURACY direction A (ASLG-PC12 held-out)
│   ├── eval_sign_to_text.py   # ACCURACY direction B (real WLASL videos)
│   ├── eval_webcam_gap.py     # webcam domain gap: tight vs wide vs cropped
│   ├── _check_tta.py          # verifies temporal_crops on /api/recognize
│   └── _check_ids.py          # static DOM id check
```

---

## API reference

Base URL: `http://127.0.0.1:8000`

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/status` | – | model states, warm-up progress, published accuracies, library stats |
| POST | `/api/translate` | `{"text": "Hello, how are you?"}` | gloss, animation steps, applied rules, unsupported words, question type |
| POST | `/api/recognize` | `{"frames": ["data:image/jpeg;base64, …" ×16], "model": "wlasl100"}` | gloss, confidence, top-5, inference time, published accuracy |
| POST | `/api/model/load` | `{"key": "wlasl2000"}` | starts background download/load |
| GET | `/api/sentences` | – | the sentence phrasebook |
| GET | `/api/signs` | – | the full animation library |
| GET | `/api/vocabulary` | – | all signs grouped into categories |
| GET | `/api/update/status` | – | git commit/dirty, dataset presence, letter-model metrics, package health |
| GET | `/api/update/log` | – | live state, progress % and log lines of the running update job |
| POST | `/api/update/run` | `{"action": "pull"}` or `{"action": "retrain"}` | starts a background `git pull` or letter-model retrain (409 if one is already running) |

Error responses always carry a human-readable `detail` message
(e.g. *"No video frames were received from the browser."*).

---

## Tests

```bash
# 1) Downloads/loads the weights and runs one real forward pass
python -m tests.smoke_test

# 2) Full HTTP integration test - start `python run.py` in a second terminal first
python -m tests.api_test
#    (ASL_TEST_BASE=http://127.0.0.1:8010 to test a second instance)

# 3) CPU inference timing for different clip lengths
python tests/bench.py

# 4) ACCURACY, direction A (text -> sign) on held-out ASLG-PC12 rows
python -m tests.eval_text_to_sign --n 500

# 5) ACCURACY, direction B (sign -> text) on real WLASL videos
python -m tests.eval_sign_to_text --n 200                 # plain single pass
python -m tests.eval_sign_to_text --n 200 --box           # signer-bbox crop
python -m tests.eval_sign_to_text --n 200 --box --crops 3 # + temporal TTA

# 5b) the HONEST number: the official WLASL test split (comparable to the
#     model card's 56.98%). Needs the split index built once first.
python -m tools.build_official_split                      # writes the index
python -m tests.eval_sign_to_text --official test --box --crops 3

# 5c) the webcam domain gap: tight vs wide vs crop-recovered
python -m tests.eval_webcam_gap --n 60

# 6) static check: every DOM id used by app.js exists in index.html
python -m tests._check_ids

# 7) verify the temporal_crops plumbing on /api/recognize (server must run)
python -m tests._check_tta

# 8) regenerate + validate the Colab training notebook
python -m tools.make_colab_notebook
python -m tools.check_notebook
```

Current results on the development machine: smoke test ✅, **29/29 API checks
✅** (including a real prediction ≈12 s warm on CPU and a live letter
prediction from the 3-source model), and the UI verified in Chromium with
**zero console errors** (translation → sign-sequence rendering, camera
hand-tracking pipeline via injected landmarks, live letter readout,
fingerspelling assembly, prediction panel, history table, the Update Center's
status/pull/retrain flow end-to-end, and the black/frozen-camera rejection:
black feed → clear advice instead of a wrong word, frozen feed → clear
advice, moving feed → real prediction with "what the model saw"
thumbnails).

Every `/api/recognize` attempt (success **or** error) is also appended to
`logs/predictions.jsonl` (gitignored) with timestamp, gloss, confidence,
top-5 and inference time — so a live demo session can be reviewed after the
fact.

Measured accuracy is reported in [Pretrained model details (honest
numbers)](#pretrained-model-details-honest-numbers) and
[Datasets & sources](#datasets--sources).

---

## Limitations (please read)

* **The sign-sequence panel shows gloss order, not a performance.** Feature A
  lists the ASL gloss steps the translator produced (fingerspelling marked
  per letter); the reference photos in Feature B show what a sign looks like.
  Important signs should be checked with a fluent signer.
* **Recognition accuracy is what the published model achieves** (57 % top-1 /
  82 % top-5 for WLASL-100). It will make mistakes – that is the real number,
  and it is displayed in the UI.
* **Vocabulary is bounded by the datasets:** Feature B recognizes exactly the
  glosses of the selected WLASL checkpoint (100 or 2000); Feature A covers
  exactly the 285 library signs + 26 letters. Unsupported input is reported or
  fingerspelled – never faked.
* **CPU inference takes ~5–8 seconds** per clip (no GPU required). An NVIDIA
  GPU + `pip install torch` (CUDA build) makes it much faster.
* **Speech input/output needs Chrome or Edge** (Web Speech API). Typing and
  reading work in any browser.
* **WLASL weights are CC-BY-NC-4.0** – non-commercial use only.
* This is an **educational project**, not a medical/accessibility service.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` / Python too old | Install Python 3.10+ from <https://python.org> |
| `streamlit`/`uvicorn` not found after install | Use the virtual environment, or `python -m uvicorn backend.app:app` |
| `import torch` fails with `[WinError 126] … shm.dll` | Install **Microsoft Visual C++ Redistributable 2015–2022**, then retry (on some machines the file `vcruntime140_threads.dll` is only present after this install) |
| Every request returns 500 mentioning `get_logger()` | `pip install "opentelemetry-api>=1.44,<1.46"` (pinned in `requirements.txt`) |
| Model download fails | Check the internet connection, delete the folder `models/Shawon16__…` and restart – it re-downloads. The UI shows the exact error. |
| Microphone button says permission denied | Allow microphone access for `http://127.0.0.1:8000` in the browser's site settings |
| Camera button says permission denied | Allow camera access, and close other apps that may be using the webcam |
| Predictions look random on static images | The model expects a **video clip of a real sign**: hold ~1.5 s to arm, then **move during the 3.2 s “SIGN NOW” recording** — and only the 100 chip-listed words are in its vocabulary |
| Camera preview shows a **crossed-camera icon / black box** although the button says *Stop camera* | The browser opened the stream but the OS delivers **no pictures**. Close other apps using the camera (Zoom/Teams), check the privacy shutter or Fn camera key, allow the camera for this site (icon in the address bar), then press **Stop camera → Start camera**. The app now detects this itself and shows the same advice over the preview |
| Every sign predicts the **same word** (e.g. always `candy`) | The clip reaching the model is effectively *identical every time* — a frozen feed, a blank/covered camera, or no movement during the countdown (a featureless clip always lands on one attractor word). Look at the new **“What the model saw”** thumbnails under the result: if they are black, blank or never change, do the **Stop → Start camera** reset from the row above and perform the sign **during** the “SIGN NOW” countdown. The app now rejects black/frozen clips outright instead of returning a confident wrong word |

---

## License notes

* Project code: educational use.
* WLASL VideoMAE weights: **CC-BY-NC-4.0** (see each model card).
* Legacy vendored Three.js (no longer loaded): MIT. MediaPipe models (if used): Apache-2.0.
