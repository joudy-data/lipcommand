# LipCommand: silent commands from lip movement

> AI Engineering Bootcamp (Tuwaiq Academy), live-coding project 05.
> A small service that learns a few words from the way **one person's lips move** on a webcam,
> and recognises them **with no sound**. CPU only, no GPU, nothing leaves the laptop.

---

## Why this exists

A factory floor is too loud for voice commands, a library is too quiet for them, and a worker in
gloves cannot tap a screen. LipCommand lets someone say a short command silently in front of a
camera and have the computer recognise it.

Three principles guide the project:

| Principle | What it means here |
|---|---|
| **This is not lip reading** | Reading any sentence from lips is a research problem. Telling apart six words that you chose and recorded yourself is an engineering problem you can solve on a laptop. |
| **Your face is personal data** | The service keeps only **40 lip points per frame** and **deletes every video** the moment it has been read. The points stay, the video goes. |
| **Be honest about the result** | Accuracy is measured on *later* takes, the way the service is really used. The course's reference run recognised about two thirds of later takes with six Arabic words (chance is one in six). |

---

## How one clip travels through the system

```
Webcam (record.py or the browser page)
   │   a 1.6 s clip, about 48 frames
   ▼
video.py         read every frame, then DELETE the file (privacy)
   ▼
landmarks.py     MediaPipe Face Landmarker: 478 face points per frame
                 → keep 40 lip points, centred, levelled, scaled by eye distance
   ▼
features.py      any number of frames → exactly 16 frames (linear interpolation)
                 → one vector of 16 × 40 × 2 = 1,280 numbers
   ▼
classifier.py    scikit-learn trains a scaler + logistic regression
                 NumPy alone predicts: probabilities per command, "unknown" below 0.6
   ▼
FastAPI          JSON answer + one log line (command, confidence, ms; never points or video)
```

```
          ┌──────────────┐      ┌──────────────────────────────────────────┐
Browser ─►│  FastAPI app │─────►│ service.py                               │
record.py►│  routers:    │      │  video.py → landmarks.py → features.py   │
          │  commands    │      │            → classifier.py               │
          │  samples     │      └──────────────────────────────────────────┘
          │  model       │                         │
          │  recognize   │      ┌──────────────────▼───────────────────────┐
          └──────┬───────┘      │ SQLite: commands, samples (points only), │
                 │ get_db       │ model versions  +  data/models/model_vN.npz│
                 └─────────────►└──────────────────────────────────────────┘
```

- **Two ways in, one service.** `record.py` (terminal + OpenCV) and the browser page both end in `service.py`.
- **The tracker is an interface.** The real one runs MediaPipe; a fake one used by the tests turns the brightness of a tiny test video into "how open the mouth is".
- **The database holds points, not pictures.** A sample is a NumPy array of shape `(frames, 40, 2)` stored as bytes. A model is a version row plus an `.npz` file of numbers.
- **One request, one transaction.** A dependency opens a connection, the route uses it, and the code after `yield` commits or rolls back **before** the client sees the answer.

---

## What I built, step by step

The starter code came with 14 functions marked `TODO`. Each step has its own test file; a step is
done when its tests pass.

### Step 1: from frames to lip points (`landmarks.py`, `features.py`)

| Function | What it does | Why |
|---|---|---|
| `normalize` | 478 face points → 40 lip points: subtract their mean (mouth centre at 0, 0), rotate so the eye line is horizontal, divide by the eye distance | The same mouth movement gives the same numbers near or far from the camera, head straight or tilted |
| `MediaPipeLipTracker.track` | Runs MediaPipe in VIDEO mode on every frame, under a lock, with an ever-increasing clock; converts BGR → RGB and fractions → pixels | One model serves many requests; VIDEO mode refuses time stamps that do not go up |
| `resample` | Any number of frames → exactly 16, blending the frame below and above each position | Takes are 20–50 frames long; the classifier needs a fixed size |

### Step 2: train and predict (`classifier.py`)

| Function | What it does |
|---|---|
| `train_model` | `StandardScaler` + `LogisticRegression`; **cross-validated** accuracy and confusion matrix with `StratifiedKFold` (each sample judged by a model that never saw it); then fits on all samples and copies out the plain numbers |
| `CommandModel.predict` | Scale, `logits = coef @ z + intercept`, numerically stable softmax; the answer is `None` ("unknown") below the confidence threshold |

The model file holds **only numbers** (`np.savez`, loaded with `allow_pickle=False`), so loading a
model can never run code. With two commands scikit-learn stores a single row of weights; the model
stores `-w/2` and `+w/2` so the same softmax gives exactly scikit-learn's probabilities.

### Step 3: database and API, one request = one transaction (`db.py`, `api/deps.py`, `routers/commands.py`)

- `create_command` / `update_command`: parameterised SQL only (never SQL built from user text); a duplicate name becomes `DuplicateName`; column names come from an allow-list.
- `get_db`: one connection per request; **commit** after the route succeeds, **roll back** on any exception, always close. Used with `Depends(get_db, scope="function")` so the commit happens before the response is sent.
- `POST /commands` → `201 Created` with a `Location` header; duplicate → `409`.
- `PATCH /commands/{id}` → changes **only the fields sent** (`model_dump(exclude_unset=True)`); `"name": null` → `422`.
- `PRAGMA foreign_keys = ON` on every connection, so deleting a command also deletes its samples.

### Step 4: samples, training and recognition as an API (`routers/samples.py`, `service.py`, `routers/model.py`, `routers/recognize.py`)

- `POST /commands/{id}/samples`: the clip becomes lip points; the video is deleted; only the points are stored.
- `train_and_save`: every **enabled** command must have enough samples (a new empty command blocks training until it is recorded or disabled); trains a new version, saves `model_vN.npz`, records it.
- `POST /model/train`: swaps the new model in live; new requests use it.
- `POST /recognize`: answers which command the lips said, times it, writes one JSONL log line with no points and no video.

### Step 5: my own commands, measured honestly

`record.py` records takes from the webcam; `evaluate.py` trains on **earlier** takes and tests on
**later** ones (train today, speak tomorrow).

**My result:** _[paste the key lines of `uv run python evaluate.py` here]_

### Step 6: break it on purpose

| Change | Tests that failed |
|---|---|
| Delete `PRAGMA foreign_keys = ON` | 2: `test_database_cascade_and_unique_name`, `test_deleting_a_command_deletes_its_samples` |
| Remove `exclude_unset=True` | 3: `test_patch_changes_only_the_fields_sent`, `test_a_new_empty_command_blocks_training_until_disabled`, `test_a_disabled_command_is_left_out_of_training` |
| Remove `scope="function"` | 1: `test_the_commit_happens_before_the_response_is_sent` |

---

## API

| Method | Path | Answer |
|---|---|---|
| GET | `/health/ready` | tracker, database and model status |
| GET / POST | `/commands` | list / create (`201`, `409` duplicate) |
| GET / PATCH / DELETE | `/commands/{id}` | read / change only the fields sent / delete with its samples (`204`) |
| POST | `/commands/{id}/samples` | upload a clip (`201`; `413` too big, `415` not a video, `422` too long or no face) |
| GET / DELETE | `/samples/{id}` | read / delete a sample |
| POST | `/model/train` | train a new version (`201`; `409` not enough samples) |
| GET | `/model` | the current model (`409` none yet) |
| POST | `/recognize` | which command the lips said (`409` no model yet) |
| GET | `/` | the camera page |

Interactive docs: `http://127.0.0.1:8000/docs`.

---

## Run it

Requirements: a laptop with a webcam; Apple Silicon Mac, Windows (x64/ARM) or Linux; [uv](https://docs.astral.sh/uv/).

```bash
# one-time setup: Python 3.12, pinned packages, the 3.8 MB face model (checksum verified)
./setup_env.sh                                            # macOS / Linux
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1  # Windows

cd starter
uv run python -m pytest tests                             # all tests
uv run python record.py open close next back yes no --takes 10
uv run python evaluate.py                                 # honest accuracy on later takes
uv run python -m uvicorn lipcmd.api:create_app --factory  # then open http://127.0.0.1:8000/
```

On Windows, if the project sits in a OneDrive-synced folder, set `UV_LINK_MODE=copy` before the setup.

---

## Project layout

```
project_05_lip_commands/
├── config.toml           settings: paths, limits, model checksum, 16 frames, 0.6 confidence
├── pyproject.toml, uv.lock
├── setup_env.sh / .ps1   one-time setup
├── prefetch.py           downloads and verifies the face model
├── samples/              two bad inputs for tests (a text file, a grey video)
└── starter/
    ├── lipcmd/           the service
    │   ├── landmarks.py  face points → lip points
    │   ├── features.py   lip track → fixed-length vector
    │   ├── classifier.py train with scikit-learn, predict with NumPy
    │   ├── db.py         SQLite storage
    │   ├── video.py      read a clip, delete the file
    │   ├── service.py    shared steps (no HTTP)
    │   ├── api/          app, dependencies, routers
    │   └── static/       the camera page
    ├── record.py         record your commands from the webcam
    ├── evaluate.py       honest measurement on your recordings
    └── tests/            one test file per step
```

## Privacy

Never committed: `data/` (your lip points and models), `logs/`, `.cache/` (the face model) and
`.venv/`. Videos are never stored at all.

## Licences

MediaPipe and the Face Landmarker model: Apache-2.0. OpenCV: Apache-2.0. scikit-learn, NumPy:
BSD-3-Clause. FastAPI, Pydantic: MIT. Uvicorn: BSD-3-Clause. Starter code and tests: Tuwaiq Academy
AI Engineering Bootcamp.
