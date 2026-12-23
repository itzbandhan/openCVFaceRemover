# Face quarantine

Finds photos and videos of one person using a few reference photos, and moves them to a quarantine folder you can undo. Everything runs locally. The only network use is a one-time model download (about 290 MB) from InsightFace's GitHub releases on first run.

## Quick start on Linux

For 64-bit Intel/AMD computers. Download [FaceQuarantine-linux.zip](https://github.com/itzbandhan/openCVFaceRemover/raw/main/FaceQuarantine-linux.zip), extract it, open a terminal in the extracted folder and run:

```bash
bash start.sh
```

The first run installs everything into a private folder (needs internet, about 2 GB, no administrator rights), then opens the app in your browser. Later runs open it straight away and work offline. More in [installer/README.txt](installer/README.txt).

Windows scripts are in [installer](installer) but have not been run on Windows yet; `python installer/build_zip.py <folder with uv wheels>` builds a zip with both, and its header says how to get the wheels.

### Photo Cleaner: automatic deletion on Linux

[PhotoCleaner-linux.zip](https://github.com/itzbandhan/openCVFaceRemover/raw/main/PhotoCleaner-linux.zip) searches the whole computer for one person and **permanently deletes** clear matches as it finds them. It asks once, at the start. Extract it and run:

```bash
bash run.sh
```

- **There is no undo.** Have a backup, and unplug it first, because every open drive is searched.
- Reference photos must show only that person. Doubtful matches (similarity 0.35-0.50) are moved to a `_set_aside` folder. These limits are starting points, not measured accuracy.
- Each deleted path is logged in `~/.local/share/face-quarantine/logs`.
- Drive discovery is tested with sample layouts, but searching a whole computer has not been run on a real Linux PC yet.
- Details and limits: [installer/README-cleaner.txt](installer/README-cleaner.txt).

To run the browser interface from this folder: `.venv/bin/python -m facequarantine.web`. The rest of this page covers the command line.

## Install

Needs Python 3.12 or newer (tested on 3.12, macOS Apple silicon).

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

Unpinned equivalent: `pip install insightface onnxruntime pillow pillow-heif tqdm numpy`

- **NVIDIA GPU:** run `pip uninstall onnxruntime`, then `pip install onnxruntime-gpu`. CUDA is detected automatically. This path has not been tested.
- **Apple silicon:** CoreML is used automatically.
- **No GPU:** it falls back to CPU. Force a choice with `--device`.
- **Do not install `opencv-python-headless`.** InsightFace installs `opencv-python`, and the two overwrite each other.

## Use

**1. Dry run.** Scans, writes a report, moves nothing.

```bash
.venv/bin/python face_quarantine.py --refs ./refs --input /Volumes/Media --dry-run
```

Open the CSV in `reports/`. Matches come first, sorted by score, then near-misses (`maybe`), then errors.

**2. Try another threshold from the cache.** No library file is decoded.

```bash
.venv/bin/python face_quarantine.py --refs ./refs --input /Volumes/Media --dry-run --from-cache --threshold 0.5 --maybe-threshold 0.38
```

**3. Quarantine.** Use the threshold you settled on.

```bash
.venv/bin/python face_quarantine.py --refs ./refs --input /Volumes/Media --quarantine /Volumes/Media/_quarantine --threshold 0.5
```

**4. Roll back**, either everything or only the false matches.

```bash
.venv/bin/python face_quarantine.py --rollback /Volumes/Media/_quarantine
```

```bash
.venv/bin/python face_quarantine.py --rollback /Volumes/Media/_quarantine --only '*/2019/beach/*'
```

**5. Delete permanently**, once you have reviewed the folder. Asks you to type `DELETE`.

```bash
.venv/bin/python face_quarantine.py --delete-quarantine /Volumes/Media/_quarantine
```

Ctrl-C is safe at any time. Run the same command again to resume. Steps 4 and 5 accept `--dry-run`, and either the quarantine folder or a single manifest file.

## Choosing references and thresholds

Use 5-15 photos with one clear face each, varied in angle, lighting and age. A group photo is used only if one face clearly matches your single-person photos, and photos that don't look like the rest are excluded. Read the reference list printed at the start of each run.

Scores are cosine similarity. The defaults (`--threshold 0.45`, `--maybe-threshold 0.35`) are starting points, **not measured accuracy on your library**. Do the dry run and look at the matches nearest the threshold. Close relatives, children, and photos taken many years apart are the usual problem cases.

Some photos will be missed: faces turned away, covered, blurred or very small, and people seen in a video only between sampled frames. Don't treat an empty result as proof.

| To find more | Flag | Cost |
|---|---|---|
| Small faces in group shots | `--det-size 1280 --max-side 2560` | about 3-4x slower detection, full re-scan |
| Brief appearances in video | `--frame-interval 1 --max-frames 600` | re-scans videos |
| Weak or tiny detections | `--min-det-score 0.5 --min-face-size 20` | none, works with `--from-cache` |

By default a video is sampled every 2 s, up to 120 frames. Longer videos get 120 frames spread over their whole length, and the summary says how many were affected.

## Report columns

`path`, `media_type`, `best_score`, `matched_timestamp_sec` (best frame), `status`, `error`, then `all_matched_timestamps_sec`, `faces`, `det_score`, `best_reference`, `quarantine_path`, `size_bytes`, `face_box`. Use `--report out.jsonl` for JSONL.

| Status | Meaning |
|---|---|
| `quarantined` / `would_quarantine` | Match, moved / dry run |
| `match_not_moved`, `move_failed` | Match still in place: run interrupted, or see `error` |
| `maybe` | Near-miss. `--copy-maybe DIR` also copies these for review (not in a dry run) |
| `no_match`, `no_face` | Someone else / no usable face |
| `error` | Unreadable. Cached if the file is corrupt; use `--retry-errors` to try again |
| `skipped` | RAW, other formats, symlinks, iCloud placeholders, Photos libraries |
| `not_cached` | `--from-cache` only: not scanned with these settings yet |

## Safety

- Each move is written to a manifest in `<quarantine>/_manifests/` before and after it happens, so a crash can be rolled back.
- Nothing is overwritten. Name clashes get `__1`; a rollback onto an occupied path is refused and reported.
- Moves between drives are copied, checked by SHA-256, and only then removed from the source.
- Deletion only touches files listed in a manifest, inside that quarantine, with the size and modified time they had when moved.
- Quarantine folders and the reference folder are never scanned.
- **Apple Photos libraries are never entered**, because moving files out would corrupt them. Export the originals first.
- Sidecar files (`.xmp`, `.aae`) stay where they are. The two halves of a Live Photo are judged separately.
- `face_cache.sqlite` holds face embeddings of everyone in your library. It is readable only by you; delete it when finished.

## Why InsightFace, not DeepFace

| | InsightFace + ONNX Runtime (used) | DeepFace |
|---|---|---|
| Setup | One runtime, one model pack | Many interchangeable models; some need TensorFlow or PyTorch |
| Speed | Direct access to detector and embedder; CUDA and CoreML | Convenience API adds overhead per image |
| No face found | Returns nothing | Can fall back to embedding the whole image (`enforce_detection=False`), which creates false matches |
| Licence | Code is MIT; **pretrained models are non-commercial only** by default | MIT wrapper; each model has its own licence |

DeepFace is simpler for comparing two photos. For a large library, speed and strict detection matter more.

## Speed

Measured on this 10-core Apple silicon Mac with CoreML and an internal SSD: about 23 photos/s (12 MP JPEG, 6 faces each), 2.6 s for a one-minute 4K HEVC clip, about 1.8 GB RAM. A slow external drive will be the limit instead. The cache takes roughly 1.4 KB per face.

## Tests

```bash
.venv/bin/python -m unittest discover -t . tests
```

These use a fake model, so they need no download and take about a second.
