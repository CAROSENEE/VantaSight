# VantaSight

### Visual analytics for recorded FPS footage

VantaSight is a computer-vision research project. The first target is Valorant footage; the input and analytics pipeline should remain reusable for other FPS or online games later. It aims to measure candidate detections, visible body-region estimates, tracking quality, and crosshair alignment. It does not control a game or automate player input.

VantaSight analyzes recorded screenshots and video offline. The current prototype includes a COCO person-candidate detector, experimental body-region estimates, temporary box tracking, crosshair-distance measurements, CSV/JSON export, a separate report dashboard, and manual-label evaluation tools. It does not determine enemy/team identity reliably; model accuracy on the supplied footage still requires manual annotations and evaluation.

## Example offline previews

These previews come from the local `ss-1`, `ss-2`, and `vd-1` samples. Green boxes are generic COCO person candidates, not verified enemy detections or accuracy results. The video preview's webcam inset was covered after inference for sharing; the detector boxes were produced before that cover was added.

The two source screenshots and their user-provided presence labels are included as a small reproducible pilot dataset, along with the HUD exclusion-region configuration. Each screenshot label is tied to the exact image bytes with a SHA-256 fingerprint; the evaluator refuses to run if an image has changed since it was labeled or if the same image bytes appear under multiple IDs. Numbered source files (`ss-N` images and `vd-N.mp4` videos) are eligible to be added to Git; MP4 videos use Git LFS. The video annotation file remains local and is not included.

| `ss-1`: a candidate overlaps the in-world character | `ss-2`: the candidate is a first-person arm/weapon false positive |
|---|---|
| <img src="docs/assets/ss-1_candidate_preview.jpg" alt="VantaSight person candidate on the in-world character in ss-1" width="480"> | <img src="docs/assets/ss-2_candidate_preview.jpg" alt="VantaSight person candidate incorrectly covers a first-person arm and weapon in ss-2" width="480"> |

`vd-1`, source frame 3000 (25 seconds): the in-world character receives a candidate, while large candidates also overlap foreground/stream content. The webcam inset is hidden in this shared copy.

<img src="docs/assets/vd-1_frame_003000_candidate_preview.jpg" alt="VantaSight person candidates on a Valorant frame, with the webcam inset hidden" width="720">

## First screenshot pilot: useful detection, clear failure

The two manually labeled Valorant screenshots are an initial presence-only pilot. At confidence threshold `0.25`, the default-resize run found a person candidate in `ss-1`, where an in-world enemy is visible, but also returned a candidate in `ss-2`, where the in-world enemy is absent and the candidate overlaps the first-person arm/weapon. Preserving the original input resolution changed the outcome: `ss-1` was missed at this threshold, while the `ss-2` false positive remained.

| Inference mode at threshold 0.25 | `ss-1` (enemy visible) | `ss-2` (enemy absent) | TP / FP / TN / FN |
|---|---|---|---|
| Default resize | Candidate | False positive | 1 / 1 / 0 / 0 |
| Preserve source resolution | Miss | False positive | 0 / 1 / 0 / 1 |

The threshold sweep adds a caution: in default-resize mode, `ss-1` scored `0.2863` and the `ss-2` false positive scored `0.2559`, so cutoffs `0.26` and `0.28` separate these two examples; at `0.30`, the visible target is missed. This is a same-sample observation, not a recommended threshold. In source-resolution mode, the positive scored `0.1934` and the false positive `0.3650`; no single confidence cutoff can classify both screenshots correctly in this pair.

This is only two images: it does not establish general detector accuracy, identify teams, or measure bounding-box localization. The results show why model candidates need human-reviewed labels and why changing inference resolution is not guaranteed to help. Video accuracy remains unmeasured because verified video annotations are not available.

## Requirements

- Python 3.11 or newer (the current development environment uses Python 3.13)
- The dependencies in `requirements.txt`

## Setup on Windows (PowerShell)

Install Git LFS before cloning to fetch the `vd-1.mp4` sample. If this repository is already cloned, run `git lfs install` and then `git lfs pull` from the repository directory. Screenshot-only analysis does not need the video file.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

If Python 3.13 is unavailable, create the environment with another supported Python version, for example `py -3.11 -m venv .venv`.

For person-candidate detection, install the matching PyTorch and TorchVision versions. The current RTX 3050 setup uses CUDA 12.8:

```powershell
python -m pip install -r requirements-vision.txt --index-url https://download.pytorch.org/whl/cu128
```

For a CPU-only environment, use PyTorch's CPU wheel index instead:

```powershell
python -m pip install -r requirements-vision.txt --index-url https://download.pytorch.org/whl/cpu
```

## Inspect an input file

```powershell
python -m vantasight "C:\path\to\screenshot.png"
python -m vantasight "C:\path\to\recording.mp4"
```

The command reports image dimensions or video dimensions, FPS, duration, and frame count. The reusable input API is under `src/vantasight/input/`.

## Local footage folders

- Put screenshots in `data/input/screenshots/`.
- Put recorded videos in `data/input/videos/`.
- Keep the IDs you assign in the filenames: `vd-1.mp4`, `vd-2.mp4`, `ss-1.png`, `ss-2.jpg`, and so on. Video IDs (`vd-N`) and screenshot IDs (`ss-N`) each have their own sequence. Preview filenames retain the video ID, for example `vd-1_frame_000120.png`.
- Other files in these input folders are ignored by Git. Numbered source screenshots (`ss-N.png`, `.jpg`, `.jpeg`, `.bmp`, or `.webp`) and videos (`vd-N.mp4`) are eligible for normal Git commits; MP4 files use Git LFS. Check `git status --short` and stage only media you intend to publish. Generated previews remain ignored by default.
- Register each video in `data/annotations/video_metadata.csv` with its exact filename, game name, source SHA-256, and a short note. Keep the ID sequence global across games (for example, `vd-1.mp4` then `vd-2.mp4`) so a future FPS sample can be traced without reusing an existing ID. `tools/audit_dataset.py` checks each metadata row against the source file hash.

## Audit the local dataset

Before labeling or evaluating, summarize numbered inputs, source fingerprints, screenshot-presence labels, review-gallery freshness, and canonical video-annotation readiness:

```powershell
python tools/audit_dataset.py
python tools/audit_dataset.py --json
```

The audit reads local files and prints a report; it does not create labels or modify media. Screenshot labels are checked against their image SHA-256. A video annotation file shown as present still needs the importer/evaluator's full frame-fingerprint and shortlist validation before use.

## Save a frame preview

Extract a zero-based frame index from a video. By default, the preview is saved under `data/previews/`:

```powershell
python -m vantasight "data/input/videos/vd-1.mp4" --frame-index 120
```

Choose a custom output path if needed:

```powershell
python -m vantasight "data/input/videos/vd-1.mp4" --frame-index 120 --output "data/previews/vd-1_frame_000120.png"
```

## Run the baseline person detector

The optional detector reports COCO `person` candidates. It does not identify enemies or teams. The first detection run downloads the documented TorchVision COCO_V1 checkpoint; see [the model card](docs/MODEL_CARDS.md).

```powershell
python -m vantasight "data/input/screenshots/ss-1.png" --detect-persons
python -m vantasight "data/input/screenshots/ss-2.png" --detect-persons
python -m vantasight "data/input/videos/vd-1.mp4" --frame-index 3000 --detect-persons --max-side 2560
```

Annotated previews go to `data/previews/` by default. Detector previews show configured exclusion rectangles in red and remaining person candidates in green. `--max-side` controls internal detector resizing; reported bounding boxes map back to the original input resolution. Add `--preserve-source-resolution` to run detector inference at the input's original pixel dimensions instead of TorchVision's normal resize; this overrides the configured `--max-side` for that input. This can help retain detail around small, distant candidates, but uses more GPU memory, runs more slowly, and can exhaust memory. It does not guarantee better detection; compare only runs with the same resize mode and verify them against manually reviewed labels. The flag is available on the CLI, image/video analysis, tracking, and evaluation commands; AP and threshold-sweep reports record the selected mode. Per-file exclusion rectangles are stored in `data/annotations/source_regions.json`; the sample config is tracked and loaded by source filename. For `vd-1`, the configured regions include the webcam and lower-left broadcast inset. For one-off adjustments, repeat `--exclude-region x1,y1,x2,y2`. Region coordinates use source pixels, so each video or screenshot needs its own coordinates. These masks skip candidate boxes whose centers fall inside the marked areas; they do not crop or resize the source file. Evaluation, threshold-sweep, IoU/AP, pose, screenshot-presence, image-analysis, and tracking reports record the region-config filename, SHA-256, and effective source-pixel boxes so results can be traced to their mask settings. In one exploratory `vd-1` frame, raising confidence from `0.25` to `0.30` removed a small in-world character candidate that scored `0.262` at `0.25`, while a first-person arm/weapon candidate at `0.946` remained. This single frame is not a threshold recommendation, but it shows that a higher cutoff alone can keep this false candidate while losing the smaller character.

See [docs/WORKFLOW.md](docs/WORKFLOW.md) for the step-by-step roadmap, current progress, and plain-language notes about each component.

## Manually label opponent boxes

Use the local annotation tool to create review labels for selected recorded-video frames. Create a time-spread shortlist from the tracking report, or directly from the video if no report exists, then review its frames. The annotation tool verifies that the shortlist fingerprint belongs to the exact video before opening any frame:

```powershell
python tools/create_review_shortlist.py reports/vd-1_dashboard_tracks_dense.json --output reports/vd-1_manual_review_shortlist.csv
python tools/annotate_video_frames.py "data/input/videos/vd-1.mp4" --shortlist-csv reports/vd-1_manual_review_shortlist.csv --dry-run
python tools/annotate_video_frames.py "data/input/videos/vd-1.mp4" --shortlist-csv reports/vd-1_manual_review_shortlist.csv
```

The vd-1 shortlist samples model-candidate and zero-candidate frames across six time bins. A frame with zero model candidates is not a negative enemy label; review the actual recorded scene and mark `Y`, `N`, or `U` based on what is visible. This includes missed detections for evaluation.

No `vd-1` video annotations have been verified. For an unbiased manual review, double-click `tools/start_vd1_annotation.bat`; it opens a blank gallery with no assistant suggestions. Inspect each source frame, choose `Y` (active opponent visible), `N` (none visible), or `U` (uncertain), draw a box around every visible active opponent, then save the frame. The launcher opens a separate browser window and a **VantaSight Review Gallery** handoff window with **Open gallery** and **Copy local path** controls. If you want to inspect the local assistant draft instead, use `tools/start_vd1_annotation_with_draft.bat`; its orange suggestions are unverified, and any row that uses them is not accepted as ground truth by the importer. Suggestions are never saved automatically. The `--dry-run` option checks the shortlist fingerprint and decodes every selected frame without opening a window or writing labels. If a shortlist and tracking report are both missing, the launcher creates 12 evenly spaced review frames directly from the video without detector inference. If a report exists, it selects small-candidate and zero-candidate samples from that report. Download the reviewed JSONL from the page, then use the importer below. To choose another numbered video, use `tools/open_review_gallery.bat`. The OpenCV annotation UI remains available through the direct command below if you prefer it.

```powershell
python tools/annotate_video_frames.py "data/input/videos/vd-1.mp4" --shortlist-csv reports/vd-1_manual_review_shortlist.csv --dry-run
python tools/annotate_video_frames.py "data/input/videos/vd-1.mp4" --shortlist-csv reports/vd-1_manual_review_shortlist.csv --output data/annotations/vd-1_user_verified.jsonl
```

Inspect every frame, press `y`, `n`, or `u` yourself, draw boxes when a living, active opponent is visibly present, then press `Enter` to save. Do not label eliminated/dead bodies; use `u` if it is unclear whether a character is an active opponent. Press `c` to clear boxes if needed. Saved records include `reviewed_manually: true` and a SHA-256 fingerprint of the decoded source frame. Evaluators reject annotations whose frame fingerprint no longer matches; older annotations without a fingerprint remain supported.

The preview initially fits the frame in the window; saved coordinates always use the original video pixels. Use `+`/`-` to zoom around the current view, `0` to reset to the whole frame, and right-drag to pan. On Windows, the mouse wheel also zooms at the cursor. In box mode (`r`), draw tight boxes around living, active opponents only. Do not label eliminated/dead bodies, the streamer inset, teammates, first-person hands/weapons, HUD, or replay silhouettes. Use `u` if active status or team is ambiguous. Press `y` to mark an active opponent visible, `n` for none visible, and `Enter` to save and continue. Use `z` to undo the latest box, `c` to clear, and `q` to stop; saved rows remain. Optional body-region points can be added inside the selected opponent box: press `1` for head, `2` for chest, `3` for lower torso, or `4` for legs, then click the region center. Use `[` and `]` to select a different opponent box. Labels append to the local, Git-ignored `data/annotations/manual_enemy_boxes.jsonl` file.

If the OpenCV annotation window is difficult to find, export a standalone browser-based review page. It uses the same fingerprint-checked shortlist, shows original-resolution frames without detector proposals, and lets you draw boxes and mark `y`/`n`/`u` labels offline:

```powershell
python tools/export_review_gallery.py "data/input/videos/vd-1.mp4" --shortlist-csv reports/vd-1_manual_review_shortlist.csv --output-dir data/previews/vd-1_review_gallery
```

On Windows, double-click `tools/open_review_gallery.bat` and choose a numbered video. The legacy `tools/start_vd1_review_gallery.bat` launcher now opens the same video picker. The launcher matches the video to its shortlist, refreshes the gallery from the current template, and opens the local HTML page. It uses the dense report when available; if both report and shortlist are missing, it creates a 12-frame uniform time shortlist directly from the video without running a detector. Review each frame and save it yourself, then choose **Download reviewed JSONL**. The zoom slider enlarges small targets for marking while stored box/point coordinates remain in source pixels. Optionally, select an opponent box and mark approximate head, chest, lower-torso, or legs centers for the body-region experiment. To validate the downloaded labels and copy them to the canonical annotation path, run:

```powershell
python tools/import_review_annotations.py "data/input/videos/vd-1.mp4" "<download-folder>/vd-1_user_verified.jsonl" --shortlist-csv reports/vd-1_manual_review_shortlist.csv
```

On Windows, you can double-click `tools/import_review_labels.bat` instead. Select the downloaded `.jsonl` file in the dialog; the helper reads its numbered video ID, then validates against that local video and its matching shortlist before copying labels to `data/annotations/<video>_user_verified.jsonl`. The helper does not create labels and reports an error rather than overwrite an existing output. The old `tools/import_vd1_review_labels.bat` name remains as a compatibility launcher.

The importer checks manual-review provenance, exact shortlist coverage, video/frame fingerprints, decoded timestamps, dimensions, box bounds, and optional body points. It refuses to overwrite an existing output unless `--replace` is explicitly passed. The page stores saved rows in browser local storage when available; export before closing if the page reports that browser storage is unavailable. It does not access a live display, send game inputs, or use the network.

After labeling, calculate offline detection metrics with:

```powershell
python tools/evaluate_detector.py "data/input/videos/vd-1.mp4" data/annotations/vd-1_user_verified.jsonl --confidence-threshold 0.25 --iou-threshold 0.50
```

For a planned frame sample, optionally require exact annotation coverage with `--expected-frames 540,1080,1650,1800,3030,3210,3840,4650,4890,4980,6090,6480`; the evaluator reports missing or extra indexes before inference.

Compare multiple cutoffs from one detector pass with:

```powershell
python tools/evaluate_threshold_sweep.py "data/input/videos/vd-1.mp4" data/annotations/vd-1_user_verified.jsonl --expected-frames 540,1080,1650,1800,3030,3210,3840,4650,4890,4980,6090,6480 --output reports/vd-1_threshold_sweep.csv
```

The default sweep covers confidence `0.25` through `0.95` in `0.05` increments. The CSV includes positive/negative scored-frame counts, ground-truth box count, and annotation provenance. It also reports recall at each threshold for ground-truth boxes grouped by their height as a fraction of the source frame: tiny `<2%`, small `2–6%`, medium `6–16%`, and large `>=16%`. Empty groups have blank recall; false positives remain in the overall metrics because they have no ground-truth target size. The dashboard summarizes these size recalls at the lowest reported confidence threshold. The evaluator requires manually reviewed annotations unless `--allow-unreviewed-labels` is explicitly passed for exploratory analysis. It reuses detections across cutoffs, so each labeled frame runs through the model once.

To evaluate confidence-ranked box localization over IoU thresholds `0.50` through `0.95` in `0.05` increments, use:

```powershell
python tools/evaluate_iou_ap.py "data/input/videos/vd-1.mp4" data/annotations/vd-1_user_verified.jsonl --expected-frames 540,1080,1650,1800,3030,3210,3840,4650,4890,4980,6090,6480 --output reports/vd-1_iou_ap.csv
```

The report uses 101-point interpolated AP, matching each prediction to at most one ground-truth box in its own frame. It records model/weights, confidence floor, resize limit, device, exclusion-region count, and AP method. It is a small-sample research metric, not the full COCO evaluation protocol (which also defines max-detection and area rules). Unreviewed annotations require `--allow-unreviewed-labels` and remain marked exploratory.

Load the confidence sweep and IoU AP report beside the matching video report in the offline dashboard; the AP curve is graphed by IoU threshold:

```powershell
python tools/open_dashboard.py reports/tracks.json --threshold-sweep reports/vd-1_threshold_sweep.csv --iou-ap reports/vd-1_iou_ap.csv
```

The evaluator reports per-frame true positives, false positives, false negatives, precision, and recall. Uncertain frames are skipped. It requires manual annotations and writes its CSV under the Git-ignored `reports/` folder.

By default, detector and pose evaluators require records saved from the interactive annotation tool, which marks each manually reviewed row. For an explicitly exploratory run on provisional or legacy rows, pass `--allow-unreviewed-labels`; the output labels that provenance and warns that the metrics are not a reviewed ground-truth benchmark. Detector-evaluation CSVs record the exclusion-config filename and SHA-256 plus the exact effective source-pixel boxes, so region-mask changes can be distinguished across runs.

Evaluate screenshot-level candidate presence against the manually labeled screenshots:

```powershell
python tools/evaluate_screenshot_presence.py --confidence-threshold 0.25 --device cuda:0 --output reports/screenshot_presence_eval_default.csv
python tools/evaluate_screenshot_presence.py --confidence-threshold 0.25 --device cuda:0 --preserve-source-resolution --output reports/screenshot_presence_eval_source_resolution.csv
$sweepThresholds = "0.15,0.19,0.20,0.22,0.24,0.26,0.28,0.30,0.32,0.34,0.36,0.38,0.40"
python tools/evaluate_screenshot_presence.py --thresholds $sweepThresholds --device cuda:0 --output reports/screenshot_presence_threshold_sweep_default.csv
python tools/evaluate_screenshot_presence.py --thresholds $sweepThresholds --device cuda:0 --preserve-source-resolution --output reports/screenshot_presence_threshold_sweep_source_resolution.csv
```

To show this labeled screenshot pilot beside a screenshot analysis report, pass its CSV explicitly. The dashboard checks that the selected report screenshot is included by exact file fingerprint; the displayed counts and metrics summarize the full labeled screenshot pilot at each confidence threshold:

```powershell
python tools/open_dashboard.py reports/ss-1.json --screenshot-evaluation reports/screenshot_presence_eval_default.csv
```

This small pilot measures person-candidate presence only. It does not establish enemy identity or gameplay accuracy.

These commands reproduce the two inference modes and threshold sweeps summarized above and write local CSV reports; `reports/` is Git-ignored. This compares whether any person candidate was returned with the user-labeled enemy-visible yes/no value; it does not evaluate box overlap, enemy identity, tracking, or aim accuracy. `--thresholds` evaluates several cutoffs from one inference pass and writes one row per screenshot and threshold, including the source image SHA-256. The current two-screenshot result is only an exploratory pilot and must not be generalized to gameplay footage.

To extend the screenshot pilot, assign the next `ss-N` filename and add its row to `data/annotations/screenshot_presence.csv` only after a person has reviewed the actual gameplay scene. Set `visible_in_game_enemy` to `true` only when an in-world opponent is visible; HUD/replay silhouettes, teammates, the webcam inset, and first-person hands/weapons do not count. If the frame is unclear, leave it out until it can be reviewed. On Windows, compute the exact image fingerprint with:

```powershell
(Get-FileHash "data/input/screenshots/ss-3.png" -Algorithm SHA256).Hash.ToLowerInvariant()
```

Copy that value into the row's `source_sha256` column. This is a presence label only; it does not define opponent boxes or body-region points.

If you marked body-region points, compare the COCO pose model against them with:

```powershell
python tools/evaluate_pose_regions.py "data/input/videos/vd-1.mp4" data/annotations/vd-1_user_verified.jsonl
```

This reports pixel and frame-normalized localization errors and coverage. Missing estimates reduce coverage; they are not assigned guessed coordinates.

## Track candidates in a recorded video

Run short-term box association offline and export sampled detections with temporary IDs and image-plane velocity:

```powershell
python tools/track_video.py "data/input/videos/vd-1.mp4" --frame-step 30 --preview-frame 3000
```

For small/distant targets, use source-resolution inference when the GPU has enough memory:

```powershell
python tools/track_video.py "data/input/videos/vd-1.mp4" --frame-step 30 --preserve-source-resolution
```

The JSON report records whether this mode was selected. AP evaluation accepts the same option, and its CSV stores the choice so reports can be compared using matching inference scales.

Add experimental body-region estimates and geometric alignment measurements when desired:

```powershell
python tools/track_video.py "data/input/videos/vd-1.mp4" --frame-step 30 --estimate-body-regions --measure-alignment
```

Use `--crosshair x,y` to set a different reference in source-image pixels. Pose estimates are matched to candidate boxes by one-to-one IoU (`--pose-match-iou-threshold` changes the minimum overlap); unmatched pose observations remain unassociated. `--pose-person-threshold` filters pose-model person detections, while `--keypoint-score-threshold` filters raw keypoint heatmap values. These are distinct scores. The keypoint model is COCO-trained, and its raw keypoint scores are not calibrated confidence values. Alignment is a geometric offset, not hit probability or aim accuracy.

The frame step is in source frames. Unsampled video frames are skipped with indexed seeks while recorded frame indexes and timestamps remain tied to the original video. Use `--start-frame` and exclusive `--stop-frame` to analyze a segment. `--max-missed-updates` controls how many sampled updates an unmatched track can survive before removal (default `1`); larger values may bridge a short detector gap, but can also associate unrelated boxes and need manual review. Results go to `reports/tracks.csv` and the structured `reports/tracks.json`; use `--output` and `--json-output` to choose other paths. The JSON report includes video metadata, analysis settings, the exclusion-config filename and SHA-256, effective source-pixel exclusion boxes, per-frame detections, temporary IDs, image-plane velocity, runtime statistics, and descriptive temporary-track observation counts and observed spans. These spans cover sampled observations only and do not prove continuous presence or identity. An optional preview goes to `data/previews/`. IDs associate boxes only, can fragment when detections disappear or change shape, and do not identify players, teams, or enemies. Velocity is measured in source-image pixels per second, not game-world speed.

To compare tracking settings without repeating detector inference, reassociate a saved report's boxes against the same source-video fingerprint:

```powershell
python tools/reassociate_tracking_report.py reports/vd-1_dashboard_tracks_dense.json "data/input/videos/vd-1.mp4" --max-missed-updates 3 --output reports/vd-1_tracks_missed3.json
```

This changes temporary IDs and image-plane velocities only; it does not rerun the detector or add boxes. The output records the input report hash and selected association settings. The dashboard identifies this report type and shows reassociation processing separately from detector inference; original detector timing stays attached to the input report provenance. Track counts are descriptive comparisons, not identity accuracy; use manually reviewed labels to evaluate tracking quality.

If `--frame-step` is omitted, the tracker chooses a step from the video's source FPS to sample about four frames per second; at 120 FPS this is 30 source frames, and at 60 FPS it is 15. Set `--frame-step` explicitly when you need a different interval. The automatic step is a sampling choice, not a guarantee that brief appearances will be captured.

Velocity-predicted matching after a missed update is an experimental option and remains off by default because the current unlabeled `vd-1` comparison did not show better continuity: it added temporary tracks versus the existing IoU behavior. To compare the option on a recorded clip, add `--predict-after-missed-updates`. This changes candidate association only; it does not create detections during gaps or establish that a track is an enemy or the same player.

Open a saved report in the separate offline dashboard. Its window title includes both the source filename and report name so you can distinguish different analyses of the same video:

```powershell
python tools/open_dashboard.py reports/tracks.json
```

The dashboard loads the report and its local source media, lets you browse sampled video frames or a single screenshot, and draws recorded candidate boxes, temporary IDs, pose points, and alignment references when present. Video reports with frame-step metadata show the selected frame interval beside source FPS. New analysis reports include a SHA-256 fingerprint of the exact source file; the dashboard checks it before displaying results and rejects a same-named file if its contents changed. Detector-evaluation, pose-evaluation, AP, and confidence-sweep CSVs include this fingerprint, and the dashboard checks that they match the tracking report. Legacy reports and evaluation CSVs without a fingerprint remain supported, but evaluation summaries label source matching as unverified when their CSV has no hash. Hashing reads the source file when analyzing, evaluating, and opening the report, which can take a moment for large videos. Use Play samples, Pause, and Stop to review a video's analyzed frame sequence; playback advances only through sampled frames. The **Analyze local media** panel lets you choose an image or recorded video and shows dimensions plus video FPS/duration before running. When a video is selected, it suggests a frame step near four samples per second from that video's FPS; you can edit it. Video analysis can be paused/resumed or cancelled; screenshot inference runs as one operation and cannot be paused mid-inference. Either can optionally enable experimental body-region and alignment estimates. Blank **Crosshair x,y** uses the source-frame center; a custom `x,y` value is in source-image pixels from the top-left and must lie inside the selected frame. The dashboard opens the new report on completion. Video reports record user-paused seconds separately and exclude those waits from throughput. Reports summarize detector candidate confidence (min/mean/median/p95/max) separately from evaluation metrics; these scores are not hit probability or accuracy. They also summarize mean keypoint heatmap responses by estimated body region. These raw model responses are not calibrated confidence or localization accuracy and may exceed 1. The dashboard shows detector and pose evaluation only when you explicitly pass `--detector-evaluation` or `--pose-evaluation`; it does not auto-load files from `reports/`. Detector summaries display label provenance, including unreviewed exploratory or mixed labels, instead of presenting them as manual ground truth. AP and confidence-sweep summaries likewise require explicit `--iou-ap` or `--threshold-sweep` paths and display annotation provenance. Only provide reports based on manually verified labels when you want them presented as accuracy-related results. Pass `--image path\to\source.png` or `--video path\to\source.mp4` when opening a report whose source is outside the corresponding input folder. It does not capture the desktop or interact with a game.

The dashboard also summarizes sampled frames where the detector returned no person candidates, including the longest run of adjacent report samples. Selecting an individual zero-candidate frame repeats that caveat in its detail panel. These are model-output gaps only; they do not establish that no enemy was present.

For `vd-1`, create a denser dashboard report: at 120 FPS it samples every 30 source frames (0.25 seconds) and preserves the 2560×1440 source resolution so small targets retain their input detail:

```powershell
.\.venv\Scripts\python.exe tools\track_video.py "data/input/videos/vd-1.mp4" --frame-step 30 --preserve-source-resolution --output "reports/vd-1_dashboard_tracks_dense.csv" --json-output "reports/vd-1_dashboard_tracks_dense.json"
```

On Windows, double-click `tools/open_dashboard_for_video.bat` and choose a numbered video. The legacy `tools/start_vd1_dashboard.bat` launcher now opens the same picker. It opens the matching dense tracking report and does not load confidence-sweep or IoU/AP files unless manually verified evaluation paths are explicitly supplied. If the report is missing, it shows the offline tracking command above with a frame step selected from the source FPS for about four samples per second. The report shows model candidates, not validated enemy detections. Source-resolution analysis uses more GPU memory and time; it is still an offline sample and can miss appearances shorter than the sampling interval. Inputs and generated reports stay local unless you deliberately stage user-approved media; reports remain ignored by Git.

To see how tall the detector's candidate boxes are relative to the source frame, summarize any saved tracking report:

```powershell
python tools/summarize_candidate_sizes.py reports/vd-1_dashboard_tracks_dense.json --output reports/vd-1_candidate_size_by_frame.csv
```

The CSV has one row per sampled frame, including frames with no candidate. It groups predicted box heights as tiny `<2%`, small `2–6%`, medium `6–16%`, and large `>=16%` of source-frame height. These are model candidate sizes only; they do not identify enemies or measure small-enemy recall. The report and CSV remain local and are ignored by Git.

To prepare a time-spread manual-review shortlist from a tracking report, select the smallest model candidate in each time bin and one frame with zero model candidates where available:

```powershell
python tools/create_review_shortlist.py reports/vd-1_dashboard_tracks_dense.json --bins 6 --output reports/vd-1_manual_review_shortlist.csv
```

The CSV records source frame indexes, timestamps, candidate counts, and why each frame was selected. A zero-candidate frame does not prove that no enemy is visible, and a small candidate does not prove an enemy was detected. Use the frame indexes only as places to inspect manually; this tool creates no labels and performs no evaluation.

If no tracking report exists, prepare a detector-independent shortlist from evenly spaced time bins:

```powershell
python tools/create_uniform_review_shortlist.py "data/input/videos/vd-1.mp4" --samples 12 --output reports/vd-1_manual_review_shortlist.csv
```

This hashes the source and decodes the selected frames to record their timestamps. It does not run the detector or create labels. The Windows review-gallery launcher uses this fallback automatically when both the local shortlist and tracking report are missing. The sample locations are time-spread only; they do not promise to include every brief opponent appearance.

Analyze one screenshot directly if needed:

```powershell
python tools/analyze_image.py "data/input/screenshots/ss-1.png" --estimate-body-regions --measure-alignment --output reports/ss-1.csv --json-output reports/ss-1.json
python tools/open_dashboard.py reports/ss-1.json
```

## Experimental body-region estimate

The optional COCO Keypoint R-CNN experiment can be run on a screenshot or one selected video frame:

```powershell
python -m vantasight "data/input/videos/vd-1.mp4" --frame-index 3000 --estimate-body-regions --max-side 1920
```

It draws visible keypoints and coarse head/chest/lower-torso/leg centers to `data/previews/`. These are geometric estimates from COCO pose keypoints, not Valorant-trained anatomy labels. TorchVision's keypoint heatmap response is a raw score, not a probability or calibrated confidence; missing regions remain unreported. A one-frame `vd-1` experiment showed pose keypoints on both a small in-world character and a first-person arm/weapon false candidate, so pose availability is not a reliable candidate filter. See [the model card](docs/MODEL_CARDS.md).

Measure alignment from the frame-center reference, or configure one in source-image pixels. The standalone screenshot analyzer accepts the same optional reference:

```powershell
python -m vantasight "data/input/screenshots/ss-1.png" --estimate-body-regions --measure-alignment
python -m vantasight "data/input/screenshots/ss-1.png" --estimate-body-regions --measure-alignment --crosshair 959,536
python tools/analyze_image.py "data/input/screenshots/ss-1.png" --estimate-body-regions --measure-alignment --crosshair 959,536
```

The CLI reports pixel distance and distance divided by the frame diagonal for each available estimated region. This is geometry only; it is not hit probability, enemy identification, or an instruction to move aim. A red cross in the preview marks the reference point.

Track sampled candidate boxes in an offline video with [the tracking tool](tools/track_video.py). Its IDs are temporary associations, and its speed values are measured in source-image pixels per second.

## Current scope

- PNG, JPEG, BMP, and WebP screenshots
- Video formats supported by the installed OpenCV build (commonly MP4, AVI, and MOV)
- Frame indices and timestamps are represented in the video input API
- No game-process access, overlays injected into a game, input automation, or aim control

## Run the project checks

From the repository root, run the unit tests and compile check:

```powershell
python -m unittest discover -v
python -m compileall -q src tools tests
```

The unit tests cover geometry, box matching, pose-region evaluation, tracking behavior, JSON report validation, and dashboard evaluation summaries. They do not replace evaluation against manually labeled gameplay frames.

## Research limitations

Detection and body-region estimates must be evaluated on representative footage. Model confidence is not hit probability, and alignment distance is only a geometric measurement. See [the project specification](Valorant_Visual_Analytics_Codex_Spec.md) for the research goals and evaluation plan.

## Author and license

Md. Moshiur Rahman Sajol. Licensed under GNU GPL v3.0; see `LICENSE`.
