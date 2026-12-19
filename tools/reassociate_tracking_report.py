"""Re-run temporary box association on saved detections without model inference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

from vantasight.analytics import summarize_temporary_tracks, write_tracking_report
from vantasight.input import file_sha256
from vantasight.tracking import IoUTracker
from vantasight.vision import Detection


def reassociate(
    report: dict[str, Any],
    *,
    iou_threshold: float,
    max_missed_updates: int,
    predict_after_missed_updates: bool,
) -> dict[str, Any]:
    """Return a copied tracking report with new IDs assigned to its saved boxes."""

    if report.get("analysis_type") != "offline_sampled_person_candidate_tracking":
        raise ValueError("Input JSON is not a VantaSight sampled tracking report")
    source = report.get("source")
    source_summary = report.get("summary")
    frames = report.get("frames")
    if not isinstance(source, dict) or not isinstance(source_summary, dict) or not isinstance(frames, list):
        raise ValueError("Tracking report must contain source metadata and a frames list")
    width, height = source.get("width"), source.get("height")
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError("Tracking report contains invalid source dimensions")

    tracker = IoUTracker(
        iou_threshold=iou_threshold,
        max_missed_updates=max_missed_updates,
        predict_after_missed_updates=predict_after_missed_updates,
    )
    updated_frames: list[dict[str, Any]] = []
    previous_frame = -1
    previous_timestamp = -math.inf
    for frame_number, frame in enumerate(frames, start=1):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame record {frame_number} is not an object")
        frame_index = frame.get("frame_index")
        timestamp = frame.get("timestamp_seconds")
        detections_data = frame.get("detections")
        if type(frame_index) is not int or frame_index <= previous_frame:
            raise ValueError(f"Frame indexes must be strictly increasing (record {frame_number})")
        if type(timestamp) not in {int, float} or not math.isfinite(timestamp):
            raise ValueError(f"Invalid timestamp in frame {frame_index}")
        if timestamp < previous_timestamp:
            raise ValueError(f"Frame timestamps are not increasing at frame {frame_index}")
        if not isinstance(detections_data, list):
            raise ValueError(f"Detections must be a list in frame {frame_index}")
        if type(frame.get("detection_count")) is not int or frame["detection_count"] != len(detections_data):
            raise ValueError(f"Detection count does not match the list in frame {frame_index}")

        detections: list[Detection] = []
        for detection_index, item in enumerate(detections_data):
            if not isinstance(item, dict):
                raise ValueError(f"Detection {detection_index} in frame {frame_index} is not an object")
            box = item.get("box_xyxy")
            score = item.get("detector_score")
            class_name = item.get("class_name")
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(value) is not int for value in box)
            ):
                raise ValueError(f"Invalid source-pixel box in frame {frame_index}")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Out-of-frame box {box} in frame {frame_index}")
            if type(score) not in {int, float} or not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"Invalid detector score in frame {frame_index}")
            if not isinstance(class_name, str) or not class_name:
                raise ValueError(f"Invalid class name in frame {frame_index}")
            detections.append(Detection(class_name, float(score), tuple(box)))

        tracked = tracker.update(detections, frame_index, float(timestamp))
        updated_frame = dict(frame)
        updated_frame["detections"] = [
            {
                **item,
                "track_id": tracked[index].track_id,
                "velocity_xy_pixels_per_second": (
                    list(tracked[index].velocity_xy_pixels_per_second)
                    if tracked[index].velocity_xy_pixels_per_second is not None
                    else None
                ),
            }
            for index, item in enumerate(detections_data)
        ]
        updated_frames.append(updated_frame)
        previous_frame = frame_index
        previous_timestamp = float(timestamp)

    result = json.loads(json.dumps(report))
    result["analysis_type"] = "offline_saved_detection_reassociation"
    result["frames"] = updated_frames
    result["settings"]["iou_threshold"] = iou_threshold
    result["settings"]["max_missed_updates"] = max_missed_updates
    result["settings"]["predict_after_missed_updates"] = predict_after_missed_updates
    result["summary"]["temporary_tracks"] = summarize_temporary_tracks(updated_frames)
    result["reassociation"] = {
        "inference_repeated": False,
        "description": "Track IDs and image-plane velocities were recalculated from saved detections.",
        "source_detector_summary": {
            key: source_summary.get(key)
            for key in (
                "analysis_elapsed_seconds",
                "analysis_paused_seconds",
                "sampled_frames_per_second",
                "detector_latency_mean_ms",
                "detector_latency_p95_ms",
                "detector_confidence",
            )
            if key in source_summary
        },
        "limitation": (
            "Track summaries describe candidate-box association only; without manually reviewed "
            "identity labels, they do not establish enemy identity or improved tracking accuracy."
        ),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare temporary tracking settings using saved detections, without model inference."
    )
    parser.add_argument("report", type=Path, help="Existing VantaSight tracking JSON")
    parser.add_argument("source_video", type=Path, help="Original video whose fingerprint is in the report")
    parser.add_argument("--iou-threshold", type=float, default=0.30)
    parser.add_argument("--max-missed-updates", type=int, default=1)
    parser.add_argument("--predict-after-missed-updates", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser()
    video_path = args.source_video.expanduser()
    output_path = args.output.expanduser()
    if not 0.0 < args.iou_threshold <= 1.0:
        parser.error("--iou-threshold must be greater than 0 and at most 1")
    if args.max_missed_updates < 0:
        parser.error("--max-missed-updates must be zero or greater")
    if report_path.resolve() == output_path.resolve():
        parser.error("--output must differ from the input report")
    if video_path.resolve() == output_path.resolve():
        parser.error("--output must not overwrite the source video")

    try:
        report_hash = file_sha256(report_path)
        video_hash = file_sha256(video_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("Tracking report root must be a JSON object")
        source = report.get("source")
        if not isinstance(source, dict):
            raise ValueError("Tracking report has no source metadata object")
        if source.get("file_name") != video_path.name:
            raise ValueError("Source video name does not match the tracking report")
        if source.get("source_sha256") != video_hash:
            raise ValueError("Source video fingerprint does not match the tracking report")
        started_at = time.perf_counter()
        result = reassociate(
            report,
            iou_threshold=args.iou_threshold,
            max_missed_updates=args.max_missed_updates,
            predict_after_missed_updates=args.predict_after_missed_updates,
        )
        reassociation_elapsed = time.perf_counter() - started_at
        result["summary"]["analysis_elapsed_seconds"] = reassociation_elapsed
        result["summary"]["analysis_paused_seconds"] = 0.0
        result["summary"]["sampled_frames_per_second"] = (
            len(result["frames"]) / reassociation_elapsed if reassociation_elapsed > 0 else 0.0
        )
        result["summary"]["detector_latency_mean_ms"] = None
        result["summary"]["detector_latency_p95_ms"] = None
        result["summary"]["pose_latency_mean_ms"] = None
        result["summary"]["pose_latency_p95_ms"] = None
        result["reassociation"]["reassociation_elapsed_seconds"] = reassociation_elapsed
        result["reassociation"].update(
            {
                "input_report_file": report_path.name,
                "input_report_sha256": report_hash,
            }
        )
        write_tracking_report(output_path, result)
    except (OSError, json.JSONDecodeError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(2, f"tracking reassociation: error: {exc}\n")

    summary = result["summary"]["temporary_tracks"]
    print(f"Saved detections reassociated; no model inference repeated.")
    print(f"Sampled frames: {len(result['frames'])}; candidates: {result['summary']['candidate_detections']}")
    print(
        f"Temporary tracks: {summary['track_count']}; "
        f"single-observation tracks: {summary['single_observation_tracks']}"
    )
    print(f"Output: {output_path.resolve()}")
    print("This is candidate-box continuity only, not identity accuracy or enemy tracking validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
