"""Create a time-spread review shortlist directly from a recorded video."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from vantasight.input import VideoReader, file_sha256


FIELDNAMES = [
    "source_video",
    "source_sha256",
    "frame_index",
    "timestamp_seconds",
    "candidate_count",
    "smallest_candidate_height_pct",
    "selection_reason",
    "time_bin",
]


def uniform_frame_indexes(frame_count: int, sample_count: int) -> list[int]:
    """Choose one frame from the center of each equal-duration time bin."""
    if frame_count < 1:
        raise ValueError("Video must contain at least one frame")
    if sample_count < 1:
        raise ValueError("--samples must be at least 1")
    bin_count = min(frame_count, sample_count)
    indexes = [
        min(frame_count - 1, int((bin_index + 0.5) * frame_count / bin_count))
        for bin_index in range(bin_count)
    ]
    if len(set(indexes)) != len(indexes):
        raise ValueError("Could not create unique frame indexes for this video")
    return indexes


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a fingerprint-bound, time-spread review list without running a detector."
    )
    parser.add_argument("video", type=Path, help="Recorded source video")
    parser.add_argument("--samples", type=int, default=12, help="Maximum frames to sample (default: 12)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/manual_review_shortlist.csv"),
        help="CSV output path",
    )
    args = parser.parse_args()
    video = args.video.expanduser()
    output = args.output.expanduser()

    try:
        if args.samples < 1:
            raise ValueError("--samples must be at least 1")
        source_hash = file_sha256(video)
        with VideoReader(video) as reader:
            if reader.info is None:
                raise ValueError("Could not read video metadata")
            info = reader.info
            if info.fps <= 0 or not math.isfinite(info.fps):
                raise ValueError("Video FPS must be finite and positive")
            indexes = uniform_frame_indexes(info.frame_count, args.samples)
            rows: list[dict[str, object]] = []
            for bin_index, frame_index in enumerate(indexes, start=1):
                frame = reader.read_frame(frame_index)
                rows.append(
                    {
                        "source_video": info.path.name,
                        "source_sha256": source_hash,
                        "frame_index": frame.index,
                        "timestamp_seconds": f"{frame.timestamp_seconds:.6f}",
                        "candidate_count": "",
                        "smallest_candidate_height_pct": "",
                        "selection_reason": "uniform_time_bin_no_detector_run",
                        "time_bin": f"{bin_index}/{len(indexes)}",
                    }
                )

        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, IndexError, RuntimeError) as exc:
        parser.exit(2, f"uniform review shortlist: error: {exc}\n")

    print(f"Selected {len(rows)} time-spread frames from {info.path.name}")
    print(f"CSV: {output.resolve()}")
    print("No detector was run and no labels were created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
