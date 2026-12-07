"""Export a fingerprint-checked shortlist as a local offline annotation gallery."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2

from vantasight.analytics import read_video_annotations, validated_opponent_boxes
from vantasight.input import VideoReader, file_sha256, frame_sha256, verify_frame_fingerprint


def _read_shortlist(path: Path, video: Path) -> list[dict[str, object]]:
    video_hash = file_sha256(video)
    required = {"source_video", "source_sha256", "frame_index"}
    records: list[dict[str, object]] = []
    seen: set[int] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Shortlist CSV must contain columns: {', '.join(sorted(required))}")
        for line_number, row in enumerate(reader, start=2):
            if row.get("source_video") != video.name:
                raise ValueError(f"Shortlist video on CSV line {line_number} does not match {video.name}")
            source_hash = row.get("source_sha256")
            if not isinstance(source_hash, str) or source_hash.lower() != video_hash:
                raise ValueError(f"Shortlist source fingerprint on CSV line {line_number} does not match {video}")
            try:
                frame_index = int(row["frame_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid frame_index on shortlist CSV line {line_number}") from exc
            if frame_index < 0 or frame_index in seen:
                raise ValueError(f"Invalid or duplicate frame_index {frame_index} on CSV line {line_number}")
            seen.add(frame_index)
            records.append({
                "frame_index": frame_index,
                "shortlist_timestamp_seconds": row.get("timestamp_seconds", ""),
            })
    if not records:
        raise ValueError(f"Shortlist CSV contains no frames: {path}")
    return records


def _read_draft_suggestions(
    path: Path | None,
    video_name: str,
    selected_frames: set[int],
    width: int,
    height: int,
) -> dict[int, dict[str, object]]:
    """Load explicitly unverified suggestions for display, never as saved labels."""
    if path is None:
        return {}
    records = read_video_annotations(path, video_name, allow_unreviewed=True)
    suggestions: dict[int, dict[str, object]] = {}
    for record in records:
        frame_index = record["frame_index"]
        if frame_index not in selected_frames:
            raise ValueError(f"Draft frame {frame_index} is not in the selected review shortlist")
        review_note = record.get("review_note")
        if record.get("reviewed_manually") is not False or not isinstance(review_note, str) or not review_note.strip():
            raise ValueError(f"Draft frame {frame_index} is not clearly marked as unverified")
        if record.get("provisional_prefill_used") is not False:
            raise ValueError(f"Draft frame {frame_index} contains nested provisional suggestions")
        boxes = validated_opponent_boxes(record, width, height)
        status = record["status"]
        if status == "opponent_visible" and not boxes:
            raise ValueError(f"Draft visible-opponent frame {frame_index} has no boxes")
        if status != "opponent_visible" and boxes:
            raise ValueError(f"Draft non-visible frame {frame_index} must not contain boxes")
        suggestions[frame_index] = {
            "status": status,
            "opponent_boxes_xyxy": [list(box) for box in boxes],
            "source_frame_sha256": record.get("source_frame_sha256"),
        }
    if not suggestions:
        raise ValueError(f"No draft suggestions for {video_name} in {path}")
    return suggestions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export shortlist frames to a local browser-based manual review gallery."
    )
    parser.add_argument("video", type=Path, help="Recorded source video")
    parser.add_argument(
        "--shortlist-csv", type=Path, required=True, help="Fingerprint-bound frame shortlist CSV"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/previews/review_gallery")
    )
    parser.add_argument(
        "--prefill-jsonl",
        type=Path,
        help="Optional unverified draft labels to show as suggestions; they are never saved automatically",
    )
    args = parser.parse_args()

    video = args.video.expanduser()
    shortlist = args.shortlist_csv.expanduser()
    output_dir = args.output_dir.expanduser()
    prefill = args.prefill_jsonl.expanduser() if args.prefill_jsonl else None
    try:
        if not video.is_file():
            raise FileNotFoundError(f"Video does not exist: {video}")
        if not shortlist.is_file():
            raise FileNotFoundError(f"Shortlist CSV does not exist: {shortlist}")
        initial_video_hash = file_sha256(video)
        selected = _read_shortlist(shortlist, video)
        selected_frame_indexes = {int(record["frame_index"]) for record in selected}
        output_dir.mkdir(parents=True, exist_ok=True)
        exported: list[dict] = []
        with VideoReader(video) as reader:
            assert reader.info is not None
            if prefill is not None and not prefill.is_file():
                raise FileNotFoundError(f"Draft suggestion file does not exist: {prefill}")
            suggestions = _read_draft_suggestions(
                prefill,
                reader.info.path.name,
                selected_frame_indexes,
                reader.info.width,
                reader.info.height,
            )
            for record in selected:
                frame_index = int(record["frame_index"])
                frame = reader.read_frame(frame_index)
                suggestion = suggestions.get(frame_index)
                if suggestion is not None:
                    verify_frame_fingerprint(suggestion, frame.pixels, frame_index)
                image_file = f"frame_{frame_index:06d}.jpg"
                image_path = output_dir / image_file
                if not cv2.imwrite(
                    str(image_path), frame.pixels, [cv2.IMWRITE_JPEG_QUALITY, 94]
                ):
                    raise OSError(f"Could not write review frame: {image_path}")
                exported.append({
                    "frame_index": frame.index,
                    "timestamp_seconds": frame.timestamp_seconds,
                    "image_file": image_file,
                    "source_frame_sha256": frame_sha256(frame.pixels),
                    "suggestion": (
                        {
                            "status": suggestion["status"],
                            "opponent_boxes_xyxy": suggestion["opponent_boxes_xyxy"],
                        }
                        if suggestion is not None
                        else None
                    ),
                })
            final_video_hash = file_sha256(reader.info.path)
            if final_video_hash != initial_video_hash:
                raise RuntimeError("Source video changed during review-frame export")
            manifest = {
                "source_video": reader.info.path.name,
                "source_sha256": final_video_hash,
                "source_width": reader.info.width,
                "source_height": reader.info.height,
                "frames": exported,
                "labels_saved": False,
                "suggestion_source": prefill.name if prefill is not None else None,
            }

        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        gallery_data = base64.b64encode(
            json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        template_path = Path(__file__).with_name("review_gallery_template.html")
        template = template_path.read_text(encoding="utf-8")
        if "__GALLERY_DATA__" not in template:
            raise RuntimeError(f"Gallery template has no data placeholder: {template_path}")
        (output_dir / "index.html").write_text(
            template.replace("__GALLERY_DATA__", gallery_data), encoding="utf-8"
        )
        print(f"Exported {len(exported)} original-resolution review frames to {output_dir.resolve()}")
        print(f"Open this local gallery: {(output_dir / 'index.html').resolve()}")
        print("No labels were saved. Suggestions, if present, are unverified and require explicit review and save.")
        return 0
    except (OSError, ValueError, RuntimeError, IndexError) as exc:
        parser.exit(2, f"review gallery: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
