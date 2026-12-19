"""Summarize numbered gameplay inputs and their review-label readiness."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from vantasight.analytics import read_video_annotations
from vantasight.input import VideoReader, load_image

_VIDEO_PATTERN = re.compile(r"vd-([1-9][0-9]*)\.mp4$", re.IGNORECASE)
_SCREENSHOT_PATTERN = re.compile(r"ss-([1-9][0-9]*)\.(png|jpe?g|bmp|webp)$", re.IGNORECASE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _indexed_files(directory: Path, pattern: re.Pattern[str]) -> tuple[dict[int, Path], list[str]]:
    indexed: dict[int, Path] = {}
    duplicates: list[str] = []
    if not directory.is_dir():
        return indexed, duplicates
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file():
            continue
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        asset_id = int(match.group(1))
        if asset_id in indexed:
            duplicates.append(f"duplicate ID {asset_id}: {indexed[asset_id].name}, {path.name}")
        else:
            indexed[asset_id] = path
    return indexed, duplicates


def _sequence_gaps(ids: set[int]) -> list[int]:
    if not ids:
        return []
    return sorted(set(range(1, max(ids) + 1)) - ids)


def _read_screenshot_labels(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    labels: dict[str, dict[str, str]] = {}
    issues: list[str] = []
    if not path.is_file():
        return labels, [f"screenshot label file missing: {path}"]
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"asset_id", "source_sha256", "visible_in_game_enemy", "user_labeled"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            return labels, [f"screenshot label file lacks columns: {', '.join(sorted(required))}"]
        for line_number, row in enumerate(reader, start=2):
            asset_id = (row.get("asset_id") or "").strip()
            if not asset_id:
                issues.append(f"screenshot label row {line_number} has no asset_id")
            elif asset_id in labels:
                issues.append(f"duplicate screenshot label for {asset_id}")
            else:
                labels[asset_id] = row
    return labels, issues


def _read_video_metadata(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    metadata: dict[str, dict[str, str]] = {}
    issues: list[str] = []
    if not path.is_file():
        return metadata, [f"video metadata file missing: {path}"]
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"video", "game", "source_sha256"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            return metadata, [f"video metadata file lacks columns: {', '.join(sorted(required))}"]
        for line_number, row in enumerate(reader, start=2):
            video_name = (row.get("video") or "").strip()
            game = (row.get("game") or "").strip()
            if not video_name:
                issues.append(f"video metadata row {line_number} has no video filename")
            elif video_name in metadata:
                issues.append(f"duplicate video metadata for {video_name}")
            elif not game:
                issues.append(f"video metadata row {line_number} has no game name")
            else:
                metadata[video_name] = row
    return metadata, issues


def _video_annotation_status(path: Path, video_name: str) -> dict[str, Any]:
    if not path.is_file():
        return {"state": "missing", "rows": 0, "manually_reviewed": 0, "unreviewed": 0}
    try:
        records = read_video_annotations(path, video_name, allow_unreviewed=True)
    except (OSError, ValueError) as exc:
        return {"state": "invalid", "error": str(exc)}
    reviewed = sum(record["_label_provenance"] == "manually_reviewed" for record in records)
    return {
        "state": "present",
        "rows": len(records),
        "manually_reviewed": reviewed,
        "unreviewed": len(records) - reviewed,
        "uncertain": sum(record["status"] == "uncertain" for record in records),
        "opponent_visible": sum(record["status"] == "opponent_visible" for record in records),
        "no_opponent_visible": sum(record["status"] == "no_opponent_visible" for record in records),
    }


def build_inventory(root: Path) -> dict[str, Any]:
    videos_dir = root / "data" / "input" / "videos"
    screenshots_dir = root / "data" / "input" / "screenshots"
    annotations_dir = root / "data" / "annotations"
    previews_dir = root / "data" / "previews"

    videos, duplicate_videos = _indexed_files(videos_dir, _VIDEO_PATTERN)
    screenshots, duplicate_screenshots = _indexed_files(screenshots_dir, _SCREENSHOT_PATTERN)
    try:
        screenshot_labels, label_issues = _read_screenshot_labels(
            annotations_dir / "screenshot_presence.csv"
        )
    except (OSError, csv.Error) as exc:
        screenshot_labels, label_issues = {}, [f"could not read screenshot labels: {exc}"]
    try:
        video_metadata, video_metadata_issues = _read_video_metadata(
            annotations_dir / "video_metadata.csv"
        )
    except (OSError, csv.Error) as exc:
        video_metadata, video_metadata_issues = {}, [f"could not read video metadata: {exc}"]
    video_rows: list[dict[str, Any]] = []
    screenshot_rows: list[dict[str, Any]] = []
    issues = [*duplicate_videos, *duplicate_screenshots, *label_issues, *video_metadata_issues]

    for asset_id, path in sorted(videos.items()):
        row: dict[str, Any] = {
            "id": f"vd-{asset_id}",
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        metadata = video_metadata.get(path.name)
        if metadata is None:
            row["game"] = None
            issues.append(f"{path.name} has no game metadata row")
        elif (metadata.get("source_sha256") or "").strip().lower() != row["sha256"]:
            row["game"] = metadata.get("game")
            issues.append(f"{path.name} video metadata fingerprint does not match current file bytes")
        else:
            row["game"] = metadata["game"].strip()
        try:
            with VideoReader(path) as reader:
                info = reader.info
                assert info is not None
                row["width"] = info.width
                row["height"] = info.height
                row["fps"] = info.fps
                row["frame_count"] = info.frame_count
                row["duration_seconds"] = info.duration_seconds
        except (OSError, ValueError) as exc:
            row["metadata_error"] = str(exc)
            issues.append(f"{path.name}: {exc}")

        annotation_path = annotations_dir / f"{path.stem}_user_verified.jsonl"
        row["annotations"] = _video_annotation_status(annotation_path, path.name)
        gallery_manifest = previews_dir / f"{path.stem}_review_gallery" / "manifest.json"
        if gallery_manifest.is_file():
            try:
                manifest = json.loads(gallery_manifest.read_text(encoding="utf-8"))
                manifest_hash_matches = manifest.get("source_sha256") == row["sha256"]
                row["gallery"] = {
                    "exported_frames": len(manifest.get("frames", [])),
                    "source_hash_matches": manifest_hash_matches,
                    "suggestion_source": manifest.get("suggestion_source"),
                }
                if not manifest_hash_matches:
                    issues.append(f"{path.stem} review gallery is stale for the current video bytes")
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                row["gallery"] = {"error": str(exc)}
                issues.append(f"{path.stem} review gallery manifest is invalid: {exc}")
        else:
            row["gallery"] = None
        video_rows.append(row)

    known_videos = {row["file"] for row in video_rows}
    for metadata_video in sorted(set(video_metadata) - known_videos):
        issues.append(f"video metadata {metadata_video} has no matching numbered source video")

    for asset_id, path in sorted(screenshots.items()):
        row = {
            "id": f"ss-{asset_id}",
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        try:
            image = load_image(path)
            row["width"] = image.width
            row["height"] = image.height
        except (OSError, ValueError) as exc:
            row["metadata_error"] = str(exc)
            issues.append(f"{path.name}: {exc}")
        label = screenshot_labels.get(f"ss-{asset_id}")
        if label is None:
            row["presence_label"] = "missing"
        elif (label.get("user_labeled") or "").strip().lower() not in {"true", "1", "yes"}:
            row["presence_label"] = "not user-labeled"
        elif (label.get("visible_in_game_enemy") or "").strip().lower() not in {
            "true", "1", "yes", "false", "0", "no"
        }:
            row["presence_label"] = "invalid presence value"
            issues.append(f"{path.name} screenshot label has an invalid visible_in_game_enemy value")
        elif (label.get("source_sha256") or "").strip().lower() != row["sha256"]:
            row["presence_label"] = "hash mismatch"
            issues.append(f"{path.name} screenshot label fingerprint does not match current file bytes")
        else:
            visible = (label.get("visible_in_game_enemy") or "").strip().lower() in {"true", "1", "yes"}
            row["presence_label"] = f"user-labeled: {str(visible).lower()}"
        screenshot_rows.append(row)

    known_screenshot_ids = {row["id"] for row in screenshot_rows}
    for label_id in sorted(set(screenshot_labels) - known_screenshot_ids):
        issues.append(f"screenshot label {label_id} has no matching numbered source image")

    for name, ids in (("video", set(videos)), ("screenshot", set(screenshots))):
        gaps = _sequence_gaps(ids)
        if gaps:
            issues.append(f"{name} ID sequence has gaps: {', '.join(map(str, gaps))}")

    if issues:
        next_step = "Resolve the listed dataset issues, then rerun the audit."
    elif not video_rows:
        next_step = "Add a numbered recorded gameplay video such as vd-1.mp4, then rerun the audit."
    elif any(row["annotations"]["state"] == "invalid" for row in video_rows):
        next_step = "Repair the invalid video annotation file before evaluation."
    elif any(row["annotations"]["state"] == "missing" for row in video_rows):
        next_step = "Review the exported video frames and import the manually reviewed JSONL."
    elif any(
        row["annotations"]["state"] == "present" and row["annotations"]["unreviewed"]
        for row in video_rows
    ):
        next_step = "Complete manual review of every video annotation row before evaluation."
    else:
        next_step = (
            "Validate/import canonical annotations against the shortlist and source-frame "
            "fingerprints, then run video evaluation."
        )

    return {
        "root": str(root.resolve()),
        "videos": video_rows,
        "screenshots": screenshot_rows,
        "issues": issues,
        "next_step": next_step,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inventory numbered VantaSight inputs and show annotation readiness."
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true", help="print the inventory as JSON")
    args = parser.parse_args()

    try:
        inventory = build_inventory(args.root.expanduser().resolve())
    except OSError as exc:
        parser.exit(2, f"dataset audit: error: {exc}\n")
    if args.json:
        print(json.dumps(inventory, indent=2))
        return 0

    print(f"VantaSight dataset inventory: {inventory['root']}")
    print(f"Videos: {len(inventory['videos'])}; screenshots: {len(inventory['screenshots'])}")
    for row in inventory["videos"]:
        dims = f"{row.get('width', '?')}x{row.get('height', '?')}"
        duration = row.get("duration_seconds")
        duration_text = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "unknown duration"
        annotation = row["annotations"]
        if annotation["state"] == "missing":
            label_text = "manual labels missing"
        elif annotation["state"] == "invalid":
            label_text = f"annotation file invalid: {annotation['error']}"
        else:
            label_text = (
                f"{annotation['manually_reviewed']}/{annotation['rows']} manually reviewed; "
                f"{annotation['unreviewed']} unverified"
            )
        gallery = row.get("gallery")
        gallery_text = (
            f"gallery frames={gallery['exported_frames']} (source hash match={gallery['source_hash_matches']})"
            if gallery and "exported_frames" in gallery
            else "gallery not exported"
        )
        print(
            f"  {row['id']} [{row.get('game') or 'game unknown'}] {dims}, "
            f"{row.get('fps', '?')} FPS, {duration_text}: {label_text}; {gallery_text}"
        )
    for row in inventory["screenshots"]:
        print(
            f"  {row['id']} {row.get('width', '?')}x{row.get('height', '?')}: "
            f"presence label {row['presence_label']}"
        )
    if inventory["issues"]:
        print("Issues:")
        for issue in inventory["issues"]:
            print(f"  - {issue}")
    print(f"Next: {inventory['next_step']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
