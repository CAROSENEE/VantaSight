"""Provenance metadata for source-pixel candidate exclusion regions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from vantasight.input.file_fingerprint import file_sha256


def exclusion_region_provenance(
    regions_file: str | Path,
    regions: Sequence[tuple[int, int, int, int]],
) -> dict[str, object]:
    """Describe the region config and effective bounds used for one analysis run."""

    path = Path(regions_file).expanduser()
    return {
        "regions_file_name": path.name,
        "regions_file_sha256": file_sha256(path) if path.is_file() else None,
        "excluded_regions_xyxy": [list(region) for region in regions],
    }


def exclusion_region_csv_fields(metadata: dict[str, object]) -> dict[str, str]:
    """Return stable, CSV-friendly fields for region configuration provenance."""

    return {
        "regions_file_name": str(metadata["regions_file_name"]),
        "regions_file_sha256": str(metadata["regions_file_sha256"] or ""),
        "excluded_regions_xyxy": json.dumps(
            metadata["excluded_regions_xyxy"], separators=(",", ":")
        ),
    }


def verify_exclusion_region_config_unchanged(
    regions_file: str | Path,
    metadata: dict[str, object],
    *,
    operation: str,
) -> None:
    """Reject an analysis output if its region config changed while it ran."""

    current = exclusion_region_provenance(regions_file, ())
    if current["regions_file_sha256"] != metadata["regions_file_sha256"]:
        raise RuntimeError(
            f"Exclusion-region config changed during {operation}; refusing to write a mismatched report"
        )
