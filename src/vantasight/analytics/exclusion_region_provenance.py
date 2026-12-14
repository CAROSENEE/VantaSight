"""Provenance metadata for source-pixel candidate exclusion regions."""

from __future__ import annotations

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
