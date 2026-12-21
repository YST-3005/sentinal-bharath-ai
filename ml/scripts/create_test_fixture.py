"""
Generates a small SYNTHETIC software-test GeoTIFF pair strictly for automated
CI/pytest verification of Rasterio I/O, CRS preservation, and EDSR pipeline steps.

NEVER present these generated files as real Sentinel-2 or VENuS observations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def create_fixture(out_dir: str) -> tuple[Path, Path]:
    import rasterio
    from rasterio.transform import from_origin

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    lr_path = target / "TEST_FIXTURE_s2_10m.tif"
    hr_path = target / "TEST_FIXTURE_vs_5m.tif"

    rng = np.random.default_rng(42)
    lr = (rng.uniform(0.08, 0.45, size=(4, 64, 64)) * 10000).astype(np.uint16)
    hr = (rng.uniform(0.08, 0.45, size=(4, 128, 128)) * 10000).astype(np.uint16)

    with rasterio.open(
        lr_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=4,
        dtype=np.uint16,
        crs="EPSG:32643",
        transform=from_origin(700000, 3170000, 10, 10),
    ) as dst:
        dst.write(lr)
        dst.update_tags(SOURCE="SYNTHETIC_SOFTWARE_TEST_FIXTURE_ONLY")

    with rasterio.open(
        hr_path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=4,
        dtype=np.uint16,
        crs="EPSG:32643",
        transform=from_origin(700000, 3170000, 5, 5),
    ) as dst:
        dst.write(hr)
        dst.update_tags(SOURCE="SYNTHETIC_SOFTWARE_TEST_FIXTURE_ONLY")

    return lr_path, hr_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./data/test_fixtures")
    args = parser.parse_args()
    lr_p, hr_p = create_fixture(args.out)
    print(f"Created SYNTHETIC test fixtures: {lr_p}, {hr_p}")
