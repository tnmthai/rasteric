"""Tests for Rasteric: data handling (mosaic, stack, clip, resample, reproject)."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from rasteric import stack, mosaic


@pytest.fixture
def two_rasters(tmp_path):
    """Create two single-band rasters for stacking."""
    width, height = 20, 20
    transform = from_bounds(0, 0, 1, 1, width, height)
    paths = []
    for i in range(2):
        path = tmp_path / f"band{i+1}.tif"
        data = np.full((height, width), float(i + 1), dtype=np.float32)
        with rasterio.open(
            path, "w", driver="GTiff", height=height, width=width,
            count=1, dtype=np.float32, crs="EPSG:4326", transform=transform,
        ) as dst:
            dst.write(data, 1)
        paths.append(path)
    return paths


@pytest.fixture
def mosaic_tiles(tmp_path):
    """Create two adjacent tiles for mosaicking."""
    width, height = 20, 20
    t = from_bounds(0, 0, 1, 1, width, height)

    # Left tile
    p1 = tmp_path / "left.tif"
    d1 = np.ones((height, width), dtype=np.float32) * 1
    with rasterio.open(p1, "w", driver="GTiff", height=height, width=width,
                        count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
        dst.write(d1, 1)

    # Right tile (shifted 1 unit east)
    t2 = from_bounds(1, 0, 2, 1, width, height)
    p2 = tmp_path / "right.tif"
    d2 = np.ones((height, width), dtype=np.float32) * 2
    with rasterio.open(p2, "w", driver="GTiff", height=height, width=width,
                        count=1, dtype=np.float32, crs="EPSG:4326", transform=t2) as dst:
        dst.write(d2, 1)

    return p1, p2


class TestDataHandling:
    def test_stack(self, two_rasters, tmp_path):
        out = tmp_path / "stacked.tif"
        folder = two_rasters[0].parent
        result = stack(str(folder), str(out))
        assert result == str(out)
        assert out.exists()
        with rasterio.open(out) as src:
            assert src.count == 2

    def test_stack_empty_folder(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        out = tmp_path / "stacked.tif"
        with pytest.raises(ValueError):
            stack(str(empty), str(out))

    def test_mosaic(self, mosaic_tiles, tmp_path):
        out = tmp_path / "merged.tif"
        folder = mosaic_tiles[0].parent
        result = mosaic(str(folder), str(out))
        assert result == str(out)
        assert out.exists()

    def test_mosaic_empty_folder(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        out = tmp_path / "merged.tif"
        with pytest.raises(ValueError):
            mosaic(str(empty), str(out))
