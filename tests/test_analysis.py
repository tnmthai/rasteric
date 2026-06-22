"""Tests for Rasteric: analysis (zonalstats, stats, calc, bandmath)."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from rasteric import stats, calc, bandmath


@pytest.fixture
def single_band(tmp_path):
    """Single-band raster."""
    width, height = 20, 20
    transform = from_bounds(0, 0, 1, 1, width, height)
    path = tmp_path / "test.tif"
    data = np.arange(height * width, dtype=np.float32).reshape(height, width)
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=1, dtype=np.float32, crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write(data, 1)
    return path


@pytest.fixture
def multi_band(tmp_path):
    """Three-band raster."""
    width, height = 10, 10
    transform = from_bounds(0, 0, 1, 1, width, height)
    path = tmp_path / "mb.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=3, dtype=np.float32, crs="EPSG:4326", transform=transform,
    ) as dst:
        for b in range(1, 4):
            dst.write(np.ones((height, width), dtype=np.float32) * b, b)
    return path


class TestAnalysis:
    def test_stats(self, single_band):
        result = stats(str(single_band))
        assert isinstance(result, dict)
        assert "min" in result
        assert "max" in result
        assert "mean" in result
        assert "std" in result
        assert float(result["min"]) == 0.0
        # Data is 0..399 with 400 elements, mean = 199.5
        assert float(result["mean"]) == pytest.approx(199.5, rel=0.01)

    def test_calc(self, single_band, tmp_path):
        out = tmp_path / "calc.tif"
        result = calc(
            "(B1 * 2) + 1",
            inputs={"B1": str(single_band)},
            output_file=str(out),
        )
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            # Original min 0 → 1, max 399 → 799
            assert float(data[0, 0]) == 1.0
            assert float(data[19, 19]) == 799.0

    def test_bandmath(self, single_band, tmp_path):
        out = tmp_path / "bm.tif"
        result = bandmath(str(single_band), "B1 * 2", str(out))
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            assert data[0, 0] == 0.0
            assert data[19, 19] == 798.0
