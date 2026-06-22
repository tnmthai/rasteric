"""Tests for Rasteric: pan-sharpening and classification."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from rasteric import pansharpen, classify


@pytest.fixture
def ms_pan_pair(tmp_path):
    """Create a 4-band multispectral (low-res) and single-band pan (high-res)."""
    width, height = 8, 8
    transform = from_bounds(0, 0, 1, 1, width, height)

    ms = tmp_path / "ms.tif"
    ms_data = np.random.rand(4, height, width).astype(np.float32) * 2000
    with rasterio.open(
        ms, "w", driver="GTiff", height=height, width=width,
        count=4, dtype=np.float32, crs="EPSG:4326", transform=transform,
    ) as dst:
        for b in range(1, 5):
            dst.write(ms_data[b - 1], b)

    pan_width, pan_height = 16, 16
    pan_transform = from_bounds(0, 0, 1, 1, pan_width, pan_height)
    pan = tmp_path / "pan.tif"
    pan_data = np.random.rand(pan_height, pan_width).astype(np.float32) * 2000
    with rasterio.open(
        pan, "w", driver="GTiff", height=pan_height, width=pan_width,
        count=1, dtype=np.float32, crs="EPSG:4326", transform=pan_transform,
    ) as dst:
        dst.write(pan_data, 1)

    return ms, pan


@pytest.fixture
def classification_raster(tmp_path):
    """Single-band raster with distinct clusters."""
    width, height = 30, 30
    transform = from_bounds(0, 0, 1, 1, width, height)
    path = tmp_path / "classify.tif"
    data = np.zeros((height, width), dtype=np.float32)
    data[:10, :] = 10  # cluster 1
    data[10:20, :] = 200  # cluster 2
    data[20:, :] = 50  # cluster 3
    data += np.random.randn(height, width) * 2  # noise
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=1, dtype=np.float32, crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write(data, 1)
    return path


class TestPansharpen:
    def test_gram_schmidt(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        out = tmp_path / "gs.tif"
        result = pansharpen(str(ms), str(pan), str(out), method="gram-schmidt")
        assert result == str(out)

    def test_brovey(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        out = tmp_path / "brovey.tif"
        result = pansharpen(str(ms), str(pan), str(out), method="brovey")
        assert result == str(out)

    def test_ihs(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        out = tmp_path / "ihs.tif"
        result = pansharpen(str(ms), str(pan), str(out), method="ihs")
        assert result == str(out)

    def test_simple_mean(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        out = tmp_path / "mean.tif"
        result = pansharpen(str(ms), str(pan), str(out), method="simple_mean")
        assert result == str(out)

    def test_invalid_method(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        out = tmp_path / "bad.tif"
        with pytest.raises(ValueError):
            pansharpen(str(ms), str(pan), str(out), method="invalid")


class TestClassification:
    def test_kmeans(self, classification_raster, tmp_path):
        out = tmp_path / "kmeans.tif"
        result = classify(str(classification_raster), str(out), method="kmeans", n_clusters=3)
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            # The 3 original clusters plus noise should yield identifiable classes
            assert len(np.unique(data)) == 3

    def test_randomforest_needs_training(self, classification_raster, tmp_path):
        """Random Forest is supervised — requires training_shp and label_column."""
        out = tmp_path / "rf.tif"
        with pytest.raises(ValueError, match="training_shp"):
            classify(str(classification_raster), str(out), method="randomforest", n_clusters=3)
