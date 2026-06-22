"""Tests for Rasteric: vegetation indices."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from rasteric import ndvi, evi, savi, ndwi, gndvi, ndmi


@pytest.fixture
def synthetic_raster(tmp_path):
    """Create a synthetic 4-band GeoTIFF for testing indices."""
    width, height = 100, 100
    transform = from_bounds(0, 0, 1, 1, width, height)
    crs = "EPSG:4326"

    # Create bands
    rng = np.random.default_rng(42)
    red = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    green = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    blue = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    nir = red.copy() + rng.integers(200, 800, (height, width)).astype(np.float32)
    swir = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)

    path = tmp_path / "test.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=5, dtype=np.float32, crs=crs, transform=transform,
    ) as dst:
        dst.write(red, 1)
        dst.write(green, 2)
        dst.write(blue, 3)
        dst.write(nir, 4)
        dst.write(swir, 5)

    return path


@pytest.fixture
def synthetic_singleband(tmp_path):
    """Create a single-band raster."""
    width, height = 50, 50
    transform = from_bounds(0, 0, 1, 1, width, height)
    path = tmp_path / "single.tif"
    data = np.random.rand(height, width).astype(np.float32)
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=1, dtype=np.float32, crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write(data, 1)
    return path


class TestVegetationIndices:
    def test_ndvi(self, synthetic_raster, tmp_path):
        out = tmp_path / "ndvi.tif"
        result = ndvi(str(synthetic_raster), str(out), red_band=1, nir_band=4)
        assert result == str(out)
        assert out.exists()
        with rasterio.open(out) as src:
            data = src.read(1)
            assert data.shape == (100, 100)
            assert np.all((data >= -1) & (data <= 1))
            assert not np.all(data == 0)

    def test_ndvi_default_bands(self, synthetic_raster, tmp_path):
        out = tmp_path / "ndvi2.tif"
        result = ndvi(str(synthetic_raster), str(out))
        assert result == str(out)

    def test_evi(self, synthetic_raster, tmp_path):
        out = tmp_path / "evi.tif"
        result = evi(str(synthetic_raster), str(out), nir_band=4, red_band=1, blue_band=3)
        assert result == str(out)
        assert out.exists()
        with rasterio.open(out) as src:
            data = src.read(1)
            assert data.shape == (100, 100)

    def test_savi(self, synthetic_raster, tmp_path):
        out = tmp_path / "savi.tif"
        result = savi(str(synthetic_raster), str(out), nir_band=4, red_band=1)
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            assert np.all((data >= -1) & (data <= 1))

    def test_savi_custom_L(self, synthetic_raster, tmp_path):
        out = tmp_path / "savi2.tif"
        result = savi(str(synthetic_raster), str(out), nir_band=4, red_band=1, L=0.3)
        assert result == str(out)

    def test_ndwi(self, synthetic_raster, tmp_path):
        out = tmp_path / "ndwi.tif"
        result = ndwi(str(synthetic_raster), str(out), green_band=2, swir_band=5)
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            assert np.all((data >= -1) & (data <= 1))

    def test_gndvi(self, synthetic_raster, tmp_path):
        out = tmp_path / "gndvi.tif"
        result = gndvi(str(synthetic_raster), str(out), nir_band=4, green_band=2)
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            assert np.all((data >= -1) & (data <= 1))

    def test_ndmi(self, synthetic_raster, tmp_path):
        out = tmp_path / "ndmi.tif"
        result = ndmi(str(synthetic_raster), str(out), nir_band=4, swir_band=5)
        assert result == str(out)
        with rasterio.open(out) as src:
            data = src.read(1)
            assert np.all((data >= -1) & (data <= 1))
