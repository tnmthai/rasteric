"""Tests for Rasteric."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from rasteric import (
    ndvi, evi, savi, ndwi, gndvi, ndmi,
    pansharpen, classify, cloudmask, change_detect, timeseries,
    stack, mosaic, stats, calc, bandmath, convras,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_raster(tmp_path):
    """Create a synthetic 5-band GeoTIFF for testing indices."""
    width, height = 20, 20
    transform = from_bounds(0, 0, 1, 1, width, height)
    rng = np.random.default_rng(42)
    red = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    green = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    blue = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    nir = red.copy() + rng.integers(200, 800, (height, width)).astype(np.float32)
    swir = rng.integers(500, 2000, (height, width), dtype=np.uint16).astype(np.float32)
    path = tmp_path / "test.tif"
    with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                        count=5, dtype=np.float32, crs="EPSG:4326",
                        transform=transform) as dst:
        dst.write(red, 1)
        dst.write(green, 2)
        dst.write(blue, 3)
        dst.write(nir, 4)
        dst.write(swir, 5)
    return path


@pytest.fixture
def ms_pan_pair(tmp_path):
    """4-band MS + single-band pan."""
    t = from_bounds(0, 0, 1, 1, 8, 8)
    ms = tmp_path / "ms.tif"
    d = np.random.rand(4, 8, 8).astype(np.float32) * 2000
    with rasterio.open(ms, "w", driver="GTiff", height=8, width=8, count=4,
                       dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
        for b in range(1, 5):
            dst.write(d[b - 1], b)
    pt = from_bounds(0, 0, 1, 1, 16, 16)
    pan = tmp_path / "pan.tif"
    with rasterio.open(pan, "w", driver="GTiff", height=16, width=16, count=1,
                       dtype=np.float32, crs="EPSG:4326", transform=pt) as dst:
        dst.write(np.random.rand(16, 16).astype(np.float32) * 2000, 1)
    return ms, pan


@pytest.fixture
def class_raster(tmp_path):
    """Raster with 3 clusters."""
    width, height = 15, 15
    path = tmp_path / "class.tif"
    data = np.zeros((height, width), dtype=np.float32)
    data[:5, :] = 10
    data[5:10, :] = 200
    data[10:, :] = 50
    data += np.random.randn(height, width) * 2
    with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                       count=1, dtype=np.float32, crs="EPSG:4326",
                       transform=from_bounds(0, 0, 1, 1, width, height)) as dst:
        dst.write(data, 1)
    return path


@pytest.fixture
def two_rasters(tmp_path):
    """Two single-band rasters for stack/mosaic testing."""
    width, height = 10, 10
    t = from_bounds(0, 0, 1, 1, width, height)
    p1 = tmp_path / "a.tif"
    d1 = np.ones((height, width), dtype=np.float32)
    with rasterio.open(p1, "w", driver="GTiff", height=height, width=width,
                       count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
        dst.write(d1, 1)
    t2 = from_bounds(1, 0, 2, 1, width, height)
    p2 = tmp_path / "b.tif"
    d2 = np.ones((height, width), dtype=np.float32) * 2
    with rasterio.open(p2, "w", driver="GTiff", height=height, width=width,
                       count=1, dtype=np.float32, crs="EPSG:4326", transform=t2) as dst:
        dst.write(d2, 1)
    return [p1, p2]


# ---------------------------------------------------------------------------
# Vegetation indices
# ---------------------------------------------------------------------------

class TestIndices:
    def test_ndvi(self, synthetic_raster, tmp_path):
        out = tmp_path / "ndvi.tif"
        r = ndvi(str(synthetic_raster), str(out), red_band=1, nir_band=4)
        assert r == str(out)
        with rasterio.open(out) as src:
            d = src.read(1)
            assert d.shape == (20, 20)
            assert np.all((d >= -1) & (d <= 1))

    def test_ndvi_default_bands(self, synthetic_raster, tmp_path):
        r = ndvi(str(synthetic_raster), str(tmp_path / "ndvi2.tif"))
        assert r == str(tmp_path / "ndvi2.tif")

    def test_evi(self, synthetic_raster, tmp_path):
        r = evi(str(synthetic_raster), str(tmp_path / "evi.tif"),
                nir_band=4, red_band=1, blue_band=3)
        assert r == str(tmp_path / "evi.tif")

    def test_savi(self, synthetic_raster, tmp_path):
        r = savi(str(synthetic_raster), str(tmp_path / "savi.tif"),
                 nir_band=4, red_band=1)
        assert r == str(tmp_path / "savi.tif")
        with rasterio.open(r) as src:
            assert np.all((src.read(1) >= -1) & (src.read(1) <= 1))

    def test_savi_custom_L(self, synthetic_raster, tmp_path):
        r = savi(str(synthetic_raster), str(tmp_path / "savi2.tif"),
                 nir_band=4, red_band=1, L=0.3)
        assert r == str(tmp_path / "savi2.tif")

    def test_ndwi(self, synthetic_raster, tmp_path):
        r = ndwi(str(synthetic_raster), str(tmp_path / "ndwi.tif"),
                 green_band=2, swir_band=5)
        assert r == str(tmp_path / "ndwi.tif")

    def test_gndvi(self, synthetic_raster, tmp_path):
        r = gndvi(str(synthetic_raster), str(tmp_path / "gndvi.tif"),
                  nir_band=4, green_band=2)
        assert r == str(tmp_path / "gndvi.tif")

    def test_ndmi(self, synthetic_raster, tmp_path):
        r = ndmi(str(synthetic_raster), str(tmp_path / "ndmi.tif"),
                 nir_band=4, swir_band=5)
        assert r == str(tmp_path / "ndmi.tif")


# ---------------------------------------------------------------------------
# Pan-sharpening
# ---------------------------------------------------------------------------

class TestPansharpen:
    def test_gram_schmidt(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        r = pansharpen(str(ms), str(pan), str(tmp_path / "gs.tif"), method="gram-schmidt")
        assert r == str(tmp_path / "gs.tif")

    def test_brovey(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        r = pansharpen(str(ms), str(pan), str(tmp_path / "brovey.tif"), method="brovey")
        assert r == str(tmp_path / "brovey.tif")

    def test_ihs(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        r = pansharpen(str(ms), str(pan), str(tmp_path / "ihs.tif"), method="ihs")
        assert r == str(tmp_path / "ihs.tif")

    def test_simple_mean(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        r = pansharpen(str(ms), str(pan), str(tmp_path / "mean.tif"), method="simple_mean")
        assert r == str(tmp_path / "mean.tif")

    def test_invalid_method(self, ms_pan_pair, tmp_path):
        ms, pan = ms_pan_pair
        with pytest.raises(ValueError):
            pansharpen(str(ms), str(pan), str(tmp_path / "bad.tif"), method="invalid")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

class TestClassification:
    def test_kmeans(self, class_raster, tmp_path):
        r = classify(str(class_raster), str(tmp_path / "km.tif"), method="kmeans", n_clusters=3)
        assert r == str(tmp_path / "km.tif")
        with rasterio.open(r) as src:
            assert len(np.unique(src.read(1))) == 3


# ---------------------------------------------------------------------------
# Data handling
# ---------------------------------------------------------------------------

class TestDataHandling:
    def test_stack(self, two_rasters, tmp_path):
        r = stack(str(two_rasters[0].parent), str(tmp_path / "stacked.tif"))
        assert r == str(tmp_path / "stacked.tif")
        with rasterio.open(r) as src:
            assert src.count == 2

    def test_stack_empty_folder(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError):
            stack(str(empty), str(tmp_path / "out.tif"))

    def test_mosaic(self, two_rasters, tmp_path):
        r = mosaic(str(two_rasters[0].parent), str(tmp_path / "merged.tif"))
        assert r == str(tmp_path / "merged.tif")

    def test_mosaic_empty_folder(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError):
            mosaic(str(empty), str(tmp_path / "out.tif"))


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

class TestAnalysis:
    def test_stats(self, tmp_path):
        """Single-band with known values 0..399."""
        width, height = 20, 20
        path = tmp_path / "s.tif"
        data = np.arange(400, dtype=np.float32).reshape(height, width)
        t = from_bounds(0, 0, 1, 1, width, height)
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                           count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
            dst.write(data, 1)
        result = stats(str(path))
        assert float(result["min"]) == 0.0
        assert float(result["max"]) == 399.0
        assert float(result["mean"]) == pytest.approx(199.5, rel=0.01)

    def test_calc(self, tmp_path):
        width, height = 20, 20
        path = tmp_path / "s.tif"
        data = np.arange(400, dtype=np.float32).reshape(height, width)
        t = from_bounds(0, 0, 1, 1, width, height)
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                           count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
            dst.write(data, 1)
        out = tmp_path / "c.tif"
        r = calc("(B1 * 2) + 1", inputs={"B1": str(path)}, output_file=str(out))
        assert r == str(out)
        with rasterio.open(out) as src:
            assert float(src.read(1)[0, 0]) == 1.0
            assert float(src.read(1)[19, 19]) == 799.0

    def test_bandmath(self, tmp_path):
        width, height = 10, 10
        path = tmp_path / "s.tif"
        t = from_bounds(0, 0, 1, 1, width, height)
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                           count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
            dst.write(np.arange(100, dtype=np.float32).reshape(height, width), 1)
        out = tmp_path / "bm.tif"
        r = bandmath(str(path), "B1 * 2", str(out))
        assert r == str(out)
        with rasterio.open(out) as src:
            assert float(src.read(1)[9, 9]) == 198.0


# ---------------------------------------------------------------------------
# Advanced
# ---------------------------------------------------------------------------

class TestAdvanced:
    def test_cloudmask_qa60(self, tmp_path):
        width, height = 10, 10
        t = from_bounds(0, 0, 1, 1, width, height)
        path = tmp_path / "qa60.tif"
        data = np.random.rand(2, height, width).astype(np.float32)
        data[0] = np.arange(100, dtype=np.float32).reshape(height, width)
        qa60 = np.zeros((height, width), dtype=np.uint16)
        qa60[:3, :] = 1024
        data[1] = qa60.astype(np.float32)
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                           count=2, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
            dst.write(data[0], 1)
            dst.write(data[1], 2)
        r = cloudmask(str(path), str(tmp_path / "masked.tif"), method="qa60", cloud_band=2)
        assert r == str(tmp_path / "masked.tif")

    def test_change_detect(self, tmp_path):
        width, height = 10, 10
        t = from_bounds(0, 0, 1, 1, width, height)
        p1, p2 = tmp_path / "a.tif", tmp_path / "b.tif"
        d1 = np.random.rand(height, width).astype(np.float32) * 0.5 + 0.2
        with rasterio.open(p1, "w", driver="GTiff", height=height, width=width,
                           count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
            dst.write(d1, 1)
        with rasterio.open(p2, "w", driver="GTiff", height=height, width=width,
                           count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
            dst.write(d1 + np.random.randn(height, width).astype(np.float32) * 0.1, 1)
        r = change_detect(str(p1), str(p2), str(tmp_path / "diff.tif"), method="difference")
        assert isinstance(r, dict)
        assert "mean_change" in r

    def test_timeseries(self, tmp_path):
        folder = tmp_path / "ts"
        folder.mkdir()
        t = from_bounds(0, 0, 1, 1, 10, 10)
        for name in ["x_20230101_.tif", "x_20230201_.tif", "x_20230301_.tif"]:
            with rasterio.open(folder / name, "w", driver="GTiff", height=10, width=10,
                               count=1, dtype=np.float32, crs="EPSG:4326", transform=t) as dst:
                dst.write(np.random.rand(10, 10).astype(np.float32), 1)
        df = timeseries(str(folder), output_csv=str(tmp_path / "ts.csv"))
        assert len(df) == 3


class TestConvras:
    def test_polygons_have_right_area_and_value(self, tmp_path):
        data = np.zeros((50, 50), dtype=np.uint8)
        data[5:20, 5:15] = 1
        data[30:40, 30:45] = 2
        tif, shp = tmp_path / "classes.tif", tmp_path / "classes.shp"
        with rasterio.open(tif, "w", driver="GTiff", height=50, width=50, count=1,
                           dtype=np.uint8, crs="EPSG:32648", nodata=0,
                           transform=from_bounds(490000, 1019000, 491000, 1020000, 50, 50)) as dst:
            dst.write(data, 1)
        convras(str(tif), str(shp), field_name="class")
        gdf = gpd.read_file(shp).sort_values("class")
        assert gdf["class"].tolist() == [1, 2]
        assert gdf.area.tolist() == pytest.approx([60000, 60000])
        assert gdf.crs.to_epsg() == 32648
