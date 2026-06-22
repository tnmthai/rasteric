"""Tests for Rasteric: cloud masking, GLCM texture, time-series, change detection."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from rasteric import cloudmask, change_detect, timeseries


@pytest.fixture
def raster_with_nodata(tmp_path):
    """Single-band raster with NoData."""
    width, height = 20, 20
    transform = from_bounds(0, 0, 1, 1, width, height)
    path = tmp_path / "nodata.tif"
    data = np.random.rand(height, width).astype(np.float32)
    data[:4, :4] = 0  # set some to NoData value
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=1, dtype=np.float32, crs="EPSG:4326", transform=transform,
        nodata=0,
    ) as dst:
        dst.write(data, 1)
    return path


@pytest.fixture
def two_dates(tmp_path):
    """Simulate two time-stamped rasters."""
    width, height = 10, 10
    transform = from_bounds(0, 0, 1, 1, width, height)

    d1 = tmp_path / "ndvi_20230101.tif"
    data1 = np.random.rand(height, width).astype(np.float32) * 0.5 + 0.2
    with rasterio.open(d1, "w", driver="GTiff", height=height, width=width,
                        count=1, dtype=np.float32, crs="EPSG:4326", transform=transform) as dst:
        dst.write(data1, 1)

    d2 = tmp_path / "ndvi_20230615.tif"
    data2 = data1.copy() + np.random.randn(height, width).astype(np.float32) * 0.1
    with rasterio.open(d2, "w", driver="GTiff", height=height, width=width,
                        count=1, dtype=np.float32, crs="EPSG:4326", transform=transform) as dst:
        dst.write(data2, 1)

    return d1, d2


class TestAdvanced:
    def test_cloudmask_qa60(self, tmp_path):
        """Create a raster with a QA60 band (uint16 bitmask)."""
        import rasterio
        width, height = 20, 20
        transform = rasterio.transform.from_bounds(0, 0, 1, 1, width, height)

        path = tmp_path / "qa60_test.tif"
        # Two bands: 1 = data, 2 = QA60 (bitmask: bit 10 = cloud, bit 11 = cloud shadow)
        data = np.random.rand(2, height, width).astype(np.float32)
        data[0, :, :] = np.arange(height * width, dtype=np.float32).reshape(height, width)
        # QA60: set some pixels as cloudy (bit 10 = 1024)
        qa60 = np.zeros((height, width), dtype=np.uint16)
        qa60[:5, :] = 1024  # cloudy pixels
        data[1, :, :] = qa60.astype(np.float32)

        with rasterio.open(
            path, "w", driver="GTiff", height=height, width=width,
            count=2, dtype=np.float32, crs="EPSG:4326", transform=transform,
        ) as dst:
            dst.write(data[0], 1)
            dst.write(data[1], 2)

        out = tmp_path / "masked.tif"
        result = cloudmask(str(path), str(out), method="qa60", cloud_band=2)
        assert result == str(out)
        assert out.exists()

    def test_change_detect_difference(self, two_dates, tmp_path):
        img1, img2 = two_dates
        out = tmp_path / "diff.tif"
        result = change_detect(str(img1), str(img2), str(out), method="difference")
        assert isinstance(result, dict)
        assert result["method"] == "difference"
        assert out.exists()

    def test_change_detect_ratio(self, two_dates, tmp_path):
        img1, img2 = two_dates
        out = tmp_path / "ratio.tif"
        result = change_detect(str(img1), str(img2), str(out), method="ratio")
        assert isinstance(result, dict)
        assert out.exists()

    def test_change_detect_normalized(self, two_dates, tmp_path):
        img1, img2 = two_dates
        out = tmp_path / "norm_change.tif"
        result = change_detect(str(img1), str(img2), str(out), method="normalized")
        assert isinstance(result, dict)
        assert out.exists()

    def test_change_detect_with_threshold(self, two_dates, tmp_path):
        img1, img2 = two_dates
        out = tmp_path / "thresh.tif"
        result = change_detect(str(img1), str(img2), str(out), method="difference", threshold=0.15)
        assert isinstance(result, dict)
        assert "change_pixels" in result

    def test_change_detect_invalid_method(self, two_dates, tmp_path):
        img1, img2 = two_dates
        out = tmp_path / "bad.tif"
        with pytest.raises(ValueError):
            change_detect(str(img1), str(img2), str(out), method="invalid")

    def test_timeseries(self, tmp_path):
        """Create 3 time-stamped rasters and run timeseries."""
        folder = tmp_path / "ts"
        folder.mkdir()

        width, height = 10, 10
        transform = from_bounds(0, 0, 1, 1, width, height)

        for name in ["img_20230101_.tif", "img_20230201_.tif", "img_20230301_.tif"]:
            data = np.random.rand(height, width).astype(np.float32)
            path = folder / name
            with rasterio.open(path, "w", driver="GTiff", height=height, width=width,
                                count=1, dtype=np.float32, crs="EPSG:4326",
                                transform=transform) as dst:
                dst.write(data, 1)

        out_csv = tmp_path / "ts.csv"
        df = timeseries(str(folder), output_csv=str(out_csv))
        assert df is not None
        assert len(df) == 3
        assert out_csv.exists()
        assert "mean" in df.columns  # stat param defaults to 'mean'
