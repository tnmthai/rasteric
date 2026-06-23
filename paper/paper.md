---
title: 'Rasteric: A Python Geospatial Library for Raster Preprocessing, Analysis, Visualization, and Modeling'
tags:
  - Python
  - geospatial
  - raster
  - remote sensing
  - vegetation indices
  - pan-sharpening
  - image classification
  - Sentinel-2
authors:
  - name: Tran-Nguyen Minh-Thai
    orcid: 0000-0002-3761-7499
    affiliation: 1
affiliations:
  - name: College of Information and Communication Technology, Can Tho University, Viet Nam
    index: 1
date: 2026-06-23
bibliography: paper.bib
---

# Summary

Rasteric is a Python library for raster geospatial data processing, analysis, visualization, and machine learning. It provides a high-level, function-based interface built on top of established libraries including Rasterio [@rasterio], scikit-image [@scikit_image], scikit-learn [@sklearn], and GeoPandas [@geopandas]. Rasteric targets GIS practitioners and remote sensing researchers who need to perform common raster workflows---vegetation index calculation, pan-sharpening, land-cover classification, training sample extraction, and Sentinel-2 preprocessing---without writing low-level Rasterio or NumPy boilerplate.

# Statement of need

Processing raster geospatial data in Python typically requires chaining calls across several low-level libraries. For example, computing a vegetation index involves opening a raster with Rasterio, reading individual bands, performing array arithmetic, and writing the result. Each of these steps requires understanding Rasterio's file handling, NumPy indexing, and CRS management. While Rasterio and GDAL [@gdal] provide complete control over geospatial data I/O, they expose a low-level API that can be cumbersome for rapid prototyping and teaching.

Existing high-level wrappers such as rioxarray provide xarray-based access to raster data but assume familiarity with NumPy conventions and require users to write band arithmetic manually. Other tools like geemap focus on Google Earth Engine's cloud platform and are not designed for local file processing. Rasteric fills this gap by providing a flat, intuitive function API where a single function call computes an index or performs a classification, while sensible defaults enable immediate use without configuration.

Rasteric is designed for GIS educators, remote sensing students, and researchers who work with satellite imagery in local file systems. A researcher analyzing agricultural fields can compute NDVI, extract zonal statistics, run a Random Forest classification, and export results---all using five or six function calls that each accept simple file paths as arguments.

# Features

Rasteric provides approximately 40 public functions organized into workflows:

- **Vegetation indices**: NDVI, EVI, SAVI, NDWI, GNDVI, NDMI with configurable band parameters
- **Pan-sharpening**: Brovey, Gram-Schmidt, IHS, and simple mean methods
- **Classification**: K-Means unsupervised and Random Forest supervised (requires training shapefile)
- **Cloud masking**: QA60 band bitmask (Sentinel-2) and SCL scene classification
- **Data handling**: stack, mosaic, clip, reproject, resample, fill NoData
- **Analysis**: zonal statistics, raster statistics, band math, change detection, time-series extraction
- **Machine learning preparation**: training sample extraction from points, train-test splitting
- **Sentinel-2 pipeline**: band resampling, stack creation, cloud masking via `process_sen2()`

# Examples

## Vegetation index

```python
import rasteric

result = rasteric.ndvi("sentinel2.tif", "ndvi.tif", red_band=3, nir_band=4)
# result == "ndvi.tif"
```

## Pan-sharpening

```python
import rasteric

rasteric.pansharpen("ms.tif", "pan.tif", "sharpened.tif", method="gram-schmidt")
```

## Classification

```python
import rasteric

# Unsupervised (K-Means)
rasteric.classify("image.tif", "classes_kmeans.tif", method="kmeans", n_clusters=5)

# Supervised (Random Forest) — requires training shapefile
rasteric.classify("image.tif", "classes_rf.tif", method="randomforest",
                  training_shp="training.shp", label_column="class")
```

## Sentinel-2 processing pipeline

```python
import rasteric

rasteric.process_sen2("S2A_input", "S2A_processed")  # source_folder, output_folder
```

## Training sample extraction

```python
import rasteric

rasteric.sample("image.tif", "points.shp", "samples.csv", label_column="landcover")
```

# Acknowledgements

The author acknowledges the support of the College of Information and Communication Technology at Can Tho University.

# References
