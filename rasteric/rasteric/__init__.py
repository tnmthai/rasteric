"""
Rasteric: A Comprehensive Geospatial Library for data preprocessing, analysis, and modeling.
"""

from .raster import (
    convpath,
    normalize,
    norm,
    brighten,
    plot,
    contour,
    hist,
    haversine,
    list_tif,
    extract_band_name,
    stack,
    bandnames,
    getFeatures,
    clip,
    extract,
    savetif,
    mergecsv,
    align_to_shp,
    ndvi,
    zonalstats,
    convras,
    resample,
    reproject,
    stats,
)
from .utils import fix_path, get_files
from .sen2 import process_sen2, upscale

__version__ = "1.1.0"
__all__ = [
    "convpath",
    "normalize",
    "norm",
    "brighten",
    "plot",
    "contour",
    "hist",
    "haversine",
    "list_tif",
    "extract_band_name",
    "stack",
    "bandnames",
    "getFeatures",
    "clip",
    "extract",
    "savetif",
    "mergecsv",
    "align_to_shp",
    "ndvi",
    "zonalstats",
    "convras",
    "resample",
    "reproject",
    "stats",
    "fix_path",
    "get_files",
    "process_sen2",
    "upscale",
]
