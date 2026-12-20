"""Read Sentinel-2 bands for a lon/lat box onto one common grid."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

BANDS = ("B02", "B03", "B04", "B8A", "B11", "B12")


def load_bands(folder, bbox, res: float = 20.0, bands=BANDS, scl: str | None = "SCL",
               offset: float = 0.0):
    """Return (bands dict, scl or None, transform, crs) on a `res`-metre grid.

    bbox = (west, south, east, north) in degrees. Files are <folder>/<band>.tif,
    e.g. straight from the Sentinel-2 COG bucket on AWS.

    offset is added to every valid pixel. ESA products since January 2022 (baseline 04.00) need
    -1000; the COGs of Earth Search have it applied already when the scene metadata says
    "earthsearch:boa_offset_applied": true.
    """
    folder = Path(folder)
    with rasterio.open(folder / f"{bands[-1]}.tif") as ref:
        crs = ref.crs
        left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox)
    width = int(round((right - left) / res))
    height = int(round((top - bottom) / res))
    out = {}

    def read(name, resampling):
        with rasterio.open(folder / f"{name}.tif") as src:
            win = from_bounds(left, bottom, right, top, src.transform)
            return src.read(1, window=win, out_shape=(height, width), resampling=resampling,
                            boundless=True, fill_value=0)

    for b in bands:
        data = read(b, Resampling.average).astype(np.float64)
        out[b] = np.where(data > 0, np.maximum(data + offset, 0), 0)  # 0 stays nodata
    scl_arr = read(scl, Resampling.nearest) if scl and (folder / f"{scl}.tif").exists() else None
    transform = rasterio.transform.from_origin(left, top, res, res)
    return out, scl_arr, transform, crs
