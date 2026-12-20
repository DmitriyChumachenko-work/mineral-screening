"""Read Sentinel-2 bands for a lon/lat box onto one common grid."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

BANDS = ("B02", "B03", "B04", "B8A", "B11", "B12")


def load_bands(folder, bbox, res: float = 20.0, bands=BANDS, scl: str | None = "SCL"):
    """Return (bands dict, scl or None, transform, crs) on a `res`-metre grid.

    bbox = (west, south, east, north) in degrees. Files are <folder>/<band>.tif,
    e.g. straight from the Sentinel-2 COG bucket on AWS.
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
        out[b] = read(b, Resampling.average).astype(np.float64)
    scl_arr = read(scl, Resampling.nearest) if scl and (folder / f"{scl}.tif").exists() else None
    transform = rasterio.transform.from_origin(left, top, res, res)
    return out, scl_arr, transform, crs
