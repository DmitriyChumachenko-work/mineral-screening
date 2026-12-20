"""alteration-map BANDS_DIR --bbox W S E N -o OUTDIR

BANDS_DIR holds Sentinel-2 L2A bands as B02.tif ... B12.tif (+ SCL.tif).
Writes score.tif, targets.geojson and map.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio

from .indices import band_ratios, mask_surface, prospectivity
from .io import load_bands
from .plot import plot_map
from .targets import extract_targets, write_geojson


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bands_dir")
    p.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    p.add_argument("-o", "--outdir", default="alteration_out")
    p.add_argument("--res", type=float, default=20.0)
    p.add_argument("--percentile", type=float, default=98.0)
    p.add_argument("--min-score", type=float, default=0.0, help="absolute lower limit of the score for targets")
    p.add_argument("--offset", type=float, default=0.0,
                   help="added to the bands; -1000 for ESA products since 2022 without the offset applied")
    p.add_argument("--ndvi-max", type=float, default=0.3)
    p.add_argument("--title", default="")
    a = p.parse_args(argv)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    bands, scl, transform, crs = load_bands(a.bands_dir, a.bbox, a.res, offset=a.offset)
    r = band_ratios(bands)
    mask = mask_surface(r, scl, ndvi_max=a.ndvi_max)
    score = prospectivity(r, mask)

    with rasterio.open(out / "score.tif", "w", driver="GTiff", width=score.shape[1], height=score.shape[0],
                       count=1, dtype="float32", crs=crs, transform=transform, nodata=np.nan,
                       compress="deflate") as dst:
        dst.write(score.astype("float32"), 1)
    targets = extract_targets(score, transform, crs, a.percentile, min_score=a.min_score)
    write_geojson(out / "targets.geojson", targets)
    plot_map(bands, r, score, mask, transform, out / "map.png", a.title)
    print(f"bare-ground pixels: {mask.mean():.0%}; targets: {len(targets)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
