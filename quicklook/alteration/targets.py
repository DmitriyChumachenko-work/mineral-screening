"""Turn the score raster into ranked target polygons in WGS 84."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from rasterio.features import geometry_mask, shapes


def _area(ring):
    x, y = np.asarray(ring).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def extract_targets(score, transform, crs, percentile: float = 98.0, min_pixels: int = 25,
                    min_score: float = 0.0):
    """Polygons of pixels above the given percentile of the score, best mean score first.

    A percentile always selects something, even in a scene without alteration; min_score adds an
    absolute limit (in weighted robust z units), so an empty result becomes possible.
    """
    valid = np.isfinite(score)
    if not valid.any():
        return []
    thr = max(float(np.percentile(score[valid], percentile)), min_score)
    hot = (valid & (score >= thr)).astype(np.uint8)
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    px_area = abs(transform.a * transform.e)
    found = []
    for geom, _ in shapes(hot, mask=hot.astype(bool), transform=transform, connectivity=8):
        area = _area(geom["coordinates"][0]) - sum(_area(h) for h in geom["coordinates"][1:])
        if area < min_pixels * px_area:
            continue
        inside = ~geometry_mask([geom], score.shape, transform)
        mean = float(np.nanmean(score[inside]))
        rings = [[list(map(lambda v: round(v, 6), to_wgs.transform(x, y))) for x, y in ring]
                 for ring in geom["coordinates"]]
        found.append({"type": "Feature",
                      "geometry": {"type": "Polygon", "coordinates": rings},
                      "properties": {"mean_score": round(mean, 3), "area_ha": round(area / 1e4, 2)}})
    found.sort(key=lambda f: -f["properties"]["mean_score"])
    for i, f in enumerate(found, 1):
        f["properties"]["rank"] = i
    return found


def write_geojson(path, features) -> Path:
    path = Path(path)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path
