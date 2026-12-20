"""Turn the score raster into ranked target polygons in WGS 84."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import geometry_mask, shapes
from shapely.geometry import mapping, shape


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
        poly = shape(geom)
        if not poly.is_valid:  # 8-connected pixels touch at corners, which makes self-touching rings
            poly = shapely.make_valid(poly)
            parts = [g for g in getattr(poly, "geoms", [poly]) if g.geom_type == "Polygon"]
            poly = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
        wgs = shapely.transform(poly, lambda xy: np.column_stack(to_wgs.transform(xy[:, 0], xy[:, 1])))
        wgs = shapely.set_precision(wgs, 1e-6)  # about 0.1 m; keeps the geometry valid
        found.append({"type": "Feature",
                      "geometry": mapping(wgs),
                      "properties": {"mean_score": round(mean, 3), "area_ha": round(area / 1e4, 2)}})
    found.sort(key=lambda f: -f["properties"]["mean_score"])
    for i, f in enumerate(found, 1):
        f["properties"]["rank"] = i
    return found


def write_geojson(path, features) -> Path:
    path = Path(path)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path
