"""Screening of an area for surface signs of gold mineralisation from open satellite data.

Ground is ranked by a combined score of Sentinel-2 iron, clay and ferrous indices and relief lineaments,
or by the clay index alone. Every layer is tested against known gold sites. The result shows where to
look first; it does not find deposits.
"""
import argparse
import calendar
import json
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy import ndimage
from shapely.geometry import shape

STAC_URL = "https://earth-search.aws.element84.com/v1/search"
MRDS_URL = "https://mrdata.usgs.gov/services/wfs/mrds"
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]
WEIGHTS = {"iron": 0.25, "clay": 0.30, "ferrous": 0.15, "lineament": 0.30}
EXCLUDED_COVER = [40, 50, 70, 80, 90, 95]  # WorldCover: crops, built-up, snow, water, wetland, mangrove
PIXEL = 30
GDAL_OPTIONS = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=3, GDAL_HTTP_RETRY_DELAY=1)


# ---------------------------------------------------------------- input data
def make_grid(bbox):
    lon = (bbox[0] + bbox[2]) / 2
    crs = f"EPSG:{(32600 if bbox[1] >= 0 else 32700) + int((lon + 180) // 6) + 1}"
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox)
    width, height = int((east - west) / PIXEL), int((north - south) / PIXEL)
    return {"crs": crs, "transform": from_origin(west, north, PIXEL, PIXEL), "width": width, "height": height}


def read_on_grid(url, grid, resampling=Resampling.bilinear):
    with rasterio.Env(**GDAL_OPTIONS), rasterio.open(url) as src, \
            WarpedVRT(src, resampling=resampling, **grid) as vrt:
        return vrt.read(1)


def find_scenes(bbox, years, months, max_cloud, per_year):
    scenes = []
    for year in years:
        last_day = calendar.monthrange(year, months[1])[1]
        body = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 100,
                "datetime": f"{year}-{months[0]:02d}-01T00:00:00Z/{year}-{months[1]:02d}-{last_day}T23:59:59Z",
                "query": {"eo:cloud_cover": {"lte": max_cloud}}}
        request = urllib.request.Request(STAC_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            found = json.load(response)["features"]
        # Scenes covering the whole area first, then the clearest ones.
        box_poly = shape({"type": "Polygon", "coordinates": [[[bbox[0], bbox[1]], [bbox[2], bbox[1]],
                          [bbox[2], bbox[3]], [bbox[0], bbox[3]], [bbox[0], bbox[1]]]]})
        found.sort(key=lambda f: (-round(shape(f["geometry"]).intersection(box_poly).area / box_poly.area, 2),
                                  f["properties"]["eo:cloud_cover"]))
        scenes += found[:per_year]
    if not scenes:
        raise RuntimeError("no scenes found for this area and period")
    return scenes


def composite(scenes, grid):
    """Median surface reflectance over all cloud-free observations."""
    jobs = [(s, b) for s in scenes for b in BANDS + ["scl"]]

    def load(job):
        scene, band = job
        method = Resampling.nearest if band == "scl" else Resampling.average
        return read_on_grid(scene["assets"][band]["href"], grid, method)

    with ThreadPoolExecutor(8) as pool:
        arrays = dict(zip([(s["id"], b) for s, b in jobs], pool.map(load, jobs)))
    result = {}
    masks = {s["id"]: np.isin(arrays[s["id"], "scl"], [4, 5, 6, 7]) for s in scenes}
    for band in BANDS:
        layers = []
        for scene in scenes:
            values = arrays[scene["id"], band].astype("float32")
            # Since 2022 products carry an offset of 1000; the catalogue says whether it was removed.
            props = scene["properties"]
            baseline = float(props.get("s2:processing_baseline", "0") or 0)
            if baseline >= 4 and not props.get("earthsearch:boa_offset_applied", False):
                values = values - 1000
            layers.append(np.where(masks[scene["id"]] & (values > 0), values / 10000, np.nan))
        with np.errstate(all="ignore"):
            result[band] = np.nanmedian(np.stack(layers), axis=0)
    return result


def tile_name(lat, lon):
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}", f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"


def read_with_mask(url, grid, resampling):
    """Values and a mask of real data, so that a true zero (sea level) is not taken for a gap."""
    with rasterio.Env(**GDAL_OPTIONS), rasterio.open(url) as src, \
            WarpedVRT(src, resampling=resampling, add_alpha=src.nodata is None, **grid) as vrt:
        return vrt.read(1), vrt.dataset_mask() > 0


def mosaic(urls, grid, resampling, empty):
    out = np.full((grid["height"], grid["width"]), empty, "float32")
    filled = np.zeros(out.shape, bool)
    for url in urls:
        data, has_data = read_with_mask(url, grid, resampling)
        new = has_data & ~filled
        out[new] = data[new]
        filled |= new
    return out


def load_relief(bbox, grid):
    urls = []
    for lat in range(int(np.floor(bbox[1])), int(np.floor(bbox[3])) + 1):
        for lon in range(int(np.floor(bbox[0])), int(np.floor(bbox[2])) + 1):
            ns, ew = tile_name(lat, lon)
            name = f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"
            urls.append(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif")
    return mosaic(urls, grid, Resampling.bilinear, np.nan)


def load_cover(bbox, grid):
    urls = []
    for lat in range(int(bbox[1] // 3 * 3), int(bbox[3] // 3 * 3) + 1, 3):
        for lon in range(int(bbox[0] // 3 * 3), int(bbox[2] // 3 * 3) + 1, 3):
            urls.append("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                        f"ESA_WorldCover_10m_2021_v200_{''.join(tile_name(lat, lon))}_Map.tif")
    return mosaic(urls, grid, Resampling.mode, 0)


def load_gold_sites(bbox):
    """Gold records of the USGS Mineral Resources Data System (public domain)."""
    query = urllib.parse.urlencode({
        "service": "WFS", "version": "1.1.0", "request": "GetFeature", "typeName": "mrds",
        "bbox": f"{bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]},EPSG:4326"})
    request = urllib.request.Request(f"{MRDS_URL}?{query}", headers={"User-Agent": "mineral-screening/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        root = ET.fromstring(response.read())
    ms, gml = "{http://mapserver.gis.umn.edu/mapserver}", "{http://www.opengis.net/gml}"
    rows = []
    for item in root.iter(f"{ms}mrds"):
        if "AU" not in (item.findtext(f"{ms}code_list") or "").split():
            continue
        lat, lon = map(float, item.find(f".//{gml}pos").text.split())
        rows.append({"name": item.findtext(f"{ms}site_name"), "status": item.findtext(f"{ms}dev_stat"),
                     "lon": lon, "lat": lat})
    sites = pd.DataFrame(rows, columns=["name", "status", "lon", "lat"])
    return gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs="EPSG:4326")


# ---------------------------------------------------------------- method
def ratio(a, b):
    with np.errstate(all="ignore"):
        return np.where(b > 0, a / b, np.nan)


def disk(radius_px):
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    return (x * x + y * y <= radius_px * radius_px).astype("float32")


def slope_degrees(dem):
    dy, dx = np.gradient(ndimage.gaussian_filter(dem, 1.5), PIXEL)
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def lineament_density(dem, radius_m=1000):
    """Density of linear relief edges seen under light from eight directions."""
    gaps = ~np.isfinite(dem)
    dem = np.where(gaps, np.nanmean(dem) if not gaps.all() else 0, dem)
    dy, dx = np.gradient(ndimage.gaussian_filter(dem, 1.5), PIXEL)
    slope, aspect = np.arctan(np.hypot(dx, dy)), np.arctan2(-dx, dy)
    edges = np.zeros(dem.shape, bool)
    for azimuth in np.radians(range(0, 360, 45)):
        shade = np.sin(np.radians(40)) * np.cos(slope) + \
            np.cos(np.radians(40)) * np.sin(slope) * np.cos(azimuth - aspect)
        image = np.uint8(np.clip(shade, 0, 1) * 255)
        edges |= cv2.Canny(image, 40, 100) > 0
    kernel = disk(int(radius_m / PIXEL))
    density = cv2.filter2D(edges.astype("float32"), -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)
    return np.where(gaps, np.nan, density)


def normalise(layer, valid):
    lo, hi = np.nanpercentile(layer[valid], [2, 98])
    return np.clip((layer - lo) / max(hi - lo, 1e-9), 0, 1)


def score_area(bands, dem, cover, ndvi_max=0.25):
    ndvi = ratio(bands["nir"] - bands["red"], bands["nir"] + bands["red"])
    mndwi = ratio(bands["green"] - bands["swir16"], bands["green"] + bands["swir16"])
    layers = {"iron": ratio(bands["red"], bands["blue"]),
              "clay": ratio(bands["swir16"], bands["swir22"]),
              "ferrous": ratio(bands["swir16"], bands["nir"]),
              "lineament": lineament_density(dem)}
    with np.errstate(all="ignore"):
        valid = (ndvi < ndvi_max) & (mndwi < 0) & ~np.isin(cover, EXCLUDED_COVER)
    for layer in layers.values():
        valid &= np.isfinite(layer)
    if not valid.any():
        raise RuntimeError("no exposed ground left after masking")
    layers = {k: np.where(valid, normalise(v, valid), np.nan).astype("float32") for k, v in layers.items()}
    layers["combined"] = sum(WEIGHTS[k] * layers[k] for k in WEIGHTS)
    return layers


def find_targets(score, top_pct=8, min_pixels=15):
    threshold = np.nanpercentile(score, 100 - top_pct)
    labels, _ = ndimage.label(np.nan_to_num(score, nan=-1) >= threshold, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]


def local_mean(score, radius_m=250):
    valid = np.isfinite(score).astype("float32")
    kernel = disk(int(radius_m / PIXEL))
    total = cv2.filter2D(np.nan_to_num(score), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    count = cv2.filter2D(valid, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    return np.where(count > 0.2 * kernel.sum(), total / np.maximum(count, 1), np.nan)


def interval(ranks, blocks, runs, seed):
    """95% interval of the mean rank, resampling whole blocks."""
    groups = [ranks[[b == block for b in blocks]] for block in sorted(set(blocks))]
    if len(groups) < 5:  # too few blocks say nothing about the uncertainty
        return None
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
            for _ in range(runs)]
    return [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])]


def rank(background, values):
    """Share of the background below every value; ties count half."""
    background = np.sort(background)
    return (np.searchsorted(background, values, "left") + np.searchsorted(background, values, "right")) \
        / 2 / len(background)


def validate(layer, sites, grid, slope=None, runs=1000, seed=1, block_m=3000):
    """Chance that a known site scores above a random point (AUC): 0.5 means no better than random.

    Records within 500 m of each other are counted once: several entries often describe one mine.
    Sites come in clusters, so the 95% interval resamples whole 3 km blocks, not single sites.
    recall_top5 is the share of sites inside the best 5% of the ground.
    Old mines sit on hillsides, so any layer that follows steepness looks useful. With `slope`, auc_same_slope
    compares every site only with ground of similar steepness (ten equal classes).
    """
    smooth = local_mean(layer)
    points, used = sites.to_crs(grid["crs"]).geometry, []
    for p in points:
        if all(p.distance(q) > 500 for q in used):
            used.append(p)
    inverse = ~grid["transform"]
    cells, blocks = [], []
    for p in used:
        col, row = (int(np.floor(v)) for v in inverse * (p.x, p.y))
        if 0 <= row < smooth.shape[0] and 0 <= col < smooth.shape[1] and np.isfinite(smooth[row, col]):
            cells.append((row, col))
            blocks.append((p.x // block_m, p.y // block_m))
    result = {"sites": len(cells), "blocks": len(set(blocks)), "auc": None, "ci": None, "recall_top5": None}
    if not cells:
        return result
    ground = np.isfinite(smooth)
    values = np.array([smooth[c] for c in cells])
    ranks = rank(smooth[ground], values)
    result.update(auc=round(float(ranks.mean()), 3), ci=interval(ranks, blocks, runs, seed),
                  recall_top5=round(float((ranks >= 0.95).mean()), 2))
    if slope is not None:
        steep = local_mean(np.where(np.isfinite(layer), slope, np.nan))
        classes = np.digitize(steep, np.quantile(steep[ground], np.arange(0.1, 1, 0.1)))
        ranks = np.array([rank(smooth[ground & (classes == classes[c])], smooth[c]) for c in cells])
        result.update(auc_same_slope=round(float(ranks.mean()), 3), ci_same_slope=interval(ranks, blocks, runs, seed))
    return result


# ---------------------------------------------------------------- output
def draw(bands, score, targets, sites, grid, check, path, title, rank_by):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = grid["transform"]
    extent = [v / 1000 for v in (t.c, t.c + t.a * grid["width"], t.f + t.e * grid["height"], t.f)]
    rgb = np.dstack([bands[b] for b in ("red", "green", "blue")])
    lo, hi = np.nanpercentile(rgb, [2, 98])
    points = sites.to_crs(grid["crs"]).geometry
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharex=True, sharey=True, layout="constrained")
    axes[0].imshow(np.nan_to_num(np.clip((rgb - lo) / (hi - lo), 0, 1)), extent=extent)
    axes[0].set_title("Sentinel-2 composite and known gold sites (USGS MRDS)")
    image = axes[1].imshow(score, extent=extent, cmap="RdYlBu_r", vmin=0.2, vmax=0.8)
    half = PIXEL / 2000
    axes[1].contour(np.linspace(extent[0] + half, extent[1] - half, grid["width"]),
                    np.linspace(extent[3] - half, extent[2] + half, grid["height"]),
                    targets, levels=[0.5], colors="black", linewidths=0.6)
    summary = "no known sites to test against" if check["auc"] is None else \
        f"AUC {check['auc']:.2f}, on similar slopes {check['auc_same_slope']:.2f}, {check['sites']} sites"
    axes[1].set_title(f"{rank_by.capitalize()} score and targets (outlined)\n{summary}")
    for ax in axes:
        ax.scatter(points.x / 1000, points.y / 1000, s=9, facecolor="none", edgecolor="#00e5ff", linewidth=0.8)
        ax.set_xlabel("Easting, km")
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
    axes[0].set_ylabel("Northing, km")
    fig.colorbar(image, ax=axes[1], shrink=0.6, label="Score")
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save(out, score, targets, grid, layers):
    with rasterio.open(out / "score.tif", "w", driver="GTiff", count=1, dtype="float32", nodata=np.nan,
                       compress="deflate", **grid) as dst:
        dst.write(score, 1)
    rows = [{"geometry": shape(g)} for g, v in features.shapes(targets.astype("uint8"), mask=targets,
                                                                transform=grid["transform"], connectivity=8)]
    if not rows:
        return
    gdf = gpd.GeoDataFrame(rows, crs=grid["crs"])
    gdf["area_ha"] = (gdf.area / 1e4).round(2)
    inside = features.rasterize(zip(gdf.geometry, range(1, len(gdf) + 1)), score.shape, transform=grid["transform"])
    ids = np.arange(1, len(gdf) + 1)
    gdf["mean_score"] = np.round(ndimage.mean(score, inside, ids), 3)
    for name in WEIGHTS:  # what lifted this target
        gdf[name] = np.round(ndimage.mean(layers[name], inside, ids), 2)
    gdf.sort_values("mean_score", ascending=False).to_file(out / "targets.gpkg", driver="GPKG")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bbox", required=True, type=lambda s: [float(v) for v in s.split(",")],
                        help="west,south,east,north in degrees; write --bbox=-117.4,...")
    parser.add_argument("--years", default="2024", type=lambda s: [int(v) for v in s.split(",")])
    parser.add_argument("--months", default="6,9", type=lambda s: [int(v) for v in s.split(",")])
    parser.add_argument("--max-cloud", type=float, default=10)
    parser.add_argument("--scenes-per-year", type=int, default=4)
    parser.add_argument("--rank-by", default="combined", choices=["clay", "combined"], help="layer that selects targets")
    parser.add_argument("--title", default="Mineral screening")
    parser.add_argument("--out", default="output")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    grid = make_grid(args.bbox)
    sites = load_gold_sites(args.bbox)
    scenes = find_scenes(args.bbox, args.years, args.months, args.max_cloud, args.scenes_per_year)
    print(f"scenes: {len(scenes)}, grid {grid['width']}x{grid['height']}")
    bands = composite(scenes, grid)
    dem = load_relief(args.bbox, grid)
    layers = score_area(bands, dem, load_cover(args.bbox, grid))
    score = layers[args.rank_by]
    targets = find_targets(score)
    slope = slope_degrees(dem)
    check = {name: validate(layer, sites, grid, slope) for name, layer in layers.items()}
    # Sites without recorded production: does the score see more than the traces of mining?
    check[f"{args.rank_by}, no production"] = validate(
        score, sites[~sites.status.isin(["Producer", "Past Producer"])], grid, slope)
    # Steepness alone, as the simplest rival: a useful layer has to beat it.
    check["slope only"] = validate(np.where(np.isfinite(score), slope, np.nan).astype("float32"), sites, grid)
    save(out, score, targets, grid, layers)
    (out / "validation.json").write_text(json.dumps(
        {"scenes": [s["id"] for s in scenes], "rank_by": args.rank_by,
         "target_area_pct": round(100 * targets.sum() / np.isfinite(score).sum(), 1),
         "layers": check}, indent=2), encoding="utf-8")
    draw(bands, score, targets, sites, grid, check[args.rank_by], out / "map.png", args.title,
         args.rank_by)
    for name, result in check.items():
        print(name, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
