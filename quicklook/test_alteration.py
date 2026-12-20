import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from alteration import band_ratios, extract_targets, mask_surface, prospectivity, robust_z
from alteration.cli import main


def synthetic(h=80, w=80):
    """Grey desert with an altered patch (clay + iron) and a vegetated strip."""
    b = {k: np.full((h, w), 0.25) for k in ("B02", "B03", "B04", "B8A", "B11", "B12")}
    rng = np.random.default_rng(0)
    for k in b:
        b[k] = b[k] + rng.normal(0, 0.003, (h, w))
    # altered zone: bright B11 vs B12 (clay), red vs blue (ferric)
    b["B12"][30:40, 30:40] *= 0.75
    b["B04"][30:40, 30:40] *= 1.3
    b["B02"][30:40, 30:40] *= 0.8
    # vegetation: high NIR, low red
    b["B8A"][:, 70:] = 0.5
    b["B04"][:, 70:] = 0.05
    return b


def test_ratios_light_up_altered_patch():
    r = band_ratios(synthetic())
    assert r["clay"][35, 35] > 1.2 > r["clay"][5, 5]
    assert r["ferric"][35, 35] > 1.5 * r["ferric"][5, 5]


def test_vegetation_masked():
    r = band_ratios(synthetic())
    m = mask_surface(r)
    assert not m[:, 75].any() and m[5, 5]


def test_scl_masks_cloud():
    b = synthetic()
    scl = np.full((80, 80), 5, np.uint8)
    scl[:10] = 9
    m = mask_surface(band_ratios(b), scl)
    assert not m[:10].any()


def test_robust_z_ignores_masked():
    x = np.array([1.0, 2, 3, 4, 5, 1000])
    z = robust_z(x, np.array([1, 1, 1, 1, 1, 0], bool))
    assert np.isnan(z[5]) and z[2] == pytest.approx(0)


def test_score_peaks_in_patch_and_target_found():
    b = synthetic()
    r = band_ratios(b)
    m = mask_surface(r)
    s = prospectivity(r, m)
    assert np.nanargmax(s) // 80 in range(30, 40)
    t = from_origin(500000, 4160000, 20, 20)
    feats = extract_targets(s, t, "EPSG:32611", percentile=97, min_pixels=6)
    assert feats and feats[0]["properties"]["rank"] == 1
    lon, lat = feats[0]["geometry"]["coordinates"][0][0]
    assert -118 < lon < -116 and 37 < lat < 38
    assert feats[0]["properties"]["area_ha"] == pytest.approx(4.0, abs=0.5)  # 10x10 px of 20 m


def test_cli_end_to_end(tmp_path):
    b = synthetic(200, 200)
    t = from_origin(500000, 4160000, 20, 20)
    for k, v in b.items():
        with rasterio.open(tmp_path / f"{k}.tif", "w", driver="GTiff", width=200, height=200, count=1,
                           dtype="uint16", crs="EPSG:32611", transform=t) as dst:
            dst.write((v * 10000).astype("uint16"), 1)
    out = tmp_path / "out"
    # bbox inside the synthetic tile
    assert main([str(tmp_path), "--bbox", "-117.0", "37.56", "-116.98", "37.575", "-o", str(out)]) == 0
    assert (out / "score.tif").exists() and (out / "map.png").exists()
    json.loads((out / "targets.geojson").read_text())


def test_offset_restores_the_ratio(tmp_path):
    from pyproj import Transformer
    from alteration import load_bands
    t = from_origin(500000, 4160000, 20, 20)
    for k in ("B02", "B03", "B04", "B8A", "B11", "B12"):
        data = np.full((200, 200), 4000 if k == "B11" else 3000, "uint16")  # 3000 and 2000 plus 1000
        data[:20] = 0
        with rasterio.open(tmp_path / f"{k}.tif", "w", driver="GTiff", width=200, height=200, count=1,
                           dtype="uint16", crs="EPSG:32611", transform=t, nodata=0) as dst:
            dst.write(data, 1)
    w, s, e, n = *Transformer.from_crs(32611, 4326, always_xy=True).transform(500400, 4156400), \
        *Transformer.from_crs(32611, 4326, always_xy=True).transform(503600, 4160000)
    raw = band_ratios(load_bands(tmp_path, (w, s, e, n))[0])["clay"]
    bands = load_bands(tmp_path, (w, s, e, n), offset=-1000)[0]
    assert np.nanmedian(raw) == pytest.approx(4 / 3)
    assert np.nanmedian(band_ratios(bands)["clay"]) == pytest.approx(1.5)
    assert (bands["B11"][:15] == 0).all()  # nodata is not shifted


def test_min_score_can_give_no_targets():
    s = np.random.default_rng(0).normal(0, 1, (300, 300))
    for axis in (0, 1):  # smooth noise, as in a real image
        s = np.apply_along_axis(np.convolve, axis, s, np.ones(11) / 11, mode="same")
    s = np.abs(s)
    t = from_origin(500000, 4160000, 20, 20)
    assert extract_targets(s, t, "EPSG:32611")  # the percentile alone finds targets in noise
    assert extract_targets(s, t, "EPSG:32611", min_score=3) == []


def test_target_polygons_are_valid():
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from alteration.targets import extract_targets
    score = np.random.default_rng(0).normal(size=(200, 200))
    found = extract_targets(score, from_origin(500000, 4000000, 20, 20), "EPSG:32611",
                            percentile=90, min_pixels=1)
    assert found and all(shape(f["geometry"]).is_valid for f in found)
