# Mineral screening from open satellite data

Ranks ground by surface signs that often accompany gold: iron-stained and clay-altered rocks, and relief lineaments. The result is tested against known gold sites in four districts.

![Goldfield district, Nevada](example/output/map.png)

## Does it work?

In one district out of four. The weights were set before the tests. The other three districts were chosen before their results were seen and run with the same settings.

| Layer | Goldfield, AUC | Goldfield, similar slopes | Bullfrog, AUC | Bullfrog, similar slopes |
|---|---|---|---|---|
| **Combined score** | **0.76** (0.68-0.84) | **0.78** (0.69-0.84) | **0.63** (0.57-0.70) | **0.39** (0.31-0.49) |
| Clay | 0.84 (0.78-0.89) | 0.84 (0.77-0.89) | 0.51 (0.40-0.61) | 0.38 (0.28-0.49) |
| Iron | 0.72 (0.65-0.79) | 0.72 (0.65-0.78) | 0.47 (0.37-0.59) | 0.46 (0.37-0.57) |
| Ferrous | 0.66 (0.55-0.73) | 0.65 (0.54-0.72) | 0.51 (0.40-0.63) | 0.51 (0.40-0.63) |
| Lineaments | 0.62 (0.54-0.71) | 0.61 (0.54-0.68) | 0.70 (0.64-0.75) | 0.40 (0.31-0.50) |
| Steepness alone | 0.57 (0.51-0.64) | | 0.75 (0.69-0.81) | |
| Known sites tested | 82 | | 43 | |

AUC is the chance that a known site scores higher than a random point; 0.5 means no better than random. The 95% interval is in brackets. "Similar slopes" compares each site only with ground of similar steepness.

- **Goldfield:** the score finds known sites, and steepness does not explain it. Clay is the best layer.
- **Bullfrog:** the score fails. Its 0.63 comes from old mines being on hillsides: steepness alone does better, and among similar slopes the score is worse than random.
- **Old mines:** without the sites that have recorded production the result is nearly the same (similar slopes: 0.78 in Goldfield, 0.41 in Bullfrog). So the Goldfield result does not rest on big old mines alone.
- The best 5% of the ground holds 21% of the known sites in Goldfield and only 2% in Bullfrog. The method is not ready to pick drilling targets.

Two more districts, chosen in advance, show the same: the score does not carry over.

| Layer, similar slopes | Manhattan / Round Mountain, Nevada | Oatman, Arizona |
|---|---|---|
| **Combined score** | **0.54** (0.42-0.66) | **0.37** (0.29-0.46) |
| Clay | 0.64 (0.57-0.72) | 0.48 (0.39-0.56) |
| Iron | 0.38 (0.28-0.49) | 0.38 (0.31-0.46) |
| Ferrous | 0.47 (0.36-0.60) | 0.32 (0.22-0.41) |
| Lineaments | 0.56 (0.47-0.63) | 0.55 (0.45-0.64) |
| Combined score, all ground | 0.64 (0.53-0.74) | 0.41 (0.32-0.50) |
| Known sites tested | 67 | 150 |

- No layer works everywhere. Clay is better than random in Goldfield and Manhattan, no better in Oatman and worse in Bullfrog.
- Use the score only where a check against known sites in the same district supports it.

![Bullfrog district, Nevada](example/output_check/map.png)

## Quick look without a DEM

[`quicklook/`](quicklook/) maps clay and iron-oxide ratios from a single Sentinel-2 scene in about two seconds, shown on Cuprite, Nevada, where all five top targets fall in the known East Cuprite alteration centre.

## Run

```
pip install -r requirements.txt
python mineral_screening.py --bbox=-117.36,37.60,-117.06,37.82 --years 2024 --out output
python mineral_screening.py --bbox=-116.98,36.78,-116.68,37.00 --years 2024 --out output_check
python mineral_screening.py --bbox=-117.20,38.45,-116.90,38.67 --years 2024 --out output_manhattan
python mineral_screening.py --bbox=-114.50,34.92,-114.20,35.14 --years 2024 --out output_oatman
```

`--rank-by clay` selects targets by the clay index instead of the combined score. No accounts are needed. The site check works in the area covered by the USGS database, mostly the USA.

## Method

1. Median of cloud-free Sentinel-2 scenes for the dry season, on a 30 m grid.
2. Vegetation, water, crops and built-up land are masked (NDVI, MNDWI, ESA WorldCover).
3. Indices: iron B4/B2, clay B11/B12, ferrous B11/B8.
4. Lineament density from the Copernicus DEM, lit from eight directions.
5. Layers are scaled to 0..1 and combined: 0.25 iron, 0.30 clay, 0.15 ferrous, 0.30 lineaments.
6. The top 8% of the area, without small patches, becomes `targets.gpkg`, with the mean value of every layer for each target.
7. Known sites within 500 m of each other count once. Sites come in clusters, so the interval is computed by resampling 3 km blocks.

## Limits and open questions

- **Old mines.** Pits and dumps change the surface themselves. The method may partly find traces of mining instead of natural alteration. Prospects without recorded production have small workings too, so the check above separates the two only in part.
- It shows where to look first. It does not detect gold or replace field work.
- Layers are scaled inside each area, so scores of two areas cannot be compared.
- Lineaments include valleys and ridges made by erosion, not only faults. In practice the layer largely follows steep ground.
- Four districts are too few to say in advance where the method works.

Tests: `python -m unittest`

Data: modified Copernicus Sentinel data 2024; Copernicus DEM GLO-30; ESA WorldCover 2021 (CC BY 4.0); USGS MRDS.
