# Quick look: band-ratio alteration map (Cuprite, Nevada)

A fast first pass that needs only one Sentinel-2 scene and no DEM: clay (B11/B12),
ferric (B4/B2) and ferrous ratios, vegetation, water and cloud masks, a weighted
robust-z score and ranked target polygons. Use it to see in two seconds whether an
area is worth the full `mineral_screening.py` run. (This folder replaces the former
`alteration-mapper` repository.)

![Cuprite, Nevada](cuprite_map.png)

*Sentinel-2 L2A, tile 11SMB, 15 August 2024, 20 m, about 19 x 18 km around Cuprite,
the classic test site for mineral mapping from space. With default settings the tool
returns 52 targets of at least 1 ha; all five top-ranked fall in the East Cuprite
alteration centre. Bright playa sediments in the east give a moderate clay signal,
a known false positive of SWIR ratios. Contains modified Copernicus Sentinel data 2024.*

```bash
S=https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/11/S/MB/2024/8/S2A_11SMB_20240815_0_L2A
mkdir cuprite && for b in B02 B03 B04 B8A B11 B12 SCL; do curl -o cuprite/$b.tif $S/$b.tif; done
cd quicklook
python -m alteration.cli ../cuprite --bbox -117.32 37.46 -117.10 37.62 -o out --title "Cuprite, Nevada"
```

Ratios follow van der Meer et al. (2014), Remote Sensing of Environment. Sentinel-2 has
only two SWIR bands, so this separates "clay or carbonate" from "no clay", not
kaolinite from alunite. It is screening, not a target list.

- The 98th percentile always returns targets, even where there is no alteration: pure noise gives
  targets too. Set an absolute limit with `--min-score`.
- Ratios need true reflectance. ESA products since January 2022 (baseline 04.00) carry an offset
  of 1000; use `--offset -1000` for them. Earth Search COGs marked
  `earthsearch:boa_offset_applied: true` need nothing.
