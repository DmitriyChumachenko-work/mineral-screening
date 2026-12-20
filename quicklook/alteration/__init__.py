"""Hydrothermal alteration mapping from Sentinel-2 band ratios."""
from .indices import band_ratios, robust_z, mask_surface, prospectivity, WEIGHTS
from .io import load_bands
from .targets import extract_targets, write_geojson

__all__ = ["band_ratios", "robust_z", "mask_surface", "prospectivity", "WEIGHTS",
           "load_bands", "extract_targets", "write_geojson"]
__version__ = "0.1.0"
