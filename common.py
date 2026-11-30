"""Shared constants and helpers used by training and the app."""
import numpy as np
import pandas as pd

# Quality classes (index = integer label used by the model)
LABELS = ["Good", "Moderate", "Poor"]

# Satellite-derived features (Sentinel-2, averaged over water pixels around the point)
#   ndwi : water index        (B3 - B8) / (B3 + B8)
#   ndti : turbidity index    (B4 - B3) / (B4 + B3)   higher = more suspended sediment
#   ndci : chlorophyll index  (B5 - B4) / (B5 + B4)   higher = more algae
#   red  : red reflectance (B4), a simple turbidity proxy
SAT_FEATURES = ["ndwi", "ndti", "ndci", "red"]


def build_vector(feature_names, image_feats, sat_feats=None):
    """Return a (1, n_features) array in the exact order the model was trained on.

    Missing values (e.g. no cloud-free satellite scene) become NaN and are
    median-imputed inside the model pipeline.
    """
    merged = dict(image_feats)
    if sat_feats:
        merged.update({k: sat_feats.get(k) for k in SAT_FEATURES})
    row = [np.nan if merged.get(n) is None else merged[n] for n in feature_names]
    return pd.DataFrame([row], columns=list(feature_names), dtype=float)
