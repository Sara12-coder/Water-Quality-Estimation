"""Sentinel-2 water indices via the Google Earth Engine (GEE) Python API.

Plain Google Earth screenshots have no spectral bands, so we use Earth Engine's
Sentinel-2 surface-reflectance collection, which is what the "Google Earth" side
of this project needs for quantitative analysis.

One-time setup:
    pip install earthengine-api
    earthengine authenticate          # sign in with a Google account registered for Earth Engine
    # then pass your Google Cloud project ID as `project=` (or set it in the app sidebar)
"""
from datetime import datetime, timezone

import pandas as pd

from common import SAT_FEATURES

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"


def _ee():
    import ee  # imported lazily so the rest of the project works without earthengine-api
    return ee


def init_ee(project=None, authenticate_if_needed=True):
    """Initialise Earth Engine. Returns the `ee` module."""
    ee = _ee()
    try:
        ee.Initialize(project=project)
    except Exception:
        if not authenticate_if_needed:
            raise
        ee.Authenticate()
        ee.Initialize(project=project)
    return ee


# ----------------------------------------------------------------------------
# Image-level helpers (run server-side on Google's infrastructure)
# ----------------------------------------------------------------------------
def _prep(img):
    """Mask clouds/shadows/snow using the SCL band and scale reflectance to 0-1."""
    scl = img.select("SCL")
    bad = scl.eq(1).Or(scl.eq(3)).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    refl = img.select(["B2", "B3", "B4", "B5", "B8"]).divide(10000)
    return refl.updateMask(bad.Not()).copyProperties(img, ["system:time_start"])


def _water_indices(refl):
    """Compute indices and keep only water pixels (NDWI > 0)."""
    ndwi = refl.normalizedDifference(["B3", "B8"]).rename("ndwi")
    ndti = refl.normalizedDifference(["B4", "B3"]).rename("ndti")
    ndci = refl.normalizedDifference(["B5", "B4"]).rename("ndci")
    red = refl.select("B4").rename("red")
    stack = ndwi.addBands([ndti, ndci, red])
    return stack.updateMask(ndwi.gt(0))


def _reduce(stack, region, scale=10):
    ee = _ee()
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)
    return stack.reduceRegion(reducer=reducer, geometry=region, scale=scale,
                              maxPixels=1e8, bestEffort=True)


def _collection(region, start, end, max_cloud):
    ee = _ee()
    return (ee.ImageCollection(S2_COLLECTION)
            .filterBounds(region)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud)))


def _today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def get_satellite_features(lat, lon, date=None, buffer_m=250, window_days=30, max_cloud=40):
    """Median-composite Sentinel-2 water indices around a point.

    Looks back `window_days` from `date` (default: today). Returns a dict with
    SAT_FEATURES plus `water_pixels` and `n_scenes`, or None if there is no
    usable cloud-free water signal.
    """
    ee = _ee()
    region = ee.Geometry.Point([lon, lat]).buffer(buffer_m)
    end = ee.Date(str(date)[:10] if date else _today())
    start = end.advance(-window_days, "day")
    col = _collection(region, start, end.advance(1, "day"), max_cloud)

    n_scenes = col.size().getInfo()
    if n_scenes == 0:
        return None

    composite = col.map(_prep).median()
    stats = _reduce(_water_indices(composite), region).getInfo()

    count = stats.get("ndwi_count") or 0
    if count == 0:
        return None  # no water pixels (point on land, or everything masked)

    out = {k: stats.get(f"{k}_mean") for k in SAT_FEATURES}
    out["water_pixels"] = int(count)
    out["n_scenes"] = int(n_scenes)
    return out


def get_time_series(lat, lon, start, end, buffer_m=250, max_cloud=40):
    """Per-scene water indices between two dates (YYYY-MM-DD) as a DataFrame indexed by date."""
    ee = _ee()
    region = ee.Geometry.Point([lon, lat]).buffer(buffer_m)
    col = _collection(region, start, end, max_cloud)

    def per_image(img):
        stats = _reduce(_water_indices(_prep(img)), region)
        return ee.Feature(None, stats.set("date", img.date().format("YYYY-MM-dd")))

    features = ee.FeatureCollection(col.map(per_image)).getInfo()["features"]
    df = pd.DataFrame([f["properties"] for f in features])
    if df.empty or "ndwi_count" not in df:
        return pd.DataFrame(columns=SAT_FEATURES)

    df = df[df["ndwi_count"].fillna(0) > 0]
    df = df.rename(columns={f"{k}_mean": k for k in SAT_FEATURES})
    df["date"] = pd.to_datetime(df["date"])
    return df.groupby("date")[SAT_FEATURES].mean().sort_index()


def get_true_color_url(lat, lon, half_size_m=1000, date=None, window_days=60, max_cloud=30):
    """URL of a true-colour Sentinel-2 thumbnail (PNG) centred on the point, or None."""
    ee = _ee()
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(half_size_m).bounds()
    end = ee.Date(str(date)[:10] if date else _today())
    col = _collection(region, end.advance(-window_days, "day"), end.advance(1, "day"), max_cloud)
    if col.size().getInfo() == 0:
        return None
    comp = col.map(_prep).median()
    return comp.select(["B4", "B3", "B2"]).getThumbURL(
        {"region": region, "dimensions": 512, "min": 0.0, "max": 0.3, "format": "png"})
