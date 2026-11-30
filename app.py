"""Streamlit app: upload a water photo + location -> quality estimate with satellite context.

Run:  streamlit run app.py
"""
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from common import LABELS, SAT_FEATURES, build_vector
from image_features import extract_features, load_image, visual_flags

st.set_page_config(page_title="Water Quality Estimator", page_icon="💧", layout="wide")
st.title("💧 Water Quality Estimator")
st.caption("Mobile photo + Sentinel-2 satellite indices (Google Earth Engine). "
           "Estimates *visible* indicators only. It does not replace lab testing.")

# ---------------- sidebar ----------------
model_path = st.sidebar.text_input("Model file", "models/water_model.joblib")
use_gee = st.sidebar.checkbox("Fetch satellite data from Google Earth Engine", value=False)
gee_project = st.sidebar.text_input("GEE Cloud project ID", help="Run `earthengine authenticate` once first.")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_resource
def init_gee(project):
    from satellite import init_ee
    init_ee(project or None, authenticate_if_needed=False)
    return True


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_sat(lat, lon, project):
    from satellite import get_satellite_features
    init_gee(project)
    return get_satellite_features(lat, lon)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_thumb(lat, lon, project):
    from satellite import get_true_color_url
    init_gee(project)
    return get_true_color_url(lat, lon)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_series(lat, lon, project):
    from satellite import get_time_series
    init_gee(project)
    end = date.today()
    return get_time_series(lat, lon, str(end - timedelta(days=365)), str(end))


if not Path(model_path).exists():
    st.warning("No trained model found. Run `python synthetic_data.py` then `python train_model.py "
               "--csv data/synthetic/labels.csv` (or train on your own dataset) first.")
    st.stop()
bundle = load_model(model_path)

# ---------------- inputs ----------------
left, right = st.columns([1, 1])
with left:
    upload = st.file_uploader("Water photo (taken from the shore, avoid direct glare)", type=["jpg", "jpeg", "png"])
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude", value=12.9373, format="%.5f")
    lon = c2.number_input("Longitude", value=80.2161, format="%.5f")
    go = st.button("Analyze", type="primary", disabled=upload is None)

with right:
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=13)

if not (go and upload):
    st.stop()

# ---------------- photo analysis ----------------
img = load_image(upload.getvalue())
feats = extract_features(img)

# ---------------- satellite analysis ----------------
sat, thumb, series = None, None, None
if use_gee:
    try:
        with st.spinner("Querying Sentinel-2 via Earth Engine ..."):
            sat = fetch_sat(lat, lon, gee_project)
            thumb = fetch_thumb(lat, lon, gee_project)
            series = fetch_series(lat, lon, gee_project)
    except Exception as e:
        st.error(f"Earth Engine failed: {e}. Check authentication/project ID. Continuing with the photo only.")

# ---------------- prediction ----------------
x = build_vector(bundle["feature_names"], feats, sat)
pipe = bundle["pipeline"]
proba = pipe.predict_proba(x)[0]
pred = int(pipe.classes_[proba.argmax()])

st.subheader(f"Estimated quality: {LABELS[pred]}  ({proba.max():.0%} confidence)")
if bundle["use_satellite"] and sat is None:
    st.info("This model was trained with satellite features but none were available, so missing values "
            "were filled with training medians. Enable Earth Engine for a better estimate.")
st.bar_chart(pd.Series({LABELS[int(c)]: p for c, p in zip(pipe.classes_, proba)}, name="probability"))

a, b = st.columns(2)
with a:
    st.image(upload, caption="Uploaded photo", use_container_width=True)
    st.markdown("**Visual observations** (heuristic)")
    for flag in visual_flags(feats):
        st.write("• " + flag)
with b:
    if thumb:
        st.image(thumb, caption="Sentinel-2 true colour (~2 km)", use_container_width=True)
    if sat:
        st.markdown("**Satellite indices** (water pixels within 250 m, last 30 days)")
        m = st.columns(4)
        m[0].metric("NDWI (water)", f"{sat['ndwi']:.2f}")
        m[1].metric("NDTI (turbidity)", f"{sat['ndti']:.2f}")
        m[2].metric("NDCI (chlorophyll)", f"{sat['ndci']:.2f}")
        m[3].metric("Red reflectance", f"{sat['red']:.3f}")
        st.caption(f"{sat['water_pixels']} water pixels from {sat['n_scenes']} cloud-filtered scenes.")
    elif use_gee:
        st.info("No cloud-free water pixels found near this point in the last 30 days.")

if series is not None and not series.empty:
    st.markdown("**Satellite trend, last 12 months**")
    st.line_chart(series[["ndti", "ndci"]])

with st.expander("Raw photo features"):
    st.dataframe(pd.Series(feats, name="value").to_frame())
