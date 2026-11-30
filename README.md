# Water Quality Estimation: Mobile Photos + Satellite Imagery

Estimates water quality class (**Good / Moderate / Poor**) from:
1. a **mobile photo** of the water (OpenCV colour/turbidity/algae/texture features), and
2. **Sentinel-2 satellite indices** from the **Google Earth Engine** API (NDWI, NDTI turbidity, NDCI chlorophyll, red reflectance).

| File | Purpose |
|---|---|
| `image_features.py` | Photo feature extraction + plain-language visual flags |
| `satellite.py` | Earth Engine: indices around a point, 12-month time series, true-colour thumbnail |
| `train_model.py` | Builds feature table, grouped cross-validation, ablation, trains RandomForest, saves plots + model |
| `app.py` | Streamlit app (upload photo + lat/lon -> prediction, satellite context, trend) |
| `synthetic_data.py` | Fake demo dataset to test the pipeline (NOT real water) |
| `common.py` | Labels, feature names, vector builder |

## Setup
```bash
pip install -r requirements.txt
```
For satellite features: register for Earth Engine (free for non-commercial/student use), create a Google Cloud project, then run `earthengine authenticate` once.

## Quick demo (no Earth Engine needed)
```bash
python synthetic_data.py --out data/synthetic
python train_model.py --csv data/synthetic/labels.csv --use-satellite   # uses the precomputed satellite columns
streamlit run app.py
```
Open any photo in the app. Leave "Fetch satellite data" unticked to run offline.

## Using your real dataset
Create `data/my_dataset/labels.csv`:

```
image_path,label,lat,lon,date
images/adyar_01.jpg,Moderate,13.0012,80.2565,2026-10-14
images/adyar_02.jpg,Moderate,13.0012,80.2565,2026-10-14
```

- `label` must be Good, Moderate or Poor. Label from a TDS/pH/turbidity kit reading or a public source (CPCB / India-WRIS), not by eye, or the model just learns your own guesses.
- Take **several photos per site and several sites per class**. Cross-validation keeps each site in one fold.

```bash
python train_model.py --csv data/my_dataset/labels.csv --use-satellite --gee-project YOUR_GCP_PROJECT
streamlit run app.py     # tick the Earth Engine box and paste your project ID
```
Satellite lookups are cached in `satellite_cache.json` next to your CSV.

## Limitations to state in your report
- Images show **visible** proxies (colour, turbidity, algae). pH, dissolved oxygen, heavy metals and bacteria are not measurable this way.
- Sentinel-2 is 10 m resolution with cloud gaps; small ponds may have no pure water pixels.
- The synthetic demo data proves the code runs, not that the method works. Report metrics only from real, site-grouped validation.
- `train_model.py` reports a photo-only baseline next to photo + satellite, so you can show whether the satellite data genuinely helps.

## Ideas to extend
CNN transfer learning (MobileNet) on the photos, regression on measured turbidity (NTU), Sentinel-2 chlorophyll maps, a monthly pollution-trend dashboard per water body.
