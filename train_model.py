"""Train the water-quality classifier from a labelled CSV of photos + locations.

CSV columns:
    image_path  path to the photo (relative to the CSV's folder)
    label       Good | Moderate | Poor
    lat, lon    where the photo was taken (needed for satellite features and grouped CV)
    date        optional YYYY-MM-DD capture date (satellite composite looks back 30 days from it)
    ndwi, ndti, ndci, red   optional precomputed satellite features; if absent and
                            --use-satellite is set, they are fetched from Earth Engine

Examples:
    python train_model.py --csv data/synthetic/labels.csv
    python train_model.py --csv data/my_dataset/labels.csv --use-satellite --gee-project my-gcp-project
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from common import LABELS, SAT_FEATURES
from image_features import IMAGE_FEATURES, extract_features, load_image


def satellite_for_row(row, cache, cache_file, project):
    """Fetch (and cache on disk) satellite features for one row."""
    date = str(row["date"])[:10] if "date" in row and pd.notna(row.get("date")) else None
    key = f"{row['lat']:.5f}|{row['lon']:.5f}|{date}"
    if key not in cache:
        from satellite import get_satellite_features, init_ee
        if not cache.get("_initialised"):
            init_ee(project)
            cache["_initialised"] = True
        cache[key] = get_satellite_features(row["lat"], row["lon"], date=date)
        cache_file.write_text(json.dumps({k: v for k, v in cache.items() if k != "_initialised"}))
    return cache[key] or {}


def build_table(df, base_dir, use_satellite, cache_file, project):
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    have_cols = all(c in df.columns for c in SAT_FEATURES)
    rows = []
    for _, r in df.iterrows():
        feats = extract_features(load_image(base_dir / r["image_path"]))
        if use_satellite:
            if have_cols:
                sat = {c: r[c] for c in SAT_FEATURES}
            else:
                sat = satellite_for_row(r, cache, cache_file, project)
            for c in SAT_FEATURES:
                feats[c] = sat.get(c, np.nan)
        rows.append(feats)
    return pd.DataFrame(rows)


def make_pipeline(seed):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=-1,
                                       class_weight="balanced_subsample", random_state=seed)),
    ])


def cv_evaluate(X, y, groups, seed):
    """Out-of-fold predictions with all photos from one site kept in the same fold.

    Grouping by location matters: random splits would put near-identical photos
    of the same pond in both train and test and inflate accuracy.
    """
    n_splits = min(5, len(set(groups)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(make_pipeline(seed), X, y, cv=cv, groups=groups)
    return pred, f1_score(y, pred, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--use-satellite", action="store_true")
    ap.add_argument("--gee-project", default=None)
    ap.add_argument("--model-out", default="models/water_model.joblib")
    ap.add_argument("--plots-dir", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path)
    y = df["label"].map({l: i for i, l in enumerate(LABELS)})
    if y.isna().any():
        raise SystemExit(f"Labels must be one of {LABELS}")
    y = y.astype(int).to_numpy()

    if {"lat", "lon"} <= set(df.columns):
        groups = (df["lat"].round(4).astype(str) + "_" + df["lon"].round(4).astype(str)).to_numpy()
    else:
        groups = np.arange(len(df))

    print(f"Extracting features from {len(df)} photos ...")
    X = build_table(df, csv_path.parent, args.use_satellite,
                    csv_path.parent / "satellite_cache.json", args.gee_project)

    # --- evaluation (and an ablation: do satellite features actually help?) ---
    pred, f1_all = cv_evaluate(X, y, groups, args.seed)
    print(f"\nGrouped CV macro-F1 ({'photo + satellite' if args.use_satellite else 'photo only'}): {f1_all:.3f}")
    if args.use_satellite:
        _, f1_img = cv_evaluate(X[IMAGE_FEATURES], y, groups, args.seed)
        print(f"Grouped CV macro-F1 (photo only baseline):            {f1_img:.3f}")
    print("\n" + classification_report(y, pred, target_names=LABELS, digits=3))

    plots = Path(args.plots_dir)
    plots.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=LABELS, ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (out-of-fold)")
    fig.tight_layout()
    fig.savefig(plots / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- final model on all data ---
    pipe = make_pipeline(args.seed).fit(X, y)
    clf = pipe.named_steps["clf"]
    kept = [c for c in X.columns if not X[c].isna().all()]  # imputer drops all-NaN columns
    imp = pd.Series(clf.feature_importances_, index=kept).sort_values()
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.tail(15).plot.barh(ax=ax)
    ax.set_title("Top feature importances")
    fig.tight_layout()
    fig.savefig(plots / "feature_importance.png", dpi=150)
    plt.close(fig)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "feature_names": list(X.columns), "labels": LABELS,
                 "use_satellite": args.use_satellite, "cv_macro_f1": float(f1_all)}, args.model_out)
    print(f"Saved model to {args.model_out} and plots to {plots}/")


if __name__ == "__main__":
    main()
