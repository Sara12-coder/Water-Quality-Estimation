"""Generate a SYNTHETIC demo dataset so you can test the whole pipeline immediately.

The images are procedurally generated colour textures, not real water photos, so
accuracy on this data means nothing scientifically. Replace it with your own
photos (see README for the CSV format) before drawing any conclusions.

    python synthetic_data.py --out data/synthetic
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import LABELS

# Typical colour (RGB), texture noise and foam probability per class, plus
# approximate Sentinel-2 index values (ndwi, ndti, ndci, red).
STYLE = {
    "Good":     dict(rgb=(70, 115, 150), noise=6,  foam=0.0,  sat=(0.45, -0.12, -0.10, 0.03)),
    "Moderate": dict(rgb=(115, 115, 75), noise=11, foam=0.15, sat=(0.30, 0.00, -0.02, 0.06)),
    "Poor":     dict(rgb=(75, 110, 45),  noise=16, foam=0.60, sat=(0.20, 0.07, 0.07, 0.09)),
}


def make_image(rng, rgb, noise, foam_prob, size=160):
    base = np.ones((size, size, 3), np.float32) * np.array(rgb, np.float32)
    low = rng.normal(0, 1, (size // 16, size // 16)).astype(np.float32)
    low = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    base += low[..., None] * noise * 1.5
    base += rng.normal(0, noise, (size, size, 3))

    if rng.random() < foam_prob:
        foam = np.zeros((size, size), np.uint8)
        for _ in range(int(rng.integers(3, 9))):
            c = (int(rng.integers(0, size)), int(rng.integers(0, size)))
            cv2.circle(foam, c, int(rng.integers(4, 14)), 255, -1)
        a = cv2.GaussianBlur(foam, (7, 7), 0).astype(np.float32)[..., None] / 255 * 0.8
        base = base * (1 - a) + 255 * a

    if rng.random() < 0.3:  # sun glare spot
        glare = np.zeros((size, size), np.uint8)
        cv2.circle(glare, (int(rng.integers(0, size)), int(rng.integers(0, size))),
                   int(rng.integers(8, 20)), 255, -1)
        a = cv2.GaussianBlur(glare, (9, 9), 0).astype(np.float32)[..., None] / 255
        base = base * (1 - a) + 255 * a

    img = np.clip(base, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--sites-per-class", type=int, default=6)
    ap.add_argument("--per-site", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows = []
    for label in LABELS:
        st = STYLE[label]
        for s in range(args.sites_per_class):
            site_id = f"{label[:1]}{s:02d}"
            lat = 12.90 + rng.random() * 0.30
            lon = 80.10 + rng.random() * 0.20
            site_rgb = np.clip(np.array(st["rgb"]) + rng.normal(0, 18, 3), 0, 255)  # per-site variation
            site_sat = np.array(st["sat"]) + rng.normal(0, [0.06, 0.03, 0.04, 0.015])
            for k in range(args.per_site):
                img = make_image(rng, tuple(site_rgb), st["noise"], st["foam"])
                rel = f"images/{site_id}_{k:02d}.png"
                cv2.imwrite(str(out / rel), img)
                sat = site_sat + rng.normal(0, [0.02, 0.01, 0.015, 0.005])
                date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)))
                rows.append(dict(image_path=rel, lat=round(lat, 5), lon=round(lon, 5),
                                 date=date.strftime("%Y-%m-%d"), label=label, site_id=site_id,
                                 ndwi=sat[0], ndti=sat[1], ndci=sat[2], red=sat[3]))

    pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
    print(f"Wrote {len(rows)} synthetic samples to {out / 'labels.csv'}")


if __name__ == "__main__":
    main()
