"""Feature extraction from a mobile-captured water photo (OpenCV + NumPy)."""
import cv2
import numpy as np

IMAGE_FEATURES = [
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
    "mean_h", "mean_s", "mean_v", "std_v",
    "green_ratio", "exg", "brown_frac", "green_frac", "dark_frac",
    "lap_var", "edge_density", "glare_frac",
]


def load_image(source):
    """Load an image from a file path or raw bytes (e.g. a Streamlit upload)."""
    if isinstance(source, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def _resize(img, max_side=512):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def extract_features(img_bgr):
    """Colour, turbidity, algae and texture features of a water photo.

    Sun glare (very bright, unsaturated pixels) is excluded from colour statistics
    because reflections say nothing about the water itself.
    """
    img = _resize(img_bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = [c.astype(np.float32) for c in cv2.split(hsv)]

    glare = (v > 235) & (s < 40)
    valid = ~glare
    if valid.mean() < 0.05:  # almost everything is glare: fall back to all pixels
        valid = np.ones_like(valid)
    n = float(valid.sum())

    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    total = r + g + b + 1e-6

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    edges = cv2.Canny(gray, 80, 160) > 0

    # OpenCV hue range is 0-180: brown/tan ~ 8-25, green ~ 35-85
    brown = (h >= 8) & (h <= 25) & (s > 60) & valid
    green = (h >= 35) & (h <= 85) & (s > 50) & valid

    return {
        "mean_r": float(r[valid].mean()), "mean_g": float(g[valid].mean()), "mean_b": float(b[valid].mean()),
        "std_r": float(r[valid].std()), "std_g": float(g[valid].std()), "std_b": float(b[valid].std()),
        "mean_h": float(h[valid].mean()), "mean_s": float(s[valid].mean()),
        "mean_v": float(v[valid].mean()), "std_v": float(v[valid].std()),
        "green_ratio": float((g[valid] / total[valid]).mean()),
        "exg": float(((2 * g - r - b) / total)[valid].mean()),   # excess-green: algae proxy
        "brown_frac": float(brown.sum() / n),                      # sediment / muddy proxy
        "green_frac": float(green.sum() / n),
        "dark_frac": float(((v < 50) & valid).sum() / n),
        "lap_var": float(lap[valid].var()),                        # surface texture: foam/scum/debris
        "edge_density": float(edges[valid].mean()),
        "glare_frac": float(glare.mean()),
    }


def visual_flags(f):
    """Plain-language observations from simple heuristic thresholds (not a diagnosis)."""
    flags = []
    if f["green_frac"] > 0.25 or f["exg"] > 0.08:
        flags.append("Strong green tint: possible algae / phytoplankton.")
    if f["brown_frac"] > 0.30:
        flags.append("Brown/tan colour: possible suspended sediment (turbid water).")
    if f["dark_frac"] > 0.40:
        flags.append("Very dark water: could be organic load, or just shadow. Retake in better light.")
    if f["lap_var"] > 150 or f["edge_density"] > 0.15:
        flags.append("High surface texture: possible foam, scum or floating debris.")
    if f["glare_frac"] > 0.15:
        flags.append("Heavy glare in the photo: retake from a different angle for reliable results.")
    if not flags:
        flags.append("No strong visual warning signs detected.")
    return flags
