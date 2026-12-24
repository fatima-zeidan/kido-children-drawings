"""
kido_features.py
================
Shared code for the KIDO project: metadata parsing, image preprocessing and
handcrafted feature extraction for children's drawings.

Every feature here is *interpretable*: each one corresponds to something an
art therapist or psychologist could describe ("the drawing is dark", "the page
is mostly empty", "there is a lot of yellow at the top").

Contents
--------
Preprocessing -> grayscale conversion, Gaussian / median filtering, histogram
                 equalization, Sobel edges, Fourier transform
Features      -> colour, composition, edges, texture (LBP, GLCM), frequency,
                 optional HOG

Usage
-----
    from kido_features import list_images, parse_filename, extract_features
    paths = list_images("data/KIDO")
    row = extract_features(paths[0])

Author: <Partner A> & <Partner B>
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

# --------------------------------------------------------------------------- #
# 1. Files and metadata
# --------------------------------------------------------------------------- #
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Example: 101-4C-000-F-H.jpg  ->  school 101, grade 4, section C,
#                                   student 000, female, happy
FILENAME_RE = re.compile(
    r"^(?P<school>\d+)-(?P<grade>\d+)(?P<section>[A-Za-z]*)-(?P<student>\d+)"
    r"-(?P<gender>[FMfm])-(?P<emotion>[HSdhs])$"
)


def list_images(root: str | Path) -> list[Path]:
    """All image files under `root`, searched recursively, sorted."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def parse_filename(path: str | Path) -> dict:
    """Metadata encoded in a KIDO filename. Unparseable names give NaN fields
    (they are counted as missing values in notebook 01)."""
    stem = Path(path).stem.strip()
    m = FILENAME_RE.match(stem)
    if not m:
        return {"file": Path(path).name, "school": np.nan, "grade": np.nan,
                "section": np.nan, "student": np.nan, "gender": np.nan,
                "emotion": np.nan, "parse_ok": False}
    d = m.groupdict()
    grade = int(d["grade"])
    return {
        "file": Path(path).name,
        "school": d["school"],
        "grade": grade,
        "section": d["section"].upper() or np.nan,
        # unique child id = whole filename minus the emotion letter, so a child's
        # happy and sad drawing share it. (school + number alone is NOT unique:
        # a few numbers repeat within a school across grades/classes.)
        "student": stem[:stem.rfind("-")],
        "gender": d["gender"].upper(),
        "emotion": "Happiness" if d["emotion"].upper() == "H" else "Sadness",
        "parse_ok": True,
    }


def load_kido_index(dataset_dir: str | Path) -> "pd.DataFrame":
    """Index of the KIDO release.

    The release stores the same 10,860 drawings three times, once per task:
        Dataset/Images/{Education,Emotion,Gender}/{train,test}/{class}/<file>.jpg
    We use the Emotion copy as the image source and take the official
    train/test split and the authors' Primary/Secondary label from the
    folder names. Returns one row per drawing.
    """
    import pandas as pd
    root = Path(dataset_dir) / "Images"
    rows = []
    for p in list_images(root):
        rel = p.relative_to(root).parts            # (task, split, class, file)
        if len(rel) < 4:
            continue
        rows.append({"task": rel[0], "official_split": rel[1].lower(),
                     "class_folder": rel[2], "path": str(p), "file": p.name})
    idx = pd.DataFrame(rows)
    emo = idx[idx.task == "Emotion"].drop(columns=["task", "class_folder"])
    edu = (idx[idx.task == "Education"][["file", "class_folder"]]
           .rename(columns={"class_folder": "level"}))
    out = emo.merge(edu.drop_duplicates("file"), on="file", how="left")
    meta = pd.DataFrame([parse_filename(p) for p in out["path"]]).drop(columns="file")
    return pd.concat([out.reset_index(drop=True), meta], axis=1)


def load_texts(dataset_dir: str | Path) -> "pd.DataFrame":
    """Children's reflections. The CSVs have NO header row:
    id, Turkish text, English translation, label (+ an empty trailing column
    in the train file). Returns one row per drawing, keyed by `file`."""
    import pandas as pd
    frames = []
    for f in sorted((Path(dataset_dir) / "Texts" / "Emotion").glob("*.csv")):
        t = pd.read_csv(f, header=None, encoding="utf-8", dtype=str,
                        keep_default_na=False, on_bad_lines="warn")
        t = t.iloc[:, :4]
        t.columns = ["id", "text_tr", "text_en", "text_label"]
        t["text_source"] = f.stem
        frames.append(t)
    txt = pd.concat(frames, ignore_index=True)
    txt["id"] = txt["id"].str.strip()
    txt["file"] = txt["id"] + ".jpg"
    for c in ("text_tr", "text_en", "text_label"):
        txt[c] = txt[c].str.strip()
    return txt


def file_md5(path: str | Path) -> str:
    """Exact-duplicate fingerprint."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(img_bgr: np.ndarray, size: int = 8) -> str:
    """Perceptual difference hash: near-identical scans (re-saved, resized,
    slightly re-compressed) get the same or a very close hash."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):0{size * size // 4}x}"


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def near_duplicate_pairs(hashes, max_bits: int = 4, block: int = 512):
    """All index pairs (i < j) whose 64-bit dHashes differ in <= max_bits.
    Vectorised in blocks, so 10,000+ images take seconds, not hours."""
    h = np.array([int(x, 16) for x in hashes], dtype=np.uint64)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    def popcount(x):
        b = x.view(np.uint8).reshape(*x.shape, 8)
        return table[b].sum(axis=-1)
    pairs = []
    for s in range(0, len(h), block):
        d = popcount(h[s:s + block, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= max_bits)
        ii = ii + s
        keep = ii < jj
        pairs.extend(zip(ii[keep].tolist(), jj[keep].tolist()))
    return pairs


# --------------------------------------------------------------------------- #
# 2. Loading and preprocessing
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> np.ndarray | None:
    """Read an image as BGR uint8. Returns None for corrupt/unreadable files.
    np.fromfile + imdecode also handles non-ASCII (e.g. Turkish) paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if img is None or img.size == 0:
        return None
    return img


def paper_colour(img_bgr: np.ndarray) -> np.ndarray:
    """Estimate the paper colour in CIE Lab (8-bit OpenCV scale): the median
    colour of the brightest 5 % of pixels. Robust to scanners that make the
    paper grey or yellowish, and to drawings that colour most of the page."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    L = lab[:, 0]
    return np.median(lab[L >= np.percentile(L, 95)], axis=0)


def ink_mask(img_bgr: np.ndarray, delta_e: float = 14.0) -> np.ndarray:
    """True where the child drew something.

    Version 2: a pixel is ink when its colour differs from the PAPER colour by
    more than `delta_e` (Euclidean distance in Lab). This catches light pencil
    and pale crayon, which the earlier fixed saturation/brightness rule missed
    (faint drawings were wrongly treated as blank pages). Scanner noise on
    white paper stays well below the threshold."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.linalg.norm(lab - paper_colour(img_bgr), axis=-1)
    return dist > delta_e


def crop_to_drawing(img_bgr: np.ndarray, border: float = 0.02, pad: float = 0.02) -> np.ndarray:
    """Remove scanner borders, then crop to the bounding box of the ink so
    different paper margins don't change the composition features."""
    h, w = img_bgr.shape[:2]
    bh, bw = int(h * border), int(w * border)
    img = img_bgr[bh:h - bh, bw:w - bw]
    m = ink_mask(img)
    # ignore isolated specks (dust) before taking the bounding box
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 50:                      # (almost) blank page: keep as is
        return img
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    ph, pw = int((y1 - y0) * pad), int((x1 - x0) * pad)
    return img[max(0, y0 - ph):y1 + ph + 1, max(0, x0 - pw):x1 + pw + 1]


def preprocess(img_bgr: np.ndarray, size: int = 256, crop: bool = True) -> dict:
    """Standard preprocessing used before every feature family.

    Returns a dict of the intermediate images so they can also be *shown*
    in the report (figure of the processing steps)."""
    out = {"original": img_bgr}
    img = crop_to_drawing(img_bgr) if crop else img_bgr
    out["cropped"] = img
    # aspect-preserving resize onto a white square canvas
    h, w = img.shape[:2]
    scale = size / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, np.uint8)
    y0, x0 = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    out["resized"] = canvas
    # Gaussian removes scan noise; median removes salt-and-pepper specks
    out["denoised"] = cv2.medianBlur(cv2.GaussianBlur(canvas, (3, 3), 0), 3)
    # luminance I = 0.299R + 0.587G + 0.114B
    out["gray"] = cv2.cvtColor(out["denoised"], cv2.COLOR_BGR2GRAY)
    out["equalized"] = cv2.equalizeHist(out["gray"])
    return out


# --------------------------------------------------------------------------- #
# 3. Feature families
# --------------------------------------------------------------------------- #
# Hue ranges on OpenCV's 0-179 scale
HUE_BANDS = {
    "red": [(0, 8), (170, 180)], "orange": [(8, 20)], "yellow": [(20, 34)],
    "green": [(34, 85)], "blue": [(85, 130)], "purple": [(130, 170)],
}
WARM = ("red", "orange", "yellow")
COOL = ("green", "blue", "purple")


def colour_features(img_bgr: np.ndarray) -> dict:
    """Colour psychology: brightness, saturation, warm vs cool, darkness,
    colourfulness, palette diversity."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.float32)
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    ink = ink_mask(img_bgr)
    n_ink = max(int(ink.sum()), 1)
    chromatic = ink & (s > 0.25) & (v > 0.25)
    n_chr = max(int(chromatic.sum()), 1)

    f = {}
    f["col_v_mean_all"] = float(v.mean())                 # overall page brightness
    f["col_v_mean_ink"] = float(v[ink].mean()) if ink.any() else 1.0
    f["col_v_std_ink"] = float(v[ink].std()) if ink.any() else 0.0
    f["col_s_mean_ink"] = float(s[ink].mean()) if ink.any() else 0.0
    f["col_s_std_ink"] = float(s[ink].std()) if ink.any() else 0.0
    # circular hue mean/spread for coloured pixels (hue is an angle)
    if chromatic.any():
        ang = h[chromatic] * (2 * np.pi / 180.0)
        C, S = np.cos(ang).mean(), np.sin(ang).mean()
        f["col_hue_circ_mean"] = float((np.arctan2(S, C) % (2 * np.pi)) * 180 / (2 * np.pi))
        f["col_hue_circ_spread"] = float(1 - np.hypot(C, S))
    else:
        f["col_hue_circ_mean"], f["col_hue_circ_spread"] = 0.0, 0.0

    for name, ranges in HUE_BANDS.items():
        band = np.zeros_like(chromatic)
        for lo, hi in ranges:
            band |= (h >= lo) & (h < hi)
        f[f"col_frac_{name}"] = float((band & chromatic).sum() / n_ink)

    # achromatic ink: black, gray, brown (dark low-saturation orange)
    f["col_frac_black"] = float((ink & (v < 0.25)).sum() / n_ink)
    f["col_frac_gray"] = float((ink & (s < 0.25) & (v >= 0.25)).sum() / n_ink)
    brown = ink & (h >= 5) & (h < 25) & (s > 0.3) & (v >= 0.2) & (v < 0.6)
    f["col_frac_brown"] = float(brown.sum() / n_ink)

    warm = sum(f[f"col_frac_{c}"] for c in WARM)
    cool = sum(f[f"col_frac_{c}"] for c in COOL)
    f["col_warm_cool_ratio"] = float((warm + 1e-3) / (cool + 1e-3))
    f["col_chromatic_frac"] = float(chromatic.sum() / n_ink)

    # Hasler & Suesstrunk (2003) colourfulness metric
    b, g, r = [c.astype(np.float32) for c in cv2.split(img_bgr)]
    rg, yb = r - g, 0.5 * (r + g) - b
    f["col_colourfulness"] = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))

    # palette diversity: entropy of a 12-bin hue histogram + number of hues used
    hist, _ = np.histogram(h[chromatic], bins=12, range=(0, 180))
    p = hist / n_chr
    f["col_hue_entropy"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    f["col_n_hues_used"] = int((p > 0.03).sum())
    return f


def composition_features(img_bgr: np.ndarray) -> dict:
    """Layout of the page: how much is used, where the weight sits,
    symmetry, sky/sun/ground regions."""
    hh, ww = img_bgr.shape[:2]
    ink = ink_mask(img_bgr)
    f = {"cmp_ink_coverage": float(ink.mean())}
    ys, xs = np.nonzero(ink)
    if len(xs):
        f["cmp_centroid_x"] = float(xs.mean() / ww)
        f["cmp_centroid_y"] = float(ys.mean() / hh)
        f["cmp_spread_x"] = float(xs.std() / ww)
        f["cmp_spread_y"] = float(ys.std() / hh)
    else:
        f.update(cmp_centroid_x=0.5, cmp_centroid_y=0.5, cmp_spread_x=0.0, cmp_spread_y=0.0)
    # coverage on a 3x3 grid (rule of thirds)
    for i, rname in enumerate(("top", "mid", "bot")):
        for j, cname in enumerate(("left", "centre", "right")):
            cell = ink[i * hh // 3:(i + 1) * hh // 3, j * ww // 3:(j + 1) * ww // 3]
            f[f"cmp_cov_{rname}_{cname}"] = float(cell.mean())
    # symmetry: overlap of the ink mask with its mirror image (IoU)
    def iou(a, b):
        u = (a | b).sum()
        return float((a & b).sum() / u) if u else 1.0
    f["cmp_symmetry_lr"] = iou(ink, ink[:, ::-1])
    f["cmp_symmetry_tb"] = iou(ink, ink[::-1, :])

    # sky / sun / ground proxies
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    top, bottom = slice(0, hh // 4), slice(3 * hh // 4, hh)
    blue = (h >= 85) & (h < 130) & (s > 0.25)
    yellow = (h >= 18) & (h < 34) & (s > 0.35) & (v > 0.5)
    green = (h >= 34) & (h < 85) & (s > 0.25)
    dark = v < 0.3
    f["cmp_sky_blue_top"] = float(blue[top].mean())
    f["cmp_sun_yellow_top"] = float(yellow[top].mean())
    f["cmp_green_bottom"] = float(green[bottom].mean())
    f["cmp_dark_top"] = float(dark[top].mean())
    # largest yellow blob in the top half: is there a "sun"?
    yb = yellow[: hh // 2].astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(yb, 8)
    f["cmp_sun_blob_area"] = float(stats[1:, cv2.CC_STAT_AREA].max() / (hh * ww)) if n > 1 else 0.0

    # objects: connected ink components (how many separate things were drawn)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    big = areas[areas > 0.0005 * hh * ww]
    f["cmp_n_objects"] = int(len(big))
    f["cmp_largest_object"] = float(areas.max() / (hh * ww))
    f["cmp_mean_object"] = float(big.mean() / (hh * ww)) if len(big) else 0.0
    return f


def edge_features(gray: np.ndarray) -> dict:
    """Stroke energy and direction from Sobel and Canny."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    f = {"edg_sobel_mean": float(mag.mean()), "edg_sobel_std": float(mag.std())}
    edges = cv2.Canny(gray, 50, 150)
    f["edg_canny_density"] = float((edges > 0).mean())
    # orientation histogram of strong edges (8 bins, 0-180 degrees)
    strong = mag > np.percentile(mag, 90)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180)[strong]
    hist, _ = np.histogram(ang, bins=8, range=(0, 180))
    hist = hist / max(hist.sum(), 1)
    for i, val in enumerate(hist):
        f[f"edg_orient_{i * 22.5:.0f}"] = float(val)
    # pressure proxy: mean darkness of stroke pixels
    f["edg_stroke_darkness"] = float(1 - gray[edges > 0].mean() / 255.0) if (edges > 0).any() else 0.0
    return f


def texture_features(gray: np.ndarray) -> dict:
    """Local Binary Patterns + Gray-Level Co-occurrence Matrix."""
    f = {}
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")   # values 0..9
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10))
    hist = hist / hist.sum()
    for i, val in enumerate(hist):
        f[f"tex_lbp_{i}"] = float(val)
    q = (gray // 8).astype(np.uint8)                                # 32 grey levels
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop)                              # shape (dist, angle)
        f[f"tex_glcm_{prop}_d1"] = float(vals[0].mean())
        f[f"tex_glcm_{prop}_d3"] = float(vals[1].mean())
    return f


def frequency_features(gray: np.ndarray) -> dict:
    """Fourier spectrum energy in low / mid / high radial bands:
    smooth colouring = low frequencies; scribbles, rain, hatching = high."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32) - gray.mean()))
    P = np.abs(F) ** 2
    hh, ww = gray.shape
    yy, xx = np.ogrid[:hh, :ww]
    r = np.hypot(yy - hh / 2, xx - ww / 2) / (min(hh, ww) / 2)
    total = P.sum() + 1e-9
    f = {
        "frq_low": float(P[r < 0.1].sum() / total),
        "frq_mid": float(P[(r >= 0.1) & (r < 0.4)].sum() / total),
        "frq_high": float(P[r >= 0.4].sum() / total),
        "frq_centroid": float((P * r).sum() / total),
    }
    return f


def hog_vector(gray: np.ndarray, size: int = 64) -> np.ndarray:
    """Optional HOG block (324 values at 64x64) for the feature-selection
    and dimensionality-reduction experiments. Kept separate from the
    interpretable table because single HOG cells are not interpretable."""
    g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


# --------------------------------------------------------------------------- #
# 4. One call per image
# --------------------------------------------------------------------------- #
def extract_features(path: str | Path, size: int = 256, with_hog: bool = False) -> dict:
    """Metadata + quality info + all interpretable features for one file.
    Never raises: a failed image returns a row with `readable=False`."""
    row = parse_filename(path)
    img = load_image(path)
    row["readable"] = img is not None
    if img is None:
        return row
    row["orig_h"], row["orig_w"] = img.shape[:2]
    row["md5"] = file_md5(path)
    row["dhash"] = dhash(img)
    row.update(features_from_image(img, size=size, with_hog=with_hog))
    return row


def features_from_image(img: np.ndarray, size: int = 256, with_hog: bool = False) -> dict:
    """All interpretable features for an image already in memory (BGR).
    Used directly by image-level augmentation (notebook 03)."""
    row = {}
    steps = preprocess(img, size=size)
    rgb_like = steps["denoised"]
    row.update(colour_features(rgb_like))
    row.update(composition_features(rgb_like))
    row.update(edge_features(steps["gray"]))
    row.update(texture_features(steps["gray"]))
    row.update(frequency_features(steps["gray"]))
    if with_hog:
        for i, val in enumerate(hog_vector(steps["gray"])):
            row[f"hog_{i:03d}"] = float(val)
    return row


FEATURE_PREFIXES = ("col_", "cmp_", "edg_", "tex_", "frq_")
FAMILY_NAMES = {"col_": "Colour", "cmp_": "Composition", "edg_": "Edges",
                "tex_": "Texture", "frq_": "Frequency", "hog_": "HOG"}


def feature_columns(columns, include_hog: bool = False) -> list[str]:
    prefixes = FEATURE_PREFIXES + (("hog_",) if include_hog else ())
    return [c for c in columns if c.startswith(prefixes)]


def build_feature_table(paths, n_jobs: int = -1, with_hog: bool = False, verbose: int = 5):
    """Extract features for many images in parallel and return a DataFrame."""
    import pandas as pd
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(extract_features)(p, with_hog=with_hog) for p in paths)
    df = pd.DataFrame(rows)
    df.insert(0, "path", [str(p) for p in paths])
    return df
