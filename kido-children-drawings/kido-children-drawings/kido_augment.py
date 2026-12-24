"""
kido_augment.py
===============
Data augmentation for the KIDO project.

Two families:
1. Feature-space augmentation  - creates synthetic rows of the feature table.
   Used as `sampler` steps inside imbalanced-learn Pipelines, so they only
   ever see the TRAINING part of each cross-validation fold.
     * random oversampling (bootstrap: draw minority rows with replacement)
     * SMOTE / Borderline-SMOTE / ADASYN  (from imbalanced-learn)
     * Mixup  (convex combinations of random same-class pairs)
     * Gaussian noise jitter
2. Image-level augmentation    - transforms the drawing itself (flip, small
   rotation, brightness), then re-extracts the features.
"""

from __future__ import annotations

import cv2
import numpy as np
from imblearn import FunctionSampler


# --------------------------------------------------------------------------- #
# Feature-space augmentation
# --------------------------------------------------------------------------- #
def _n_new(y, cls, target_ratio, extra_share):
    """How many synthetic rows to create for class `cls`.
    - If classes are imbalanced: enough to reach `target_ratio` x majority size.
    - If already balanced: `extra_share` x class size (pure data enlargement)."""
    counts = np.bincount(y)
    maj = counts.max()
    if counts[cls] < maj:
        return max(0, int(target_ratio * maj) - counts[cls])
    return int(extra_share * counts[cls])


def _classes_to_augment(y):
    counts = np.bincount(y)
    if counts.min() < counts.max():
        return [int(np.argmin(counts))]           # imbalanced: minority only
    return list(range(len(counts)))               # balanced: every class


def mixup(X, y, alpha=0.4, target_ratio=1.0, extra_share=0.5, seed=0):
    """Mixup (Zhang et al., 2018) adapted to oversampling: each synthetic row is
    lam*x_i + (1-lam)*x_j with lam ~ Beta(alpha, alpha), where x_i and x_j are
    two RANDOM rows of the same class. Unlike SMOTE, the partner is not a
    nearest neighbour, so new points can fall anywhere between class members."""
    rng = np.random.default_rng(seed)
    X_new, y_new = [X], [y]
    for c in _classes_to_augment(y):
        idx = np.flatnonzero(y == c)
        n = _n_new(y, c, target_ratio, extra_share)
        if n == 0:
            continue
        a, b = rng.choice(idx, n), rng.choice(idx, n)
        lam = rng.beta(alpha, alpha, size=(n, 1))
        X_new.append(lam * X[a] + (1 - lam) * X[b]); y_new.append(np.full(n, c))
    return np.vstack(X_new), np.concatenate(y_new)


def gaussian_noise(X, y, sigma=0.1, target_ratio=1.0, extra_share=0.5, seed=0):
    """Copies of random rows with small Gaussian noise added (sigma in units of
    each feature's standard deviation; X is already standardised here)."""
    rng = np.random.default_rng(seed)
    X_new, y_new = [X], [y]
    for c in _classes_to_augment(y):
        idx = np.flatnonzero(y == c)
        n = _n_new(y, c, target_ratio, extra_share)
        if n == 0:
            continue
        src = rng.choice(idx, n)
        X_new.append(X[src] + rng.normal(0, sigma, (n, X.shape[1]))); y_new.append(np.full(n, c))
    return np.vstack(X_new), np.concatenate(y_new)


def bootstrap(X, y, target_ratio=1.0, extra_share=0.5, seed=0):
    """Bootstrap / random oversampling: draw existing rows WITH replacement.
    Adds no new information, only re-weights; a baseline for the others."""
    rng = np.random.default_rng(seed)
    X_new, y_new = [X], [y]
    for c in _classes_to_augment(y):
        idx = np.flatnonzero(y == c)
        n = _n_new(y, c, target_ratio, extra_share)
        if n == 0:
            continue
        src = rng.choice(idx, n, replace=True)
        X_new.append(X[src]); y_new.append(np.full(n, c))
    return np.vstack(X_new), np.concatenate(y_new)


def smote_family(X, y, kind="smote", extra_share=0.5, seed=0):
    """SMOTE / Borderline-SMOTE / ADASYN with the same rule as the methods above:
    imbalanced data -> oversample the minority to 1:1 ('auto');
    balanced data   -> enlarge every class by `extra_share` (SMOTE's default
    would create nothing, and ADASYN would raise an error).
    If the method can create no samples (e.g. Borderline-SMOTE finds no
    border points) the data are returned unchanged."""
    from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE
    counts = np.bincount(y)
    strategy = ("auto" if counts.min() < counts.max()
                else {c: int(n * (1 + extra_share)) for c, n in enumerate(counts)})
    cls = {"smote": SMOTE, "borderline": BorderlineSMOTE, "adasyn": ADASYN}[kind]
    try:
        return cls(sampling_strategy=strategy, random_state=seed).fit_resample(X, y)
    except (ValueError, RuntimeError):
        return X, y


def as_sampler(func, **kw):
    """Wrap one of the functions above as an imbalanced-learn sampler step."""
    return FunctionSampler(func=func, kw_args=kw, validate=False)


# --------------------------------------------------------------------------- #
# Robustness perturbations (notebook 05): how a drawing could look if it were
# scanned or photographed differently. One kind at a time, fixed strength.
# --------------------------------------------------------------------------- #
def _paper(img):
    flat = img.reshape(-1, 3)
    bright = flat.sum(1) >= np.percentile(flat.sum(1), 95)
    return tuple(int(c) for c in np.median(flat[bright], axis=0))


def perturb(img: np.ndarray, kind: str) -> np.ndarray:
    h, w = img.shape[:2]
    if kind == "rotate 5°":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 5, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_paper(img))
    if kind == "darker scan (-15 %)":
        return cv2.convertScaleAbs(img, alpha=0.85, beta=0)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    if kind == "JPEG quality 30":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "phone photo (combined)":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -3, 1.0)
        out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_paper(img))
        out = cv2.convertScaleAbs(out, alpha=0.92, beta=-8)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 50])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(kind)


PERTURBATIONS = ["rotate 5°", "darker scan (-15 %)", "blur", "JPEG quality 30", "phone photo (combined)"]


# --------------------------------------------------------------------------- #
# Image-level augmentation
# --------------------------------------------------------------------------- #
def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random, label-preserving variation of a drawing:
    * horizontal flip (50 %) - left/right has no fixed meaning in a drawing.
      A VERTICAL flip is not used: it would put the sky at the bottom.
    * rotation by -8..+8 degrees, as from a slightly crooked scan or photo
    * brightness/contrast change of +-10 %, as from a different scanner
    The paper colour fills the corners after rotation, so no black borders."""
    out = img.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    h, w = out.shape[:2]
    paper = tuple(int(c) for c in np.median(out.reshape(-1, 3)[
        out.reshape(-1, 3).sum(1) >= np.percentile(out.reshape(-1, 3).sum(1), 95)], axis=0))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), 1.0)
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
    alpha, beta = rng.uniform(0.9, 1.1), rng.uniform(-12, 12)
    return cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
