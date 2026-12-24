"""
kido_models.py
==============
Model definitions shared by notebooks 04 and 05, so a tuned model is rebuilt
exactly the same way everywhere, plus plain-language names for the features
(used in explanation cards).
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42

BASE_MODELS = {
    "Dummy (stratified)": lambda: DummyClassifier(strategy="stratified", random_state=SEED),
    "Logistic regression": lambda: LogisticRegression(max_iter=5000, solver="saga"),
    "k-NN": lambda: KNeighborsClassifier(),
    "Decision tree": lambda: DecisionTreeClassifier(random_state=SEED),
    "Random forest": lambda: RandomForestClassifier(n_jobs=-1, random_state=SEED),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
    "SVM (RBF)": lambda: SVC(kernel="rbf", random_state=SEED),
    "MLP": lambda: MLPClassifier(max_iter=400, early_stopping=True, random_state=SEED),
}


def make_scaler(transformation: str):
    return PowerTransformer() if transformation.startswith("Yeo") else StandardScaler()


def _clean(params: dict) -> dict:
    """JSON stores tuples as lists (e.g. MLP hidden_layer_sizes) -> convert back."""
    out = {}
    for k, v in params.items():
        if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
            v = tuple(int(x) for x in v.strip("()").split(",") if x.strip())
        if isinstance(v, list):
            v = tuple(v)
        out[k] = v
    return out


def build(name: str, tuned: dict, transformation: str, **override):
    """Pipeline(transformation -> classifier) with the tuned hyperparameters."""
    p = Pipeline([("scale", make_scaler(transformation)), ("clf", BASE_MODELS[name]())])
    p.set_params(**_clean(tuned.get(name, {}).get("params", {})))
    if override:
        p.set_params(**override)
    return p


def load_tuning(data_dir: Path, sfx: str = ""):
    return json.loads((Path(data_dir) / f"tuning_results{sfx}.json").read_text())


# --------------------------------------------------------------------------- #
# Plain-language feature names
# --------------------------------------------------------------------------- #
READABLE = {
    "col_v_mean_all": "overall page brightness", "col_v_mean_ink": "brightness of the drawn parts",
    "col_v_std_ink": "variation in brightness", "col_s_mean_ink": "colour saturation (vividness)",
    "col_s_std_ink": "variation in saturation", "col_hue_circ_mean": "average hue",
    "col_hue_circ_spread": "spread of hues", "col_frac_red": "share of red", "col_frac_orange": "share of orange",
    "col_frac_yellow": "share of yellow", "col_frac_green": "share of green", "col_frac_blue": "share of blue",
    "col_frac_purple": "share of purple", "col_frac_black": "share of black", "col_frac_gray": "share of grey / pencil",
    "col_frac_brown": "share of brown", "col_warm_cool_ratio": "warm vs cool colours",
    "col_chromatic_frac": "share of coloured (not grey) strokes", "col_colourfulness": "colourfulness",
    "col_hue_entropy": "variety of colours", "col_n_hues_used": "number of colours used",
    "cmp_ink_coverage": "share of the page drawn on", "cmp_centroid_x": "left-right position of the drawing",
    "cmp_centroid_y": "top-bottom position of the drawing", "cmp_spread_x": "horizontal spread",
    "cmp_spread_y": "vertical spread", "cmp_symmetry_lr": "left-right symmetry", "cmp_symmetry_tb": "top-bottom symmetry",
    "cmp_sky_blue_top": "blue sky at the top", "cmp_sun_yellow_top": "yellow (sun) at the top",
    "cmp_green_bottom": "green ground at the bottom", "cmp_dark_top": "dark top of the page",
    "cmp_sun_blob_area": "size of a sun", "cmp_n_objects": "number of separate objects",
    "cmp_largest_object": "size of the largest object", "cmp_mean_object": "average object size",
    "edg_sobel_mean": "amount of strokes / edges", "edg_sobel_std": "contrast of strokes",
    "edg_canny_density": "density of lines", "edg_stroke_darkness": "stroke pressure (darkness of lines)",
    "frq_low": "large smooth areas", "frq_mid": "medium detail", "frq_high": "fine detail (hatching, rain, scribbles)",
    "frq_centroid": "overall level of detail",
}


def readable(feature: str) -> str:
    if feature in READABLE:
        return READABLE[feature]
    if feature.startswith("cmp_cov_"):
        return "drawing in the " + feature[8:].replace("_", "-") + " of the page"
    if feature.startswith("edg_orient_"):
        return f"strokes at {feature[11:]} degrees"
    if feature.startswith("tex_lbp_"):
        return f"texture pattern {feature[8:]}"
    if feature.startswith("tex_glcm_"):
        prop, d = feature[9:].rsplit("_", 1)
        return f"texture {prop} ({d})"
    return feature
