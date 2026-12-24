"""
kido_app_core.py
================
The logic behind app.py, kept separate from the interface so it can be tested
without Streamlit. Uses the models saved by train_app_model.py.

What it can do: describe the emotion a drawing seems to express, explain that in
plain words, compare two drawings by the same child, list the themes of a child's
written words, and point out phrases an adult should read.

What it cannot do: tell what happens in a child's life or at home, or diagnose
anything. See the "How to use this responsibly" page of the app.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

import kido_features as kf
import kido_models as km
import kido_text as kt

# features a teacher or counsellor can picture, used to describe differences
DESCRIBABLE = ["col_n_hues_used", "col_hue_entropy", "col_colourfulness", "col_s_mean_ink",
               "cmp_green_bottom", "cmp_sun_yellow_top", "cmp_sky_blue_top", "cmp_dark_top",
               "cmp_ink_coverage", "col_frac_gray", "col_frac_black", "col_v_mean_all", "cmp_n_objects"]


def load_model(path: str | Path = Path(__file__).resolve().parent / "models" / "app_model.joblib") -> dict:
    return joblib.load(path)


def read_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


def features(img: np.ndarray, model: dict) -> pd.DataFrame:
    row = kf.features_from_image(img)
    return pd.DataFrame([row])[model["features"]]


def scan_check(img: np.ndarray, X: pd.DataFrame, model: dict) -> list[dict]:
    """Problems with the picture itself. 'stop' = the result should not be used at all."""
    ref, issues = model["reference"], []
    h, w = img.shape[:2]
    cov = float(X["cmp_ink_coverage"].iloc[0])
    bright = float(X["col_v_mean_all"].iloc[0])
    # Strong ink only: the normal ink detector is sensitive enough for light pencil, which also
    # makes it count the texture and shading of an empty sheet as ink. A clear colour difference
    # from the paper (delta E > 35) ignores paper texture but still finds pencil lines.
    small = cv2.resize(img, (512, max(1, int(512 * h / w))))
    strong = float(kf.ink_mask(small, delta_e=35).mean())
    if strong < 0.002 or cov < max(0.005, ref["coverage_p01"] * 0.5):
        issues.append({"level": "stop", "short": "empty or too faint", "text": "The page looks empty or the drawing is too faint to read. "
                       "Check that the whole drawing is in the picture."})
    if bright < ref["brightness_p01"]:
        issues.append({"level": "warn", "short": "dark scan", "text": "This picture is darker than almost all scans the model learned from. "
                       "In our tests a 15% darker scan changed about a quarter of the decisions, so rescan it "
                       "on a flatbed scanner or in good light if you can."})
    elif bright > ref["brightness_p99"]:
        issues.append({"level": "warn", "short": "very light scan", "text": "This picture is lighter than almost all scans the model learned "
                       "from, so colours may be washed out."})
    if float(X["col_frac_gray"].iloc[0]) > 0.9 or float(X["col_s_mean_ink"].iloc[0]) < 0.05:
        issues.append({"level": "warn", "short": "almost no colour", "text": "This drawing has almost no colour (pencil, black pen or an uncoloured "
                       "outline). The model mostly reads colour and layout, and in the drawings it learned from, "
                       "children often left colour out of their sad drawings, so drawings without colour tend to "
                       "look sad to it whatever they show. It cannot see faces or what is drawn. Look at the drawing "
                       "yourself and ask the child about it."})
    if min(h, w) < 300:
        issues.append({"level": "warn", "short": "small picture", "text": f"The picture is small ({w}x{h} pixels). A larger scan is better."})
    return issues


_DIRECTIONS = None


def directions() -> dict:
    """Direction of each feature from the paired tests of notebook 01 (training set):
    +1 = higher in a child's happy drawing, -1 = higher in the sad one, 0 = no clear difference."""
    global _DIRECTIONS
    if _DIRECTIONS is None:
        data = Path(__file__).resolve().parent / "data"
        f = data / "univariate_tests.csv"
        f = f if f.exists() else data / "univariate_tests_mock.csv"
        _DIRECTIONS = {}
        if f.exists():
            u = pd.read_csv(f)
            _DIRECTIONS = {r.feature: (int(np.sign(r.effect_rbc)) if r.p_fdr < 0.05 else 0) for r in u.itertuples()}
    return _DIRECTIONS


def explain(X: pd.DataFrame, model: dict, k: int = 4) -> dict:
    """Contributions of the logistic regression (coefficient x standardised value), in plain words.

    Many features overlap, so the regression sometimes gives a feature a weight with the
    opposite sign to its own effect (for example a little weight on 'less vivid colours'
    towards happy). Such features are only named when their direction agrees with the
    paired tests of notebook 01; the rest are added up as 'other details', together with
    texture and stroke-direction features, which are hard to picture one by one."""
    lr = model["lr"]
    z = lr.named_steps["scale"].transform(X)[0]
    coef = lr.named_steps["clf"].coef_[0]
    contrib = coef * z
    feats, dirs = model["features"], directions()
    items, other = [], 0.0
    for i, f in enumerate(feats):
        technical = f.startswith(("tex_", "edg_orient_"))
        d = dirs.get(f, 0)
        agrees = d != 0 and np.sign(coef[i]) == -d     # positive weight on sadness = higher in sad drawings
        if technical or not agrees:
            other += contrib[i]
        else:
            items.append((contrib[i], f"{km.readable(f)}: {'more' if z[i] > 0 else 'less'} than in most drawings"))
    if abs(other) > 0:
        items.append((other, "other details, such as the texture and direction of the strokes"))
    items.sort(key=lambda t: t[0])
    return {"towards_sad": [w for c, w in items[::-1][:k] if c > 0],
            "towards_happy": [w for c, w in items[:k] if c < 0]}


def verdict(p_sad: float, model: dict) -> str:
    if abs(p_sad - 0.5) < model["unsure_margin"]:
        return "not sure"
    return "looks sad" if p_sad >= 0.5 else "looks happy"


def analyse_drawing(img: np.ndarray, model: dict) -> dict:
    X = features(img, model)
    issues = scan_check(img, X, model)
    p_sad = float(model["svm"].predict_proba(X)[0, 1])
    v = "not sure" if any(i["level"] == "stop" for i in issues) else verdict(p_sad, model)
    return {"p_sad": p_sad, "verdict": v, "look_closer": p_sad >= model["screen_threshold"] and v != "not sure",
            "issues": issues, "explanation": explain(X, model), "X": X}


def compare(img_a: np.ndarray, img_b: np.ndarray, model: dict, k: int = 4) -> dict:
    """Two drawings by the same child: which one looks sadder, and what differs."""
    a, b = analyse_drawing(img_a, model), analyse_drawing(img_b, model)
    scale = model["lr"].named_steps["scale"]
    za, zb = scale.transform(a["X"])[0], scale.transform(b["X"])[0]
    feats = model["features"]
    idx = [feats.index(f) for f in DESCRIBABLE if f in feats]
    diffs = sorted(idx, key=lambda i: -abs(zb[i] - za[i]))[:k]
    changes = [f"{km.readable(feats[i])}: {'more' if zb[i] > za[i] else 'less'} in drawing B"
               for i in diffs if abs(zb[i] - za[i]) > 0.3]
    gap = b["p_sad"] - a["p_sad"]
    if any(i["level"] == "stop" for i in a["issues"] + b["issues"]):
        return {"a": a, "b": b, "which": "cannot compare: one of the pictures could not be read", "changes": []}
    if abs(gap) < 0.10:
        which = "too close to call"
    else:
        which = "B looks sadder than A" if gap > 0 else "A looks sadder than B"
    return {"a": a, "b": b, "which": which, "changes": changes}


def analyse_text(text: str, lang: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"themes": [], "concerns": [], "names": None}
    return {"themes": kt.themes(text, lang), "concerns": kt.concerns(text, lang), "names": kt.names_emotion(text, lang)}


def grade_note(grade: int | None) -> str | None:
    if grade is None:
        return None
    if grade <= 3:
        return ("Children in grades 1 to 3 have mostly not yet learned the usual visual signs of sadness "
                "(dark sky, no sun, fewer colours), so the drawing says much less for them. Their words matter more.")
    return None


def batch(files: list[tuple[str, bytes]], texts: dict[str, str], lang: str, model: dict) -> pd.DataFrame:
    """A whole class. Rows with a concern come first, then drawings that look sad."""
    rows = []
    for name, data in files:
        img = read_image(data)
        text = texts.get(name, texts.get(Path(name).stem, ""))
        t = analyse_text(text, lang)
        row = {"file": name, "child's words": text, "themes": ", ".join(t["themes"]),
               "read today": "; ".join(c["about"] for c in t["concerns"] if c["level"] == "today"),
               "worth a talk": "; ".join(c["about"] for c in t["concerns"] if c["level"] == "soon")}
        if img is None:
            row.update({"drawing": "could not read the file", "P(sad)": np.nan, "scan": "unreadable"})
        else:
            r = analyse_drawing(img, model)
            row.update({"drawing": r["verdict"], "P(sad)": round(r["p_sad"], 2),
                        "scan": "ok" if not r["issues"] else ", ".join(i["short"] for i in r["issues"])})
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["_order"] = (df["read today"] != "") * 2 + (df["worth a talk"] != "") * 1
    return df.sort_values(["_order", "P(sad)"], ascending=[False, False]).drop(columns="_order").reset_index(drop=True)
