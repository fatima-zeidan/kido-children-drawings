"""
Generate a small MOCK dataset with the same layout as the real KIDO release,
so the notebooks can be tested without the real data. Not for analysis.

    Dataset/Images/{Education,Emotion,Gender}/{train,test}/{class}/<file>.jpg
    Dataset/Texts/{Education,Emotion,Gender}/<Task>_{Train,Test}.csv   (no header)

Every child draws one happy and one sad picture, as in KIDO.

    python tests/make_mock_data.py data/mock_kido 150      # 150 children
"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

rng = np.random.default_rng(0)
SCHOOLS = ["101", "103", "104", "106", "112", "207", "212", "230", "250", "280"]
TXT = {"H": [("Doğada oynamak beni mutlu eder", "Playing in nature makes me happy"),
             ("Ailemle piknik yapmak", "Having a picnic with my family")],
       "S": [("Yalnız kalmak beni üzer", "Being alone makes me sad"),
             ("Ormanlarda yangın oluyor", "There is fire in the forests")]}


def drawing(happy: bool, h=700, w=990):
    img = np.full((h, w, 3), rng.integers(235, 252), np.uint8)
    if happy or rng.random() < 0.25:
        cv2.rectangle(img, (0, 0), (w, int(rng.integers(60, 140))), (230, 170, 60), -1)
        if rng.random() < (0.8 if happy else 0.3):
            c = (int(rng.integers(650, 900)), int(rng.integers(70, 140)))
            cv2.circle(img, c, int(rng.integers(35, 60)), (0, 215, 255), -1)
        cv2.rectangle(img, (0, h - int(rng.integers(60, 140))), (w, h), (60, 170, 60), -1)
    for _ in range(int(rng.integers(2, 6))):
        x, y = int(rng.integers(100, w - 100)), int(rng.integers(250, h - 150))
        col = tuple(int(c) for c in (rng.integers(0, 255, 3) if happy else rng.integers(0, 90, 3)))
        cv2.circle(img, (x, y - 60), 22, col, 3)
        cv2.line(img, (x, y - 38), (x, y + 40), col, 3)
        cv2.line(img, (x - 30, y), (x + 30, y), col, 3)
    if not happy:
        if rng.random() < 0.6:
            for _ in range(150):
                x, y = int(rng.integers(0, w)), int(rng.integers(0, h - 200))
                cv2.line(img, (x, y), (x - 4, y + 18), (180, 90, 40), 2)
        if rng.random() < 0.5:
            pts = rng.integers([100, 100], [w - 100, h - 100], size=(40, 2)).astype(np.int32)
            cv2.polylines(img, [pts], False, (30, 30, 30), 4)
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def main(out="data/mock_kido", n_children=150):
    out = Path(out) / "Dataset"
    if out.exists():
        shutil.rmtree(out)
    stage = out.parent / "_stage"
    stage.mkdir(parents=True, exist_ok=True)
    records = []
    for sid in range(1, int(n_children) + 1):
        school, grade = rng.choice(SCHOOLS), int(rng.integers(1, 9))
        sec, g = "ABCDEFGH"[rng.integers(0, 8)], rng.choice(["F", "M"])
        split = "test" if rng.random() < 0.15 else "train"
        for emo in ("H", "S"):
            name = f"{school}-{grade}{sec}-{sid}-{g}-{emo}"
            cv2.imwrite(str(stage / f"{name}.jpg"), drawing(emo == "H"))
            records.append((name, split, emo, g, "Primary" if grade <= 4 else "Secondary"))
    # quality problems the cleaning step must catch
    cv2.imwrite(str(stage / "101-5A-9001-F-H.jpg"), np.full((700, 990, 3), 245, np.uint8))  # blank
    records.append(("101-5A-9001-F-H", "train", "H", "F", "Secondary"))
    (stage / "280-6B-9002-M-S.jpg").write_bytes(b"not an image")                          # corrupt
    records.append(("280-6B-9002-M-S", "train", "S", "M", "Secondary"))

    emo_name = {"H": "Happiness", "S": "Sadness"}
    gen_name = {"F": "Female", "M": "Male"}
    for name, split, emo, g, lvl in records:
        for task, cls in (("Emotion", emo_name[emo]), ("Gender", gen_name[g]), ("Education", lvl)):
            d = out / "Images" / task / split / cls
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(stage / f"{name}.jpg", d / f"{name}.jpg")
    shutil.rmtree(stage)

    tdir = out / "Texts" / "Emotion"
    tdir.mkdir(parents=True, exist_ok=True)
    for split, fname in (("train", "Emotion_Train.csv"), ("test", "Emotion_Test.csv")):
        with open(tdir / fname, "w", encoding="utf-8") as f:
            for name, s, emo, *_ in records:
                if s == split:
                    tr, en = TXT[emo][rng.integers(0, 2)]
                    extra = "," if split == "train" else ""
                    f.write(f'{name},"{tr}","{en}",{emo_name[emo]}{extra}\n')
    print(f"mock KIDO with {len(records)} drawings written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
