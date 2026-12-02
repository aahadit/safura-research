"""Step 2: what the images look like per class, and whether file format alone predicts the class.

The shortcut probe (protocol, Data step 2) trains a classifier on metadata only:
width, height, aspect ratio, file size, mean and SD of intensity, and colour.
If it beats chance (macro-F1 0.25 for four balanced classes) by a wide margin, the
source of an image reveals its class, and a CNN can learn that instead of the tumor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["width", "height", "aspect", "log_bytes", "mean", "std", "dark_frac", "is_color"]


def features(manifest: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    df = manifest.merge(stats, on="relpath", how="inner", validate="one_to_one")
    df["aspect"] = df["width"] / df["height"]
    df["log_bytes"] = np.log10(df["bytes"])
    df["is_color"] = df["is_color"].astype(int)
    return df


def size_table(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Most common image sizes per class, with their share of that class."""
    size = df["width"].astype(str) + "x" + df["height"].astype(str)
    t = (df.assign(size=size).groupby(["label", "size"]).size().rename("images").reset_index()
         .sort_values(["label", "images"], ascending=[True, False]))
    t["share_of_class"] = t["images"] / t.groupby("label")["images"].transform("sum")
    return t.groupby("label").head(top).reset_index(drop=True)


def class_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("label")
    return pd.DataFrame({
        "images": g.size(),
        "distinct_sizes": g.apply(lambda x: (x["width"].astype(str) + "x" + x["height"].astype(str)).nunique()),
        "square_share": g.apply(lambda x: float((x["width"] == x["height"]).mean())),
        "median_width": g["width"].median(),
        "median_height": g["height"].median(),
        "color_share": g["is_color"].mean(),
        "mean_intensity": g["mean"].mean(),
        "dark_frac": g["dark_frac"].mean(),
    })


def shortcut_probe(df: pd.DataFrame, seed: int = 2026, folds: int = 5) -> dict:
    """Macro-F1 of metadata-only classifiers under stratified K-fold CV."""
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["label"].to_numpy()
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
    }
    out = {"features": FEATURES, "folds": folds, "seed": seed,
           "chance_macro_f1": round(1 / len(np.unique(y)), 3)}
    for name, model in models.items():
        scores = []
        for tr, te in cv.split(X, y):
            model.fit(X[tr], y[tr])
            scores.append(f1_score(y[te], model.predict(X[te]), average="macro"))
        out[name] = {"macro_f1_per_fold": [round(s, 4) for s in scores],
                     "macro_f1_mean": round(float(np.mean(scores)), 4),
                     "macro_f1_sd": round(float(np.std(scores, ddof=1)), 4)}
    rf = models["random_forest"].fit(X, y)
    out["random_forest"]["feature_importance"] = dict(
        sorted(zip(FEATURES, np.round(rf.feature_importances_, 4).tolist()), key=lambda kv: -kv[1]))
    return out
