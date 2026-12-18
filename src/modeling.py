"""Leakage-aware grouped modeling for the UHC service coverage index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RAW_FEATURES = [
    "NY.GDP.PCAP.CD",
    "SP.POP.TOTL",
    "SP.DYN.LE00.IN",
    "SH.XPD.CHEX.GD.ZS",
    "SP.URB.TOTL.IN.ZS",
    "SH.MED.BEDS.ZS",
]
MODEL_FEATURES = [
    "log_gdp_per_capita",
    "log_population",
    "SP.DYN.LE00.IN",
    "SH.XPD.CHEX.GD.ZS",
    "SP.URB.TOTL.IN.ZS",
    "SH.MED.BEDS.ZS",
]
TARGET = "target_uhc_index"
RANDOM_STATE = 42


def prepare_model_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Apply transparent feature engineering and keep rows with a target."""

    frame = panel.copy()
    for column in RAW_FEATURES + [TARGET]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["log_gdp_per_capita"] = np.log1p(frame["NY.GDP.PCAP.CD"].clip(lower=0))
    frame["log_population"] = np.log1p(frame["SP.POP.TOTL"].clip(lower=0))
    frame = frame.loc[frame[TARGET].notna()].copy()
    frame = frame.loc[frame[TARGET].between(0, 100)].reset_index(drop=True)
    return frame


def make_pipeline(model: Any) -> Pipeline:
    # The imputer is fit separately inside each training fold. Indicators make
    # the model aware that a reported value was missing without filling from
    # the validation/test sets.
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def candidate_models() -> dict[str, Pipeline]:
    return {
        "Ridge": make_pipeline(Ridge(alpha=10.0)),
        "Random forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "Gradient boosting": make_pipeline(
            GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=2,
                min_samples_leaf=4,
                loss="huber",
                random_state=RANDOM_STATE,
            )
        ),
    }


def _metrics(y_true: pd.Series, y_pred: np.ndarray, split: str, model: str, n_countries: int) -> dict[str, Any]:
    return {
        "model": model,
        "split": split,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n_rows": int(len(y_true)),
        "n_countries": int(n_countries),
    }


def _group_split(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint train/validation/test row indices by country."""

    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(outer.split(frame, groups=frame["country_code"]))
    train_val = frame.iloc[train_val_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_rel, val_rel = next(inner.split(train_val, groups=train_val["country_code"]))
    return train_val_idx[train_rel], train_val_idx[val_rel], test_idx


def train_and_save(panel_path: Path, model_path: Path, metadata_path: Path) -> dict[str, Any]:
    panel = pd.read_csv(panel_path)
    frame = prepare_model_frame(panel)
    train_idx, val_idx, test_idx = _group_split(frame)
    train = frame.iloc[train_idx]
    val = frame.iloc[val_idx]
    test = frame.iloc[test_idx]
    X_train, y_train = train[MODEL_FEATURES], train[TARGET]
    X_val, y_val = val[MODEL_FEATURES], val[TARGET]
    X_test, y_test = test[MODEL_FEATURES], test[TARGET]

    metrics: list[dict[str, Any]] = []
    val_fitted: dict[str, Pipeline] = {}
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        val_fitted[name] = model
        metrics.append(_metrics(y_val, model.predict(X_val), "validation", name, val["country_code"].nunique()))

    baseline = float(y_train.mean())
    metrics.append(_metrics(y_val, np.repeat(baseline, len(y_val)), "validation", "Baseline mean", val["country_code"].nunique()))
    selected_name = min(
        (row for row in metrics if row["split"] == "validation" and row["model"] != "Baseline mean"),
        key=lambda row: row["rmse"],
    )["model"]

    # The test set is not read for selection. After selecting on validation,
    # refit every candidate on train+validation for an honest final comparison.
    train_val = frame.iloc[np.concatenate([train_idx, val_idx])]
    X_train_val, y_train_val = train_val[MODEL_FEATURES], train_val[TARGET]
    final_models: dict[str, Pipeline] = {}
    for name, model in candidate_models().items():
        model.fit(X_train_val, y_train_val)
        final_models[name] = model
        metrics.append(_metrics(y_test, model.predict(X_test), "test", name, test["country_code"].nunique()))
    test_baseline = float(y_train_val.mean())
    metrics.append(_metrics(y_test, np.repeat(test_baseline, len(y_test)), "test", "Baseline mean", test["country_code"].nunique()))

    selected_model = final_models[selected_name]
    permutation = permutation_importance(
        selected_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
    )
    importance = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    metrics_df = pd.DataFrame(metrics)
    metadata = {
        "target": TARGET,
        "model_features": MODEL_FEATURES,
        "selected_model": selected_name,
        "selection_rule": "Lowest validation RMSE among Ridge, Random forest, and Gradient boosting; test was not used for selection.",
        "random_state": RANDOM_STATE,
        "split_method": "Two GroupShuffleSplit stages grouped by country_code: 60% train, 20% validation, 20% test.",
        "n_rows": int(len(frame)),
        "n_countries": int(frame["country_code"].nunique()),
        "split_rows": {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test))},
        "split_countries": {
            "train": int(train["country_code"].nunique()),
            "validation": int(val["country_code"].nunique()),
            "test": int(test["country_code"].nunique()),
        },
        "split_country_codes": {
            "train": sorted(train["country_code"].unique()),
            "validation": sorted(val["country_code"].unique()),
            "test": sorted(test["country_code"].unique()),
        },
        "feature_missingness_pct":{column: round(100 * frame[column].isna().mean(), 1) for column in MODEL_FEATURES},
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metrics_df.to_csv(metadata_path.parent / "model_metrics.csv", index=False)
    importance.to_csv(metadata_path.parent / "feature_importance.csv", index=False)
    bundle = {
        "model": selected_model,
        "selected_model": selected_name,
        "model_features": MODEL_FEATURES,
        "target": TARGET,
        "metrics": metrics_df,
        "importance": importance,
        "metadata": metadata,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return metadata


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    info = train_and_save(
        root / "data/processed/uhc_country_year_panel.csv",
        root / "models/uhc_pipeline.joblib",
        root / "models/training_metadata.json",
    )
    print(json.dumps(info, indent=2))
