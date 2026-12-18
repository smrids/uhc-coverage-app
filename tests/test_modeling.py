from pathlib import Path

import joblib
import pandas as pd

from src.modeling import MODEL_FEATURES, _group_split, prepare_model_frame


ROOT = Path(__file__).resolve().parents[1]


def test_grouped_splits_have_no_country_overlap():
    frame = prepare_model_frame(pd.read_csv(ROOT / "data/processed/uhc_country_year_panel.csv"))
    train_idx, val_idx, test_idx = _group_split(frame)
    groups = [set(frame.iloc[index]["country_code"]) for index in (train_idx, val_idx, test_idx)]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])


def test_saved_bundle_predicts_one_profile():
    bundle = joblib.load(ROOT / "models/uhc_pipeline.joblib")
    example = pd.DataFrame(
        [{
            "log_gdp_per_capita": 9.0,
            "log_population": 16.0,
            "SP.DYN.LE00.IN": 70.0,
            "SH.XPD.CHEX.GD.ZS": 6.0,
            "SP.URB.TOTL.IN.ZS": 60.0,
            "SH.MED.BEDS.ZS": 3.0,
        }],
        columns=MODEL_FEATURES,
    )
    prediction = bundle["model"].predict(example)
    assert len(prediction) == 1
    assert 0 <= prediction[0] <= 100
