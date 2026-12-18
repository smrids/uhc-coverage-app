from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_snapshot_has_target_and_country_year_keys():
    panel = pd.read_csv(ROOT / "data/processed/uhc_country_year_panel.csv")
    assert {"country_code", "country_name", "year", "target_uhc_index"}.issubset(panel.columns)
    assert panel[["country_code", "year"]].duplicated().sum() == 0
    assert panel["target_uhc_index"].dropna().between(0, 100).all()


def test_quality_and_dictionary_are_saved():
    quality = pd.read_csv(ROOT / "data/metadata/data_quality.csv")
    dictionary = pd.read_csv(ROOT / "data/metadata/data_dictionary.csv")
    assert "panel_completeness_pct" in quality.columns
    assert {"target_uhc_index", "gdp_per_capita"}.issubset(set(dictionary["name"]))


def test_snapshot_has_no_regional_or_income_aggregates():
    panel = pd.read_csv(ROOT / "data/processed/uhc_country_year_panel.csv")
    aggregates = {"WLD", "SSF", "EAS", "ECS", "LCN", "MEA", "NAC", "SAS", "OED", "EUU", "HIC", "LIC", "LMC", "UMC", "MIC", "LMY", "IDA", "IBD"}
    assert aggregates.isdisjoint(set(panel["country_code"]))
    assert panel["country_code"].nunique() <= 217
