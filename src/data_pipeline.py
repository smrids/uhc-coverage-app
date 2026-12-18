"""Download and validate a reproducible World Bank/WHO UHC panel.

The World Bank WDI API exposes the UHC service coverage index under the
legacy series code ``SH_UHC_SCI``. Its metadata names the WHO Universal Health
Coverage Dataset as the source. The downloaded snapshot is kept with the
project so the Streamlit demo does not depend on a live API call.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


API_BASE = "https://api.worldbank.org/v2"
START_YEAR = 2000
END_YEAR = 2023
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INDICATORS: dict[str, dict[str, str]] = {
    "target_uhc_index": {
        "code": "SH_UHC_SCI",
        "label": "UHC service coverage index",
        "unit": "index points (0–100)",
        "definition": (
            "Composite index of coverage of essential health services, built "
            "from 14 tracer indicators across four domains."
        ),
        "role": "target",
        "source": "World Bank WDI; WHO Universal Health Coverage Dataset",
        "source_url": "https://data.worldbank.org/indicator/SH_UHC_SCI",
        "who_url": "https://www.who.int/data/gho/data/themes/topics/service-coverage",
    },
    "gdp_per_capita": {
        "code": "NY.GDP.PCAP.CD",
        "label": "GDP per capita (current US$)",
        "unit": "current US dollars",
        "definition": "Gross domestic product divided by midyear population.",
        "role": "feature",
        "source": "World Bank WDI",
        "source_url": "https://data.worldbank.org/indicator/NY.GDP.PCAP.CD",
    },
    "health_expenditure": {
        "code": "SH.XPD.CHEX.GD.ZS",
        "label": "Current health expenditure (% of GDP)",
        "unit": "% of GDP",
        "definition": "Current health expenditure expressed as a share of GDP.",
        "role": "feature",
        "source": "World Bank WDI",
        "source_url": "https://data.worldbank.org/indicator/SH.XPD.CHEX.GD.ZS",
    },
    "life_expectancy": {
        "code": "SP.DYN.LE00.IN",
        "label": "Life expectancy at birth, total",
        "unit": "years",
        "definition": "Expected years of life at birth under current mortality patterns.",
        "role": "feature",
        "source": "World Bank WDI",
        "source_url": "https://data.worldbank.org/indicator/SP.DYN.LE00.IN",
    },
    "urban_population": {
        "code": "SP.URB.TOTL.IN.ZS",
        "label": "Urban population",
        "unit": "% of total population",
        "definition": "People living in urban areas as a share of total population.",
        "role": "feature",
        "source": "World Bank WDI",
        "source_url": "https://data.worldbank.org/indicator/SP.URB.TOTL.IN.ZS",
    },
    "hospital_beds": {
        "code": "SH.MED.BEDS.ZS",
        "label": "Hospital beds",
        "unit": "beds per 1,000 people",
        "definition": "Hospital beds available in public and private hospitals per 1,000 people.",
        "role": "feature",
        "source": "World Bank WDI",
        "source_url": "https://data.worldbank.org/indicator/SH.MED.BEDS.ZS",
    },
    "population": {
        "code": "SP.POP.TOTL",
        "label": "Population, total",
        "unit": "people",
        "definition": "Total population based on the de facto definition.",
        "role": "feature",
        "source": "World Bank WDI",
        "source_url": "https://data.worldbank.org/indicator/SP.POP.TOTL",
    },
}


def _get_json(url: str, params: dict[str, Any]) -> Any:
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list) and payload and isinstance(payload[0], dict) and "message" in payload[0]:
        raise RuntimeError(f"World Bank API error: {payload[0]['message']}")
    return payload


def fetch_country_codes() -> set[str]:
    """Return the ISO3 codes of real economies, excluding regional and income-group aggregates.

    Indicator rows do not say whether a code is a country or an aggregate such as
    "World" or "Sub-Saharan Africa". The World Bank country list does: aggregates
    have the region "Aggregates" (region id "NA").
    """

    payload = _get_json(f"{API_BASE}/country", {"format": "json", "per_page": 400})
    codes = {row["id"] for row in payload[1] if (row.get("region") or {}).get("id") != "NA"}
    if len(codes) < 150:
        raise RuntimeError(f"Expected about 217 economies from the World Bank country list, got {len(codes)}")
    return codes


def fetch_indicator(
    code: str,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    country_codes: set[str] | None = None,
) -> pd.DataFrame:
    """Fetch all pages of one indicator and retain country observations only."""

    url = f"{API_BASE}/country/all/indicator/{code}"
    params = {
        "date": f"{start_year}:{end_year}",
        "format": "json",
        "per_page": 20000,
        "page": 1,
    }
    first = _get_json(url, params)
    if not isinstance(first, list) or len(first) < 2:
        raise RuntimeError(f"Unexpected World Bank response for {code}")
    meta, rows = first[0], first[1]
    all_rows = list(rows)
    for page in range(2, int(meta.get("pages", 1)) + 1):
        params["page"] = page
        payload = _get_json(url, params)
        all_rows.extend(payload[1])

    records = []
    for row in all_rows:
        iso3 = row.get("countryiso3code")
        if not iso3 or (country_codes is not None and iso3 not in country_codes):
            continue  # skip aggregates such as "World" or "Sub-Saharan Africa"
        records.append(
            {
                "country_code": iso3,
                "country_name": row.get("country", {}).get("value"),
                "year": int(row["date"]),
                code: row.get("value"),
            }
        )
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise RuntimeError(f"No country observations returned for {code}")
    return result.drop_duplicates(["country_code", "year"])


def build_panel(start_year: int = START_YEAR, end_year: int = END_YEAR) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Download, merge, and derive the modeling panel and quality report."""

    frames: list[pd.DataFrame] = []
    quality: list[dict[str, Any]] = []
    country_codes = fetch_country_codes()
    for name, spec in INDICATORS.items():
        code = spec["code"]
        frame = fetch_indicator(code, start_year, end_year, country_codes)
        frames.append(frame)
        quality.append(
            {
                "name": name,
                "code": code,
                "label": spec["label"],
                "unit": spec["unit"],
                "role": spec["role"],
                "definition": spec["definition"],
                "source": spec["source"],
                "source_url": spec["source_url"],
                "n_country_year_rows": int(len(frame)),
                "n_countries": int(frame["country_code"].nunique()),
                "min_year": int(frame["year"].min()),
                "max_year": int(frame["year"].max()),
            }
        )

    panel = frames[0]
    for frame in frames[1:]:
        panel = panel.merge(frame, on=["country_code", "country_name", "year"], how="outer")

    target_code = INDICATORS["target_uhc_index"]["code"]
    panel = panel.rename(columns={target_code: "target_uhc_index"})
    panel = panel.sort_values(["country_code", "year"]).reset_index(drop=True)
    panel["log_gdp_per_capita"] = np.log1p(panel["NY.GDP.PCAP.CD"].clip(lower=0))
    panel["log_population"] = np.log1p(panel["SP.POP.TOTL"].clip(lower=0))

    value_cols = [spec["code"] for name, spec in INDICATORS.items() if name != "target_uhc_index"]
    for row in quality:
        code = row["code"]
        column = "target_uhc_index" if code == target_code else code
        row["non_null_values"] = int(panel[column].notna().sum())
        row["panel_completeness_pct"] = round(100 * panel[column].notna().mean(), 1)
    target_years = panel.loc[panel["target_uhc_index"].notna(), "year"]
    row = {
        "name": "modeling_rows_complete_target",
        "code": "derived",
        "label": "Rows with UHC target observed",
        "unit": "country-year rows",
        "role": "quality check",
        "definition": "Count of country-year rows retained with a non-missing UHC target; feature missingness is handled by training-only median imputation.",
        "source": "Derived from downloaded snapshot",
        "source_url": "",
        "n_country_year_rows": int(panel["target_uhc_index"].notna().sum()),
        "n_countries": int(panel.loc[panel["target_uhc_index"].notna(), "country_code"].nunique()),
        "min_year": int(target_years.min()),
        "max_year": int(target_years.max()),
        "non_null_values": int(panel["target_uhc_index"].notna().sum()),
        "panel_completeness_pct": round(100 * panel["target_uhc_index"].notna().mean(), 1),
    }
    quality.append(row)
    # Keep a stable, readable column order in the checked-in snapshot.
    ordered = ["country_code", "country_name", "year", "target_uhc_index", *value_cols, "log_gdp_per_capita", "log_population"]
    return panel[ordered], quality


def fetch_indicator_metadata() -> dict[str, Any]:
    """Capture official API metadata alongside the curated data dictionary."""

    result: dict[str, Any] = {}
    for name, spec in INDICATORS.items():
        code = spec["code"]
        payload = _get_json(f"{API_BASE}/indicator/{code}", {"format": "json"})
        result[code] = {"curated": spec, "world_bank_api": payload}
    return result


def write_snapshot(output_dir: Path = DATA_DIR, start_year: int = START_YEAR, end_year: int = END_YEAR) -> pd.DataFrame:
    """Write CSV, metadata, and a manifest for the reproducible project snapshot."""

    processed_dir = output_dir / "processed"
    metadata_dir = output_dir / "metadata"
    raw_dir = output_dir / "raw"
    for directory in (processed_dir, metadata_dir, raw_dir):
        directory.mkdir(parents=True, exist_ok=True)

    panel, quality = build_panel(start_year, end_year)
    panel.to_csv(processed_dir / "uhc_country_year_panel.csv", index=False)
    pd.DataFrame(quality).to_csv(metadata_dir / "data_quality.csv", index=False)
    pd.DataFrame(
        [
            {
                "name": name,
                "code": spec["code"],
                "label": spec["label"],
                "unit": spec["unit"],
                "role": spec["role"],
                "definition": spec["definition"],
                "source": spec["source"],
                "source_url": spec["source_url"],
                "who_url": spec.get("who_url", ""),
                "missingness_policy": "Training-only median imputation; missingness indicators are added by the pipeline.",
            }
            for name, spec in INDICATORS.items()
        ]
    ).to_csv(metadata_dir / "data_dictionary.csv", index=False)

    try:
        api_metadata = fetch_indicator_metadata()
        (metadata_dir / "indicator_definitions.json").write_text(json.dumps(api_metadata, indent=2), encoding="utf-8")
    except requests.RequestException as exc:
        # Data are still usable if a metadata endpoint has a transient issue.
        (metadata_dir / "indicator_definitions_error.txt").write_text(str(exc), encoding="utf-8")

    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_base": API_BASE,
        "start_year": start_year,
        "end_year": end_year,
        "target": "SH_UHC_SCI",
        "n_rows": int(len(panel)),
        "n_countries": int(panel["country_code"].nunique()),
        "target_rows": int(panel["target_uhc_index"].notna().sum()),
        "latest_target_year": int(panel.loc[panel["target_uhc_index"].notna(), "year"].max()),
        "indicators": {name: spec["code"] for name, spec in INDICATORS.items()},
    }
    (metadata_dir / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return panel


if __name__ == "__main__":
    snapshot = write_snapshot()
    print(f"Wrote {len(snapshot):,} country-year rows for {snapshot['country_code'].nunique():,} countries.")
