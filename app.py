"""Interactive Streamlit front end for the Global Health Systems AI capstone."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
PANEL_PATH = ROOT / "data/processed/uhc_country_year_panel.csv"
QUALITY_PATH = ROOT / "data/metadata/data_quality.csv"
DICTIONARY_PATH = ROOT / "data/metadata/data_dictionary.csv"
BUNDLE_PATH = ROOT / "models/uhc_pipeline.joblib"
MANIFEST_PATH = ROOT / "data/metadata/snapshot_manifest.json"


@st.cache_data
def load_panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_PATH)


@st.cache_data
def load_quality() -> pd.DataFrame:
    return pd.read_csv(QUALITY_PATH)


@st.cache_data
def load_dictionary() -> pd.DataFrame:
    return pd.read_csv(DICTIONARY_PATH)


@st.cache_resource
def load_bundle() -> dict:
    return joblib.load(BUNDLE_PATH)


def _default_value(row: pd.Series | None, column: str, fallback: float) -> float:
    if row is not None and pd.notna(row.get(column)):
        return float(row[column])
    return float(fallback)


def _feature_row(gdp: float, population: float, life: float, health: float, urban: float, beds: float) -> pd.DataFrame:
    return pd.DataFrame(
        [{
            "log_gdp_per_capita": np.log1p(max(gdp, 0)),
            "log_population": np.log1p(max(population, 0)),
            "SP.DYN.LE00.IN": life,
            "SH.XPD.CHEX.GD.ZS": health,
            "SP.URB.TOTL.IN.ZS": urban,
            "SH.MED.BEDS.ZS": beds,
        }]
    )


FEATURE_LABELS = {
    "NY.GDP.PCAP.CD": "GDP per capita", "SP.POP.TOTL": "population", "SP.DYN.LE00.IN": "life expectancy",
    "SH.XPD.CHEX.GD.ZS": "health expenditure", "SP.URB.TOTL.IN.ZS": "urban population", "SH.MED.BEDS.ZS": "hospital beds",
}


st.set_page_config(page_title="Global Health Systems AI", page_icon="🌍", layout="wide")

st.title("🌍 Global Health Systems AI")
st.subheader("Predicting the UHC service coverage index")
st.write(
    "This app uses public World Bank indicators and the WHO UHC service-coverage index "
    "to produce a country-year prediction for a noncausal classroom demonstration."
)
with st.expander("How to use this app", expanded=True):
    st.markdown(
        "1. **Pick a country** in the sidebar to fill the inputs with its latest values, or keep *Custom inputs*.\n"
        "2. **Change any input** (for example health expenditure or hospital beds) and click **Estimate UHC coverage**. "
        "For a chosen country, the app also shows the observed index and whether the model saw that country in training.\n"
        "3. Open **Model performance** to see how accurate the models are on countries they never saw, "
        "and **Data & caveats** for sources, definitions, missing data and limits."
    )

required = [PANEL_PATH, QUALITY_PATH, DICTIONARY_PATH, BUNDLE_PATH]
if not all(path.exists() for path in required):
    st.error("Project artifacts are missing. Run `python scripts/download_data.py` and `python scripts/train_model.py` first.")
    st.stop()

panel = load_panel()
quality = load_quality()
dictionary = load_dictionary()
bundle = load_bundle()
model = bundle["model"]
metadata = bundle["metadata"]

with st.sidebar:
    st.header("Explore a country")
    countries = panel[["country_code", "country_name"]].drop_duplicates().sort_values("country_name")
    country_label = st.selectbox(
        "Country defaults (optional)",
        ["Custom inputs"] + [f"{r.country_name} ({r.country_code})" for r in countries.itertuples()],
    )
    selected_code = country_label[-4:-1] if country_label != "Custom inputs" else None
    selected_rows = panel.loc[panel["country_code"] == selected_code].sort_values("year") if selected_code else pd.DataFrame()
    observed_rows = selected_rows.dropna(subset=["target_uhc_index"]) if not selected_rows.empty else selected_rows
    selected_row = observed_rows.tail(1).iloc[0] if not observed_rows.empty else None
    # Inputs not reported in the selected year (often hospital beds) take the
    # country's most recent earlier report; only if it never reported one is the median used.
    carried: dict[str, int] = {}
    if selected_row is not None:
        selected_row = selected_row.copy()
        earlier = selected_rows.loc[selected_rows["year"] <= selected_row["year"]]
        for column in FEATURE_LABELS:
            if pd.isna(selected_row.get(column)):
                reported = earlier.dropna(subset=[column])
                if not reported.empty:
                    selected_row[column] = reported.iloc[-1][column]
                    carried[column] = int(reported.iloc[-1]["year"])
    st.caption(f"Training rows: {metadata['n_rows']:,} across {metadata['n_countries']:,} countries")
    st.caption(f"Selected model: {metadata['selected_model']}")

tab_predict, tab_performance, tab_data = st.tabs(["Interactive prediction", "Model performance", "Data & caveats"])

with tab_predict:
    st.markdown("### Enter a country-year profile")
    st.caption("With *Custom inputs*, every box starts at the median across all countries and years.")
    median_columns = ["NY.GDP.PCAP.CD", "SP.POP.TOTL", "SP.DYN.LE00.IN", "SH.XPD.CHEX.GD.ZS", "SP.URB.TOTL.IN.ZS", "SH.MED.BEDS.ZS"]
    medians = panel[median_columns].median()
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gdp = st.number_input("GDP per capita (current US$)", min_value=0.0, value=_default_value(selected_row, "NY.GDP.PCAP.CD", medians["NY.GDP.PCAP.CD"]), step=100.0)
            population = st.number_input("Population", min_value=1.0, value=_default_value(selected_row, "SP.POP.TOTL", medians["SP.POP.TOTL"]), step=100000.0, format="%.0f")
        with c2:
            life = st.number_input("Life expectancy (years)", min_value=20.0, max_value=100.0, value=_default_value(selected_row, "SP.DYN.LE00.IN", medians["SP.DYN.LE00.IN"]), step=0.1)
            health = st.number_input("Current health expenditure (% GDP)", min_value=0.0, max_value=30.0, value=_default_value(selected_row, "SH.XPD.CHEX.GD.ZS", medians["SH.XPD.CHEX.GD.ZS"]), step=0.1)
        with c3:
            urban = st.number_input("Urban population (%)", min_value=0.0, max_value=100.0, value=_default_value(selected_row, "SP.URB.TOTL.IN.ZS", medians["SP.URB.TOTL.IN.ZS"]), step=0.5)
            beds = st.number_input("Hospital beds per 1,000", min_value=0.0, max_value=30.0, value=_default_value(selected_row, "SH.MED.BEDS.ZS", medians["SH.MED.BEDS.ZS"]), step=0.1)
        submitted = st.form_submit_button("Estimate UHC coverage")

    if selected_row is not None:
        note = f"Defaults are {selected_row['country_name']}’s values for {int(selected_row['year'])}, the latest year with a UHC index."
        if carried:
            note += " Not reported that year, so the latest earlier report is used: " + ", ".join(
                f"{FEATURE_LABELS[column]} ({year})" for column, year in carried.items()) + "."
        never = [label for column, label in FEATURE_LABELS.items() if pd.isna(selected_row.get(column))]
        if never:
            note += f" Never reported, so set to the median of all countries: {', '.join(never)}."
        st.caption(note)

    if submitted:
        prediction = float(model.predict(_feature_row(gdp, population, life, health, urban, beds))[0])
        st.metric("Estimated UHC service coverage index", f"{prediction:.1f} / 100")
        if selected_row is not None:
            actual = float(selected_row["target_uhc_index"])
            year = int(selected_row["year"])
            split_codes = metadata.get("split_country_codes", {})
            if selected_code in split_codes.get("test", []):
                seen = "This country was in the **test** set, so the model never saw it during training or model selection."
            elif selected_code in split_codes.get("validation", []):
                seen = "This country was in the **validation** set: it was used to choose the model and then included in the final fit."
            else:
                seen = "This country was in the **training** set, so the model has already seen its data; the gap is not a fair test of accuracy."
            st.info(f"Observed UHC index for {selected_row['country_name']} in {year}: **{actual:.1f}** (difference {prediction - actual:+.1f} points). {seen}")
        st.warning("Interpretation: this is an association-oriented prediction from country-level observational data. It does not show that changing any input would cause the predicted change.")

    st.markdown("### What the model sees")
    st.dataframe(
        pd.DataFrame(
            {
                "Input": ["GDP per capita", "Population", "Life expectancy", "Health expenditure", "Urban population", "Hospital beds"],
                "Role": ["log-transformed feature", "log-transformed feature", "feature", "feature", "feature", "feature"],
                "Missing values": ["Median + flag"] * 6,
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

with tab_performance:
    st.markdown("### Grouped evaluation")
    st.write("Countries are assigned to exactly one split. The validation set chooses the model; the test set is reported only after that choice.")
    metrics = bundle["metrics"].copy()
    st.dataframe(metrics.round({"rmse": 2, "mae": 2, "r2": 3}), hide_index=True, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**RMSE by model and split**")
        chart = metrics.pivot(index="model", columns="split", values="rmse")
        st.bar_chart(chart)
    with right:
        st.markdown("**Permutation importance on the held-out test set**")
        importance = bundle["importance"].set_index("feature")["importance_mean"].sort_values()
        st.bar_chart(importance)
    st.caption(f"Selection rule: {metadata['selection_rule']}")
    st.json({"split_rows": metadata["split_rows"], "split_countries": metadata["split_countries"]})

with tab_data:
    st.markdown("### Indicator definitions and completeness")
    st.write("The target is the World Bank WDI series `SH_UHC_SCI`, sourced from the WHO Universal Health Coverage Dataset. The index is measured from 0 to 100.")
    display_quality = quality[["label", "code", "unit", "min_year", "max_year", "n_countries", "panel_completeness_pct"]].copy()
    st.dataframe(display_quality, hide_index=True, use_container_width=True)
    st.markdown("### Data dictionary")
    st.dataframe(dictionary[["name", "code", "role", "unit", "definition", "missingness_policy"]], hide_index=True, use_container_width=True)
    st.markdown("### Missingness and scope")
    st.write(
        "The panel keeps the 217 World Bank economies and drops regional and income-group aggregates such as “World” or “Sub-Saharan Africa”, which are averages of countries rather than countries. The model uses every country-year with an observed UHC target (193 countries). Feature missingness is measured before splitting and handled inside each training pipeline with a training-only median and a missingness indicator. Life expectancy is the strongest predictor, but it is partly a result of health-service coverage itself, so it should be read as a marker of overall health-system performance rather than a driver of coverage. Because this is observational country-level data, omitted variables, measurement choices, reporting differences, and temporal dependence limit interpretation."
    )
    if MANIFEST_PATH.exists():
        st.json(pd.read_json(MANIFEST_PATH, typ="series").to_dict())
