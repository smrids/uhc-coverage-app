"""Interactive Streamlit front end for the Global Health Systems AI capstone."""

from pathlib import Path

import altair as alt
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

# Chart colors (validated for color-blind separation): blue = observed / validation,
# orange = model estimate / test. Text stays in neutral inks.
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

FEATURE_LABELS = {
    "NY.GDP.PCAP.CD": "GDP per capita", "SP.POP.TOTL": "population", "SP.DYN.LE00.IN": "life expectancy",
    "SH.XPD.CHEX.GD.ZS": "health expenditure", "SP.URB.TOTL.IN.ZS": "urban population", "SH.MED.BEDS.ZS": "hospital beds",
}
MODEL_FEATURE_NAMES = {
    "log_gdp_per_capita": "GDP per capita (log)", "log_population": "Population (log)",
    "SP.DYN.LE00.IN": "Life expectancy", "SH.XPD.CHEX.GD.ZS": "Health expenditure (% GDP)",
    "SP.URB.TOTL.IN.ZS": "Urban population (%)", "SH.MED.BEDS.ZS": "Hospital beds per 1,000",
}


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


def _style(chart: alt.Chart) -> alt.Chart:
    """Quiet axes and grid so the data marks carry the chart."""
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(gridColor=GRID, domainColor="#cccccc", tickColor="#cccccc",
                        labelColor=MUTED, titleColor=MUTED, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
        .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12, orient="top", title=None)
    )


def coverage_band(value: float) -> str:
    if value >= 80:
        return "High coverage"
    if value >= 60:
        return "Moderate coverage"
    if value >= 40:
        return "Low coverage"
    return "Very low coverage"


st.set_page_config(page_title="Global Health Systems AI", page_icon="🌍", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {background: linear-gradient(120deg, #0f4a96 0%, #1b64be 55%, #00a888 100%);
           border-radius: 14px; padding: 1.6rem 2rem; color: #ffffff; margin-bottom: 1.2rem;}
    .hero h1 {color: #ffffff; font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0;}
    .hero p {color: #e8f1fc; font-size: 1.02rem; margin: 0; max-width: 820px;}
    .result-card {border: 1px solid #e3e8ef; border-radius: 12px; padding: 1.2rem 1.4rem; background: #ffffff;}
    .result-label {color: #666666; font-size: .9rem; margin-bottom: .2rem;}
    .result-value {font-size: 3rem; font-weight: 700; color: #191919; line-height: 1.1;}
    .result-value span {font-size: 1.2rem; font-weight: 400; color: #666666;}
    .result-band {display: inline-block; margin-top: .4rem; padding: .15rem .6rem; border-radius: 999px;
                  background: #eaf2fd; color: #1757ac; font-size: .85rem; font-weight: 600;}
    .scale {position: relative; height: 10px; border-radius: 5px; margin: 1rem 0 .3rem 0;
            background: linear-gradient(90deg, #cce3fd 0%, #6aabf1 50%, #1757ac 100%);}
    .scale .tick {position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px;
                  background: #191919; border: 2px solid #ffffff; box-sizing: content-box; transform: translateX(-50%);}
    .scale-labels {display: flex; justify-content: space-between; color: #666666; font-size: .78rem;}
    div[data-testid="stMetric"] {background: #f6f8fb; border: 1px solid #e3e8ef; border-radius: 12px; padding: .8rem 1rem;}
    div[data-testid="stMetricLabel"] p {color: #666666;}
    .stTabs [data-baseweb="tab"] {font-size: 1rem; padding: .6rem 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🌍 Global Health Systems AI</h1>
      <p>Estimate a country's <b>Universal Health Coverage (UHC) service coverage index</b> (0–100, WHO / World Bank)
      from six national indicators, using a machine-learning model trained on 193 countries, 2000–2023.</p>
    </div>
    """,
    unsafe_allow_html=True,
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
metrics = bundle["metrics"].copy()
selected_test = metrics.loc[(metrics["model"] == metadata["selected_model"]) & (metrics["split"] == "test")].iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Countries", f"{metadata['n_countries']}")
k2.metric("Country-years", f"{metadata['n_rows']:,}")
k3.metric("Typical error", f"± {selected_test['mae']:.1f} pts", help="Mean absolute error (index points) on the 39 test countries the model never saw.")
k4.metric("Test R²", f"{selected_test['r2']:.2f}", help=f"Share of variation explained on the 39 unseen test countries. Model: {metadata['selected_model']}")

with st.expander("How to use this app"):
    st.markdown(
        "1. **Pick a country** in the sidebar to fill the inputs with its latest values, or keep *Custom inputs*.\n"
        "2. **Change any input** (for example health expenditure or hospital beds) and click **Estimate UHC coverage**. "
        "For a chosen country, the app also shows the observed index, its trend, and whether the model saw that country in training.\n"
        "3. Open **Model performance** to see how accurate the models are on countries they never saw, "
        "and **Data & caveats** for sources, definitions, missing data and limits."
    )

with st.sidebar:
    st.header("Explore a country")
    countries = panel[["country_code", "country_name"]].drop_duplicates().sort_values("country_name")
    country_label = st.selectbox(
        "Fill the inputs with a country's data",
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
    elif selected_code:
        st.warning("This economy has no UHC index in the data, so the inputs start at the median.")
    st.divider()
    st.markdown("**About the model**")
    st.caption(
        f"{metadata['selected_model']}, chosen over Ridge regression and a random forest by validation error. "
        f"Trained on {metadata['n_rows']:,} country-years from {metadata['n_countries']} countries."
    )
    st.caption("Data: World Bank WDI and WHO UHC dataset.")

tab_predict, tab_performance, tab_data = st.tabs(["🔮 Predict", "📊 Model performance", "📚 Data & caveats"])

with tab_predict:
    median_columns = list(FEATURE_LABELS)
    medians = panel[median_columns].median()
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("#### Country profile")
        if selected_row is not None:
            note = f"{selected_row['country_name']}, {int(selected_row['year'])} (latest year with a UHC index)."
            if carried:
                note += " Latest earlier report used for " + ", ".join(
                    f"{FEATURE_LABELS[column]} ({year})" for column, year in carried.items()) + "."
            never = [label for column, label in FEATURE_LABELS.items() if pd.isna(selected_row.get(column))]
            if never:
                note += f" Never reported, set to the median of all countries: {', '.join(never)}."
            st.caption(note)
        else:
            st.caption("Custom inputs: every box starts at the median across all countries and years.")
        with st.form("prediction_form", border=True):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Economy and population**")
                gdp = st.number_input("GDP per capita (current US$)", min_value=0.0, value=_default_value(selected_row, "NY.GDP.PCAP.CD", medians["NY.GDP.PCAP.CD"]), step=100.0, format="%.0f")
                population = st.number_input("Population", min_value=1.0, value=_default_value(selected_row, "SP.POP.TOTL", medians["SP.POP.TOTL"]), step=100000.0, format="%.0f")
                urban = st.number_input("Urban population (%)", min_value=0.0, max_value=100.0, value=_default_value(selected_row, "SP.URB.TOTL.IN.ZS", medians["SP.URB.TOTL.IN.ZS"]), step=0.5, format="%.1f")
            with c2:
                st.markdown("**Health system**")
                life = st.number_input("Life expectancy (years)", min_value=20.0, max_value=100.0, value=_default_value(selected_row, "SP.DYN.LE00.IN", medians["SP.DYN.LE00.IN"]), step=0.1, format="%.1f")
                health = st.number_input("Current health expenditure (% of GDP)", min_value=0.0, max_value=30.0, value=_default_value(selected_row, "SH.XPD.CHEX.GD.ZS", medians["SH.XPD.CHEX.GD.ZS"]), step=0.1, format="%.1f")
                beds = st.number_input("Hospital beds per 1,000 people", min_value=0.0, max_value=30.0, value=_default_value(selected_row, "SH.MED.BEDS.ZS", medians["SH.MED.BEDS.ZS"]), step=0.1, format="%.1f")
            submitted = st.form_submit_button("Estimate UHC coverage", type="primary", use_container_width=True)

    prediction = float(model.predict(_feature_row(gdp, population, life, health, urban, beds))[0])
    latest_year = int(panel.loc[panel["target_uhc_index"].notna(), "year"].max())
    latest = panel.loc[(panel["year"] == latest_year) & panel["target_uhc_index"].notna(), "target_uhc_index"]
    share_below = 100 * (latest < prediction).mean()

    with right:
        st.markdown("#### Estimate")
        position = min(max(prediction, 0), 100)
        st.markdown(
            f"""
            <div class="result-card">
              <div class="result-label">Estimated UHC service coverage index</div>
              <div class="result-value">{prediction:.1f} <span>/ 100</span></div>
              <div class="result-band">{coverage_band(prediction)}</div>
              <div class="scale"><div class="tick" style="left:{position}%"></div></div>
              <div class="scale-labels"><span>0</span><span>50</span><span>100</span></div>
              <div class="result-label" style="margin-top:.8rem">Higher than {share_below:.0f}% of countries in {latest_year}.
              Typical error for an unseen country: ± {selected_test['mae']:.1f} points.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if selected_row is not None:
            actual = float(selected_row["target_uhc_index"])
            year = int(selected_row["year"])
            split_codes = metadata.get("split_country_codes", {})
            if selected_code in split_codes.get("test", []):
                seen = "🧪 **Test country**: the model never saw it during training or model selection, so this is a fair check."
            elif selected_code in split_codes.get("validation", []):
                seen = "🔎 **Validation country**: used to choose the model, then included in the final fit."
            else:
                seen = "📘 **Training country**: the model has already seen its data, so the gap is not a fair test of accuracy."
            st.markdown(f"**Observed in {year}: {actual:.1f}** &nbsp;·&nbsp; difference {prediction - actual:+.1f} points")
            st.caption(seen)

    if selected_row is not None:
        st.markdown(f"#### {selected_row['country_name']}: observed UHC index over time")
        history = observed_rows[["year", "target_uhc_index"]].rename(columns={"target_uhc_index": "UHC index"})
        history["Series"] = "Observed"
        estimate = pd.DataFrame({"year": [int(selected_row["year"])], "UHC index": [round(prediction, 1)], "Series": ["Model estimate"]})
        color = alt.Scale(domain=["Observed", "Model estimate"], range=[BLUE, ORANGE])
        x = alt.X("year:Q", title=None, axis=alt.Axis(format="d", tickMinStep=1))
        y = alt.Y("UHC index:Q", title="UHC index", scale=alt.Scale(domain=[0, 100]))
        line = alt.Chart(history).mark_line(strokeWidth=2, color=BLUE).encode(x=x, y=y)
        dots = alt.Chart(history).mark_circle(size=60, color=BLUE, stroke="white", strokeWidth=2).encode(
            x=x, y=y, color=alt.Color("Series:N", scale=color),
            tooltip=[alt.Tooltip("year:Q", title="Year", format="d"), alt.Tooltip("UHC index:Q", format=".1f")])
        est = alt.Chart(estimate).mark_point(shape="diamond", size=220, filled=True, stroke="white", strokeWidth=2).encode(
            x=x, y=y, color=alt.Color("Series:N", scale=color),
            tooltip=[alt.Tooltip("year:Q", title="Year", format="d"), alt.Tooltip("UHC index:Q", title="Model estimate", format=".1f")])
        label = alt.Chart(estimate).mark_text(align="left", dx=12, color=INK, fontSize=12).encode(
            x=x, y=y, text=alt.Text("UHC index:Q", format=".1f"))
        st.altair_chart(_style((line + dots + est + label).properties(height=260)), use_container_width=True)

    st.info(
        "This is a prediction from associations between countries, not a causal effect. "
        "Changing an input shows what the model associates with that profile, not what a policy change would achieve.",
        icon="ℹ️",
    )
    with st.expander("What the model sees"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Input": ["GDP per capita", "Population", "Life expectancy", "Health expenditure", "Urban population", "Hospital beds"],
                    "Transformation": ["log", "log", "none", "none", "none", "none"],
                    "If missing": ["Training median + missing flag"] * 6,
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

with tab_performance:
    st.markdown("#### How accurate is the model on countries it has never seen?")
    st.write(
        "Each country is in exactly one of three groups: **training** (60%), **validation** (20%, used to pick the model) "
        "and **test** (20%, used once at the end). The baseline always predicts the average."
    )
    show = metrics.copy()
    show["model"] = show["model"].replace({"Baseline mean": "Baseline (average)"})
    show["split"] = show["split"].str.capitalize()
    order = ["Baseline (average)", "Ridge", "Random forest", "Gradient boosting"]
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.markdown("**Error by model** (RMSE, index points; lower is better)")
        bars = alt.Chart(show).mark_bar(cornerRadiusEnd=4, height=14).encode(
            y=alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
            yOffset=alt.YOffset("split:N", sort=["Validation", "Test"]),
            x=alt.X("rmse:Q", title="RMSE"),
            color=alt.Color("split:N", scale=alt.Scale(domain=["Validation", "Test"], range=[BLUE, ORANGE])),
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("split:N", title="Group"),
                     alt.Tooltip("rmse:Q", title="RMSE", format=".2f"), alt.Tooltip("mae:Q", title="MAE", format=".2f"),
                     alt.Tooltip("r2:Q", title="R²", format=".3f")],
        )
        text = bars.mark_text(align="left", dx=4, color=INK, fontSize=11).encode(text=alt.Text("rmse:Q", format=".1f"), color=alt.value(INK))
        st.altair_chart(_style((bars + text).properties(height=300)), use_container_width=True)
    with p2:
        st.markdown("**Which inputs matter most** (rise in test RMSE when an input is shuffled)")
        importance = bundle["importance"].copy()
        importance["Input"] = importance["feature"].map(MODEL_FEATURE_NAMES)
        imp = alt.Chart(importance).mark_bar(cornerRadiusEnd=4, height=18, color=BLUE).encode(
            y=alt.Y("Input:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("importance_mean:Q", title="Increase in RMSE (points)"),
            tooltip=[alt.Tooltip("Input:N"), alt.Tooltip("importance_mean:Q", title="Increase in RMSE", format=".2f"),
                     alt.Tooltip("importance_std:Q", title="SD over 10 shuffles", format=".2f")],
        )
        imp_text = imp.mark_text(align="left", dx=4, color=INK, fontSize=11).encode(text=alt.Text("importance_mean:Q", format=".1f"))
        st.altair_chart(_style((imp + imp_text).properties(height=300)), use_container_width=True)

    st.markdown("**All results**")
    table = show.rename(columns={"model": "Model", "split": "Group", "rmse": "RMSE", "mae": "MAE", "r2": "R²",
                                 "n_rows": "Country-years", "n_countries": "Countries"})
    st.dataframe(table.round({"RMSE": 2, "MAE": 2, "R²": 3}), hide_index=True, use_container_width=True)
    split_table = pd.DataFrame({"Countries": metadata["split_countries"], "Country-years": metadata["split_rows"]})
    split_table.index = split_table.index.str.capitalize()
    st.caption(f"Selection rule: {metadata['selection_rule']}")
    st.dataframe(split_table, use_container_width=False)

with tab_data:
    st.markdown("#### Sources and definitions")
    st.write(
        "The target is the World Bank WDI series `SH_UHC_SCI`, sourced from the WHO Universal Health Coverage dataset. "
        "It summarizes coverage of 14 essential health services across four areas (reproductive, maternal, newborn and child health; "
        "infectious diseases; noncommunicable diseases; service capacity and access) on a 0–100 scale."
    )
    display_quality = quality[["label", "code", "unit", "min_year", "max_year", "n_countries", "panel_completeness_pct"]].rename(
        columns={"label": "Indicator", "code": "Code", "unit": "Unit", "min_year": "From", "max_year": "To",
                 "n_countries": "Countries", "panel_completeness_pct": "Complete (%)"})
    st.dataframe(
        display_quality, hide_index=True, use_container_width=True,
        column_config={"From": st.column_config.NumberColumn(format="%d"), "To": st.column_config.NumberColumn(format="%d"), "Complete (%)": st.column_config.ProgressColumn("Complete (%)", min_value=0, max_value=100, format="%.0f%%")},
    )
    st.markdown("#### Cleaning and missing data")
    st.markdown(
        "- Only the 217 World Bank economies are kept. Regional and income-group aggregates such as “World” or “Sub-Saharan Africa” are "
        "dropped, because they are averages of countries rather than countries. 193 countries have a UHC index.\n"
        "- GDP per capita and population are log-transformed.\n"
        "- Missing inputs are filled with the **training-set** median, and the model gets a flag saying the value was missing. "
        "Hospital beds are the least complete input."
    )
    st.markdown("#### Limitations")
    st.markdown(
        "- These are associations between countries, not causal effects.\n"
        "- Life expectancy is the strongest predictor, but it is partly a *result* of health coverage, so it is a marker of "
        "health-system performance rather than a lever.\n"
        "- Years from the same country are strongly correlated, so the data contain less independent information than the row count suggests.\n"
        "- Omitted variables, reporting differences and measurement error all limit interpretation."
    )
    with st.expander("Data dictionary"):
        st.dataframe(dictionary[["name", "code", "role", "unit", "definition", "missingness_policy"]], hide_index=True, use_container_width=True)
    if MANIFEST_PATH.exists():
        with st.expander("Download record"):
            st.json(pd.read_json(MANIFEST_PATH, typ="series").to_dict())
