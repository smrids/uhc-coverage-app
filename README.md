# Global Health Systems AI: predicting UHC service coverage

**Video demo:** [Watch on Google Drive](https://drive.google.com/file/d/1IGoq-8WFgNgQS64uukjtFhT5cvtoX2Sf/view?usp=share_link)  
**Live app:** https://uhc-coverage.streamlit.app · **Code:** https://github.com/smrids/uhc-coverage-app

A Streamlit app that estimates a country's **Universal Health Coverage (UHC) service coverage index** (0–100, WHO/World Bank) from six country indicators: GDP per capita, population, life expectancy, health spending (% of GDP), urban population (%) and hospital beds per 1,000. I trained and compared three machine-learning models (Ridge regression, random forest and gradient boosting) on 4,632 country-years (193 countries, 2000–2023).

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The data snapshot and trained model are included, so the app runs without internet. To rebuild them, run `python scripts/download_data.py` (World Bank API) and then `python scripts/train_model.py`. To run the checks, use `python -m pytest`.

## How to use it

1. **Pick a country** in the sidebar. The inputs fill with its values for the latest year that has a UHC index. Or keep *Custom inputs*, which start at the median across countries.
2. **Change any input** and click **Estimate UHC coverage**. For a chosen country, the app also shows the observed index and says whether that country was in the training, validation or test set.
3. **Model performance** tab: error for each model on countries it never saw, plus which inputs matter most.
4. **Data & caveats** tab: definitions, sources, missing data and limitations.

## Data and cleaning

- All data come from the World Bank WDI API. The target `SH_UHC_SCI` comes from the WHO UHC dataset.
- Regional and income-group aggregates ("World", "Sub-Saharan Africa", "OECD members", …) are **removed**, because they are averages of countries rather than countries. That leaves the 217 World Bank economies, 193 of which have a UHC index.
- GDP and population are log-transformed.
- Hospital beds are missing for 36% of rows; health spending for 2%; GDP for 1%. Missing values are filled with the **training-set** median, and the model gets a flag saying the value was missing.

## Method and results

- Countries are split **60/20/20 into training, validation and test sets**. Each country is in only one set, so the model is always tested on countries it has never seen.
- The model with the lowest validation error is chosen. The test set is used only once, at the end.

| Test set (39 unseen countries) | RMSE | MAE | R² |
|---|---|---|---|
| Predict the average (baseline) | 18.3 | 15.3 | 0.00 |
| Ridge regression | 8.9 | 7.4 | 0.76 |
| Random forest | 8.3 | 6.1 | 0.79 |
| **Gradient boosting (selected)** | **8.1** | **6.2** | **0.80** |

The selected model is typically about 6 index points off for a country it has never seen, compared with 15 for the baseline. Life expectancy and GDP per capita are by far the most important inputs.

**Limitations.** These are associations between countries, not causal effects: raising an input in the app does not mean coverage would rise. Life expectancy is partly a *result* of health coverage, so it acts as a marker of health-system performance rather than a lever. Years from the same country are strongly correlated, so 4,632 rows contain much less independent information than the number suggests.

## Files

| Path | Contents |
|---|---|
| `app.py` | Streamlit app (prediction, model performance, data & caveats) |
| `.streamlit/config.toml` | App color theme |
| `src/data_pipeline.py` | Downloads indicators, removes aggregates, builds the panel and quality reports |
| `src/modeling.py` | Features, country-grouped splits, model comparison, saved model |
| `scripts/` | `download_data.py` and `train_model.py` |
| `data/processed/` | Country-year data snapshot (CSV) |
| `data/metadata/` | Data dictionary, completeness report, indicator definitions, download record |
| `models/` | Trained model (`uhc_pipeline.joblib`), metrics, feature importance, split details |
| `tests/` | Checks for no aggregates, no country overlap between splits, and a working prediction |
