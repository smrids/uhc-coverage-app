"""Train the leakage-aware grouped model bundle."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling import train_and_save  # noqa: E402


if __name__ == "__main__":
    metadata = train_and_save(
        ROOT / "data/processed/uhc_country_year_panel.csv",
        ROOT / "models/uhc_pipeline.joblib",
        ROOT / "models/training_metadata.json",
    )
    print(f"Selected model: {metadata['selected_model']}")
