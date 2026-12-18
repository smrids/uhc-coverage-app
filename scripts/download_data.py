"""Download and validate the official World Bank/WHO UHC snapshot."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import write_snapshot  # noqa: E402


if __name__ == "__main__":
    panel = write_snapshot(ROOT / "data")
    print(f"Downloaded {len(panel):,} rows and {panel['country_code'].nunique():,} countries.")
