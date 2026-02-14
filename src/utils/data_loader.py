"""
Data loading utilities. Single source of truth for reading the
Phase 1 dataset so notebooks and scripts stay consistent.
"""
import pandas as pd

from src.config import DATA_DIR


def load_events(filename: str = "email_engagement_events.parquet") -> pd.DataFrame:
    """Load the raw engagement events dataset."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run notebook 01_generate_data.ipynb first."
        )
    return pd.read_parquet(path)


def load_engineered(filename: str = "engineered_features.parquet") -> pd.DataFrame:
    """Load the feature-engineered dataset."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run notebook 03_feature_engineering.ipynb first."
        )
    return pd.read_parquet(path)
