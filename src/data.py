"""Load, validate and split the AI4I 2020 dataset."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(config.FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if df[config.FEATURES + [config.TARGET]].isna().any().any():
        raise ValueError("Dataset contains missing values")
    return df


def split_data(df: pd.DataFrame):
    """Stratified hold-out split. Only the whitelisted features are kept."""
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED
    )
