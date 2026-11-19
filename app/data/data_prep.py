import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split


load_dotenv()

TARGET_COLUMN = os.getenv("TARGET_COLUMN", "target")
DEFAULT_TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
DEFAULT_RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))


def load_data(file_path):
    if not file_path:
        raise ValueError("Ścieżka do pliku CSV nie może być pusta")

    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("Plik CSV jest pusty")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Brak kolumny docelowej: {TARGET_COLUMN}")

    return df


def prepare_data(df, test_size=DEFAULT_TEST_SIZE, seed=DEFAULT_RANDOM_SEED):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df musi być obiektem pandas.DataFrame")
    if df.empty:
        raise ValueError("DataFrame jest pusty")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Brak kolumny docelowej: {TARGET_COLUMN}")
    if not 0 < test_size < 1:
        raise ValueError("test_size musi być w przedziale (0, 1)")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
