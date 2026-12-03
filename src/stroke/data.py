"""
Run from the repo root:
    python -m stroke.data
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
SPLIT_FILE = ROOT / "splits" / "split.csv"

TARGET = "stroke"
BMI_CAP = 60.0
TEST_SIZE = 0.25
SEED = 42


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the step-2 decisions. Keeps `id` so rows can be traced."""
    df = df[df["gender"] != "Other"].copy()           # 1 row
    df["bmi_missing"] = df["bmi"].isna().astype(int)  # missingness is informative
    df["bmi"] = df["bmi"].clip(upper=BMI_CAP)         # 13 rows above 60
    return df.reset_index(drop=True)


def load_clean(path: Path = RAW) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified split; returns a table of id -> 'train' / 'test'."""
    train_ids, test_ids = train_test_split(
        df["id"], test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    return pd.concat([
        pd.DataFrame({"id": train_ids, "split": "train"}),
        pd.DataFrame({"id": test_ids, "split": "test"}),
    ]).sort_values("id").reset_index(drop=True)


def load_split(path: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cleaned data divided by the saved split file (the single source of truth)."""
    df = load_clean(path)
    split = pd.read_csv(SPLIT_FILE)
    df = df.merge(split, on="id", how="inner", validate="one_to_one")
    train = df[df["split"] == "train"].drop(columns="split").reset_index(drop=True)
    test = df[df["split"] == "test"].drop(columns="split").reset_index(drop=True)
    return train, test


def main() -> None:
    df = load_clean()
    split = make_split(df)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    split.to_csv(SPLIT_FILE, index=False)

    train, test = load_split()
    for name, part in [("train", train), ("test", test)]:
        print(f"{name:5s} rows={len(part):5d} strokes={part[TARGET].sum():4d} "
              f"rate={part[TARGET].mean() * 100:.2f}%")
    print(f"\nWrote {SPLIT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()