
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
OUT = ROOT / "results"
FIG = OUT / "figures"


def load_raw(path: Path = RAW) -> pd.DataFrame:
    """Load the CSV exactly as shipped ("N/A" in bmi becomes NaN)."""
    return pd.read_csv(path)


def rate_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Count and stroke rate for each level of a column."""
    t = df.groupby(col, observed=True)["stroke"].agg(n="size", strokes="sum", rate="mean")
    t["rate"] = (t["rate"] * 100).round(1)
    return t.rename(columns={"rate": "rate_%"})


def audit(df: pd.DataFrame) -> dict:
    """Data-quality numbers worth knowing before any modelling."""
    bmi_missing = df["bmi"].isna()
    kids = df["age"] < 18
    return {
        "rows": len(df),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "strokes": int(df["stroke"].sum()),
        "stroke_rate_%": round(df["stroke"].mean() * 100, 2),
        "bmi_missing": int(bmi_missing.sum()),
        "stroke_rate_bmi_missing_%": round(df.loc[bmi_missing, "stroke"].mean() * 100, 1),
        "stroke_rate_bmi_present_%": round(df.loc[~bmi_missing, "stroke"].mean() * 100, 1),
        "bmi_over_60": int((df["bmi"] > 60).sum()),
        "smoking_unknown": int((df["smoking_status"] == "Unknown").sum()),
        "smoking_unknown_under_18": int(((df["smoking_status"] == "Unknown") & kids).sum()),
        "gender_other": int((df["gender"] == "Other").sum()),
        "patients_under_18": int(kids.sum()),
        "strokes_under_18": int(df.loc[kids, "stroke"].sum()),
        "strokes_under_40": int(df.loc[df["age"] < 40, "stroke"].sum()),
        "non_integer_ages": int((df["age"] % 1 != 0).sum()),
    }


def make_figures(df: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)

    # 1. Stroke rate by age band
    bands = pd.cut(df["age"], [0, 18, 40, 50, 60, 70, 80, 90], right=False)
    r = df.groupby(bands, observed=True)["stroke"].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(b) for b in r.index], r.values, color="#4C72B0")
    ax.set_xlabel("Age band (years)")
    ax.set_ylabel("Stroke rate (%)")
    ax.set_title("Stroke rate rises steeply with age")
    fig.tight_layout()
    fig.savefig(FIG / "stroke_rate_by_age.png", dpi=150)
    plt.close(fig)

    # 2. Glucose and BMI distributions by outcome
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["avg_glucose_level", "bmi"]):
        for label, colour in [(0, "#4C72B0"), (1, "#DD8452")]:
            ax.hist(df.loc[df["stroke"] == label, col].dropna(), bins=40,
                    density=True, alpha=0.6, color=colour,
                    label="stroke" if label else "no stroke")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend()
    fig.suptitle("Glucose (bimodal) and BMI by outcome")
    fig.tight_layout()
    fig.savefig(FIG / "glucose_bmi_by_outcome.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_raw()
    a = audit(df)
    make_figures(df)

    lines = ["# EDA and data-quality audit", "", "## Audit", ""]
    lines += [f"- {k}: {v}" for k, v in a.items()]
    for col in ["hypertension", "heart_disease", "gender", "ever_married",
                "work_type", "Residence_type", "smoking_status"]:
        lines += ["", f"## Stroke rate by {col}", "", rate_table(df, col).to_markdown()]

    OUT.mkdir(exist_ok=True)
    (OUT / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    for k, v in a.items():
        print(f"{k:28s} {v}")
    print("\nWrote results/eda_summary.md and results/figures/")


if __name__ == "__main__":
    main()