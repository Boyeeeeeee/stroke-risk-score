"""
1. Ablation: refit the two black-box baselines with the "BMI not recorded"
   signal neutralised (set to 0 for everyone), to test how much of their edge
   comes from that data-collection artefact.
2. For every model's test-set probabilities:
   - discrimination: AUROC, AUPRC
   - overall accuracy of probabilities: Brier score
   - calibration: observed/expected ratio and calibration slope
   - 95% bootstrap CIs (2,000 resamples of test patients)
   - paired bootstrap AUROC difference against the clinical points score
3. Figures: calibration curves and decision curves (net benefit).

Run from the repo root:
    python -m stroke.evaluate
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from stroke.baselines import PRED_DIR, fit_one, model_specs
from stroke.data import ROOT, SEED, TARGET, load_split

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
N_BOOT = 2000
REFERENCE = "points_clinical"
MODELS = {
    "age_only": "Age only (logistic)",
    "points_clinical": "Points score, clinical",
    "points_full": "Points score, full",
    "logreg": "Logistic regression",
    "hgb": "Gradient boosting",
    "logreg_no_bmimiss": "Logistic regression, no BMI-missing",
    "hgb_no_bmimiss": "Gradient boosting, no BMI-missing",
}
THRESHOLDS = np.linspace(0.01, 0.30, 59)


def run_ablation() -> None:
    """Refit logreg and hgb with bmi_missing set to 0 for every patient."""
    train, test = load_split()
    train["bmi_missing"] = 0
    test["bmi_missing"] = 0
    for name in ["logreg", "hgb"]:
        pipe, cols, grid = model_specs()[name]
        search = fit_one(pipe, cols, grid, train)
        pd.DataFrame({
            "id": test["id"], "y_true": test[TARGET],
            "p_stroke": search.predict_proba(test[cols])[:, 1],
        }).to_csv(PRED_DIR / f"{name}_no_bmimiss.csv", index=False)


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of a logistic fit of the outcome on logit(p); 1 = perfect, <1 = too extreme."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return LogisticRegression(C=1e6, max_iter=1000).fit(logit, y).coef_[0, 0]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auroc": roc_auc_score(y, p),
        "auprc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "o_e": y.sum() / p.sum(),
        "cal_slope": calibration_slope(y, p),
    }


def bootstrap(preds: dict, y: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same resampled patients for every model, so differences are paired."""
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    idx = [i for i in idx if 0 < y[i].sum() < len(i)]

    rows, diffs = [], []
    ref_auc = np.array([roc_auc_score(y[i], preds[REFERENCE][i]) for i in idx])
    for name, p in preds.items():
        point = metrics(y, p)
        boots = pd.DataFrame([metrics(y[i], p[i]) for i in idx])
        row = {"model": MODELS[name]}
        for m, v in point.items():
            lo, hi = np.percentile(boots[m], [2.5, 97.5])
            row[m] = f"{v:.3f} ({lo:.3f}–{hi:.3f})" if m != "brier" else f"{v:.4f} ({lo:.4f}–{hi:.4f})"
        rows.append(row)
        if name != REFERENCE:
            d = boots["auroc"].to_numpy() - ref_auc
            lo, hi = np.percentile(d, [2.5, 97.5])
            diffs.append({"model": MODELS[name],
                          "auroc_minus_clinical_score": f"{d.mean():+.3f} ({lo:+.3f} to {hi:+.3f})",
                          "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def net_benefit(y: np.ndarray, p: np.ndarray, t: float) -> float:
    treat = p >= t
    n = len(y)
    tp = (treat & (y == 1)).sum() / n
    fp = (treat & (y == 0)).sum() / n
    return tp - fp * t / (1 - t)


def plot_calibration(preds: dict, y: np.ndarray, names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 0.35], [0, 0.35], "k--", lw=1, label="Perfect calibration")
    for name in names:
        p = preds[name]
        bins = pd.qcut(p, q=8, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).mean()
        ax.plot(g["p"], g["y"], "o-", label=MODELS[name])
    ax.set_xlabel("Predicted stroke risk")
    ax.set_ylabel("Observed stroke rate")
    ax.set_title("Calibration on the test set (quantile bins)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=150)
    plt.close(fig)


def plot_decision_curves(preds: dict, y: np.ndarray, names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    prev = y.mean()
    ax.plot(THRESHOLDS * 100, [prev - (1 - prev) * t / (1 - t) for t in THRESHOLDS],
            color="grey", lw=1, label="Treat all")
    ax.axhline(0, color="black", lw=1, label="Treat none")
    for name in names:
        ax.plot(THRESHOLDS * 100, [net_benefit(y, preds[name], t) for t in THRESHOLDS],
                label=MODELS[name])
    ax.set_ylim(-0.01, prev + 0.005)
    ax.set_xlabel("Risk threshold for acting (%)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curves on the test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "decision_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    run_ablation()
    frames = {n: pd.read_csv(PRED_DIR / f"{n}.csv").sort_values("id") for n in MODELS}
    ids = frames[REFERENCE]["id"].to_numpy()
    for n, f in frames.items():
        assert (f["id"].to_numpy() == ids).all(), f"{n}: patients do not match"
    y = frames[REFERENCE]["y_true"].to_numpy()
    preds = {n: f["p_stroke"].to_numpy() for n, f in frames.items()}

    table, diffs = bootstrap(preds, y)
    table.to_csv(RESULTS / "test_metrics.csv", index=False)
    diffs.to_csv(RESULTS / "test_auroc_vs_clinical_score.csv", index=False)

    FIG.mkdir(parents=True, exist_ok=True)
    main_models = ["age_only", "points_clinical", "points_full", "logreg", "hgb"]
    plot_calibration(preds, y, ["points_clinical", "logreg", "hgb"])
    plot_decision_curves(preds, y, main_models)

    nb = pd.DataFrame({MODELS[n]: [net_benefit(y, preds[n], t) for t in (0.05, 0.10, 0.20)]
                       for n in main_models}, index=["5%", "10%", "20%"]).T.round(4)
    nb.to_csv(RESULTS / "test_net_benefit.csv")

    pd.set_option("display.width", 200)
    print(f"Test set: {len(y)} patients, {y.sum()} strokes, {len(preds)} models\n")
    print(table.to_string(index=False))
    print("\nAUROC difference vs clinical points score (paired bootstrap):")
    print(diffs.to_string(index=False))
    print("\nNet benefit at risk thresholds (treat-all at 5%: "
          f"{y.mean() - (1 - y.mean()) * 0.05 / 0.95:.4f}):")
    print(nb.to_string())
    print("\nWrote results/test_metrics.csv, test_auroc_vs_clinical_score.csv, "
          "test_net_benefit.csv, figures/calibration.png, figures/decision_curves.png")


if __name__ == "__main__":
    main()