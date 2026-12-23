import numpy as np
import pandas as pd

from forecast_scoring import quantile_score, fz0_score


def evaluate_forecasts(forecasts):
    required = {
        "Observation", "Model", "Confidence",
        "Actual Loss (return)", "VaR (return)",
        "ES (return)", "GARCH Convergence Flag",
    }

    if forecasts.empty or not required.issubset(forecasts.columns):
        raise ValueError("Incomplete forecast dataset")

    data = forecasts.copy()

    keys = ["Confidence", "Model", "Observation"]

    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Missing or duplicate forecast keys")

    if data["Model"].astype(str).str.strip().eq("").any():
        raise ValueError("Missing model name")

    for column in [
        "Observation", "Confidence", "Actual Loss (return)",
        "VaR (return)", "ES (return)"
    ]:
        data[column] = pd.to_numeric(data[column], errors="raise")

        if not np.isfinite(data[column]).all():
            raise ValueError(f"Nonfinite values: {column}")

    if data.duplicated(keys).any():
        raise ValueError("Duplicate forecast keys")

    if not data["Confidence"].between(0, 100, inclusive="neither").all():
        raise ValueError("Invalid confidence")

    groups = data.groupby(["Confidence", "Model"])

    if len(groups) != (
        data["Confidence"].nunique() * data["Model"].nunique()
    ):
        raise ValueError("Missing model-confidence combination")

    reference = None
    summaries = []
    scored = []

    for (confidence, model), group in groups:
        group = group.sort_values("Observation").copy()

        observations = group["Observation"].to_numpy()
        losses = group["Actual Loss (return)"].to_numpy()
        var = group["VaR (return)"].to_numpy()
        es = group["ES (return)"].to_numpy()

        if np.any(observations != np.floor(observations)):
            raise ValueError("Noninteger observation index")

        if np.any(np.diff(observations) != 1):
            raise ValueError("Missing forecast observations")

        if reference is None:
            reference = (observations, losses)

        elif not (
            np.array_equal(observations, reference[0])
            and np.array_equal(losses, reference[1])
        ):
            raise ValueError("Forecast samples do not align")

        if np.any(es < var):
            raise ValueError("Incoherent VaR and ES forecasts")

        flags = pd.to_numeric(
            group["GARCH Convergence Flag"], errors="raise"
        )

        if str(model).startswith("GARCH") and flags.isna().any():
            raise ValueError("Missing GARCH convergence flag")

        present_flags = flags.dropna().to_numpy()

        if not np.isfinite(present_flags).all():
            raise ValueError("Invalid convergence flag")

        failures = int(flags.fillna(0).ne(0).sum())

        qloss = quantile_score(losses, var, confidence)

        if not np.isfinite(qloss).all():
            raise ValueError("Nonfinite quantile score")

        eligible = bool(np.all(var > 0))

        joint = (
            fz0_score(losses, var, es, confidence)
            if eligible
            else np.full(len(group), np.nan)
        )

        var_status = (
            "UNRELIABLE FIT" if failures else "EVALUABLE"
        )

        joint_status = (
            "UNRELIABLE FIT" if failures
            else "EVALUABLE" if eligible
            else "NOT EVALUABLE"
        )

        group["Quantile Score"] = qloss
        group["FZ0 Score"] = joint

        scored.append(group)

        summaries.append({
            "Model": model,
            "Confidence": confidence,
            "Observations": len(group),
            "Mean Quantile Score": qloss.mean(),
            "Mean FZ0 Score": joint.mean(),
            "Nonconverged Forecasts": failures,
            "VaR Score Status": var_status,
            "FZ0 Score Status": joint_status,
        })

    summary = pd.DataFrame(summaries)

    for metric, status, rank in [
        ("Mean Quantile Score", "VaR Score Status", "VaR Rank"),
        ("Mean FZ0 Score", "FZ0 Score Status", "FZ0 Rank"),
    ]:
        summary[rank] = np.nan
        valid = summary[status].eq("EVALUABLE")

        summary.loc[valid, rank] = (
            summary.loc[valid]
            .groupby("Confidence")[metric]
            .rank(method="min", ascending=True)
        )

    return summary, pd.concat(scored, ignore_index=True)


if __name__ == "__main__":
    forecasts = pd.read_csv("advanced_backtest_forecasts.csv")

    summary, scored = evaluate_forecasts(forecasts)

    print("\n--- AXIOM FORECAST PERFORMANCE ---\n")
    print(summary.to_string(index=False))
    print(f"\nScored forecast records: {len(scored):,}")
