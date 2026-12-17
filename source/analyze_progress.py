"""Rebuild the development tables and audit from the shared 3-seed runs."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("clean", "timing", "volume", "tcp")
OUTAGES = CONDITIONS[1:]
TARGET = 0.01
KEYS = ["seed", "condition"]


def policy_row(masked, router, specialists, full_on_clean=False):
    routed = (*specialists, "clean") if full_on_clean else specialists
    use = router["condition"].isin(routed)
    rows = pd.concat([router.loc[use], masked.loc[~masked["condition"].isin(routed)]])
    if len(rows) != 12 or rows.duplicated(KEYS).any():
        raise ValueError("Expected four conditions on each of the three shared development splits.")
    by_condition = rows.groupby("condition")[["normal_fpr", "attack_recall"]].mean()
    return {
        "default_model": "full" if full_on_clean else "masked",
        "specialists": "+".join(specialists) or "none",
        "models_stored": 1 + len(specialists),
        "worst_condition": by_condition["attack_recall"].idxmin(),
        "min_condition_mean_recall": by_condition["attack_recall"].min(),
        "mean_condition_recall": by_condition["attack_recall"].mean(),
        "max_condition_mean_fpr": by_condition["normal_fpr"].max(),
        "max_seed_fpr": rows["normal_fpr"].max(),
        "seed_conditions_over_target": int((rows["normal_fpr"] > TARGET).sum()),
    }


def audit_training(common_path):
    spec = importlib.util.spec_from_file_location("shared_ids_experiments", common_path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    frame, numeric = common.load_data(common.DATA)
    rows = []
    for condition in CONDITIONS:
        unavailable = set() if condition == "clean" else set(common.GROUPS[condition])
        kept = [name for name in [*numeric, *common.CATEGORICAL] if name not in unavailable]
        hashes = pd.util.hash_pandas_object(frame[kept], index=False)
        for seed in common.SEEDS:
            fit, cal, dev = common.split_rows(frame, seed)
            if set(fit).intersection(cal) or set(fit).intersection(dev) or set(cal).intersection(dev):
                raise ValueError("The shared row splits overlap.")
            match = hashes.loc[dev].isin(hashes.loc[fit]).to_numpy()
            y = frame.loc[dev, "label"].to_numpy()
            rows.append({
                "seed": seed, "condition": condition, "n_development": len(dev),
                "n_development_matching_a_fit_vector_after_masking": int(match.sum()),
                "matching_fraction": float(match.mean()),
                "matching_normal_rows": int(np.sum(match & (y == 0))),
                "matching_attack_rows": int(np.sum(match & (y == 1))),
            })
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--common", type=Path, required=True, help="Path to the team's run.py")
    args = parser.parse_args()
    results = args.results
    selected = pd.read_csv(results / "merge" / "augmentation_selection.csv")
    fraction = float(selected.loc[selected["selected"], "fraction"].item())
    base = pd.read_csv(results / "masked" / "metrics.csv")
    masked = base.loc[(base["fraction"] == fraction) & (base["threshold_rule"] == "condition")]
    router = pd.read_csv(results / "router" / "metrics.csv")
    router = router.loc[router["model"] == "router"]
    audit = audit_training(args.common)
    if audit.loc[audit["condition"] == "clean", "matching_fraction"].any():
        raise ValueError("Complete raw feature vectors are shared between fit and development.")

    records = []
    for k in range(len(OUTAGES) + 1):
        for subset in combinations(OUTAGES, k):
            records.append(policy_row(masked, router, subset))
    budget = pd.DataFrame.from_records(records)
    budget["meets_mean_fpr_target"] = budget["max_condition_mean_fpr"] <= TARGET
    budget["best_at_budget"] = False
    for _, candidates in budget.groupby("models_stored"):
        eligible = candidates.loc[candidates["meets_mean_fpr_target"]]
        if len(eligible):
            first = eligible.sort_values(
                ["min_condition_mean_recall", "max_condition_mean_fpr", "specialists"],
                ascending=[False, True, True],
            ).index[0]
        else:
            first = candidates.sort_values(
                ["max_condition_mean_fpr", "min_condition_mean_recall", "specialists"],
                ascending=[True, False, True],
            ).index[0]
        budget.loc[first, "best_at_budget"] = True
    report_dir = results / "analysis"
    report_dir.mkdir(exist_ok=True)
    budget.to_csv(report_dir / "specialist_budget.csv", index=False)
    audit.to_csv(report_dir / "visible_vector_overlap.csv", index=False)
    print(f"Selected masked fraction: {fraction:.0%}")
    print("Best hybrid policy for each exact model budget (masked detector is the default):")
    print(budget.loc[budget["best_at_budget"]].to_string(index=False))
    print("Full router (full-feature model is the default):")
    print(policy_row(masked, router, OUTAGES, full_on_clean=True))
    print("Visible development rows matching a fitting vector after masking:")
    print(audit.groupby("condition")["matching_fraction"].agg(["mean", "max"]).to_string())


if __name__ == "__main__":
    main()

