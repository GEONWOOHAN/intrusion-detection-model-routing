"""Compare native NaN handling with median imputation on the fixed IDS development splits."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_han import read_common
from extra_development import measured_points, summaries


MODELS = ("full", "duplicate", "masked", "router")


def verify_representation(common, fitted, normal, numeric, impute):
    prep, model = fitted
    split = common.feature_view(normal.head(16), numeric, "tcp")
    matrix = prep.transform(split)
    positions = [numeric.index(col) for col in common.GROUPS["tcp"]]
    if not isinstance(matrix, np.ndarray) or not np.isnan(model.missing):
        raise ValueError("This comparison requires dense input and XGBoost's NaN missing sentinel.")
    sent = matrix[:, positions]
    if impute and not np.all(sent == 0):
        raise ValueError("Fit medians should map to explicit zeros after centering on these columns.")
    if not impute and not np.isnan(sent).all():
        raise ValueError("The native arm must preserve every masked entry as NaN.")


def score_seed(common, frame, numeric, seed, meta, fraction, impute):
    fit, cal, dev = common.split_rows(frame, seed)
    actual = {key: common.digest_indices(ids) for key, ids in
              (("fit", fit), ("cal", cal), ("development", dev))}
    if actual != meta["split_hashes"][str(seed)]:
        raise ValueError(f"Split mismatch for seed {seed}.")
    train = frame.loc[fit]
    normal = frame.loc[cal].loc[lambda rows: rows["label"].eq(0)]
    development = frame.loc[dev]
    params = {
        "seed": seed, "jobs": meta["jobs"], "trees": meta["trees"],
        "impute_numeric": impute, "sparse_output": False,
    }
    clean = common.train_model(train, numeric, **params)
    verify_representation(common, clean, normal, numeric, impute)
    results = []
    for condition in common.CONDITIONS:
        baseline = common.scores_for(clean, normal, development, numeric, condition)
        results.append(baseline.assign(seed=seed, model="full", fraction=0.0))
        routed = baseline
        if condition != "clean":
            available = [col for col in numeric if col not in common.GROUPS[condition]]
            specialist = common.train_model(train, available, **params)
            routed = common.scores_for(specialist, normal, development, available, condition)
        results.append(routed.assign(seed=seed, model="router", fraction=0.0))
    for role in ("duplicate", "masked"):
        extra, selected = common.augmenter(frame, fit, numeric, seed, fraction, masked=role == "masked")
        if common.digest_indices(selected) != meta["augmentation_hashes"][f"{seed}:{fraction:g}"]:
            raise ValueError(f"Augmentation rows changed for seed {seed}.")
        with_flags = train.assign(**dict.fromkeys(common.FLAGS, 1.0))
        columns = [*numeric, *common.FLAGS]
        fitted = common.train_model(
            with_flags, columns, extra=(extra, frame.loc[selected, "label"].to_numpy()), **params,
        )
        for condition in common.CONDITIONS:
            scores = common.scores_for(fitted, normal, development, numeric, condition, flags=True)
            results.append(scores.assign(seed=seed, model=role, fraction=fraction))
    return pd.concat(results, ignore_index=True)


def empirical_caps(scores, expected):
    records = []
    development = scores.loc[scores["partition"].eq("development")]
    keys = ["seed", "condition"]
    expected = expected.set_index(keys).sort_index()
    for key, group in development.groupby(keys, sort=False):
        rows = expected.loc[key]
        for name, subset in group.groupby("model", sort=False):
            paired = subset.set_index("row").reindex(rows["row"])
            if len(subset) != len(rows) or not np.array_equal(rows["label"], paired["label"]):
                raise ValueError(f"Development rows do not match in {name}, {key}.")
            for point in measured_points(paired["score"].to_numpy(), paired["label"].to_numpy()):
                records.append(dict(zip(keys, key, strict=True), model=name, **point))
    return pd.DataFrame(records)


def policy_summary(metrics):
    conditioned = metrics.loc[metrics["threshold_rule"].eq("condition")]
    complete = conditioned.loc[conditioned["model"].eq("router") & conditioned["condition"].eq("volume")]
    fallback = conditioned.loc[conditioned["model"].eq("masked") & conditioned["condition"].ne("volume")]
    two_models = pd.concat([complete, fallback]).assign(model="two_models")
    conditioned = pd.concat([conditioned, two_models])
    records = []
    for (preprocessing, policy), table in conditioned.groupby(["preprocessing", "model"], sort=False):
        means = table.groupby("condition")[["normal_fpr", "attack_recall"]].mean()
        records.append({
            "preprocessing": preprocessing, "policy": policy,
            "min_condition_mean_recall": means["attack_recall"].min(),
            "mean_condition_recall": means["attack_recall"].mean(),
            "max_condition_mean_fpr": means["normal_fpr"].max(),
            "max_seed_fpr": table["normal_fpr"].max(),
        })
    return pd.DataFrame(records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    common = read_common(args.common)
    research = Path(__file__).resolve().parent
    meta = common.read_metadata(research / "results", "masked", quick=False)
    if meta["versions"] != common.VERSIONS or tuple(meta["seeds"]) != common.SEEDS:
        raise ValueError("Use the versions and seeds of the team development runs.")
    selected = pd.read_csv(research / "Team_Integration" / "augmentation_selection.csv")
    fraction = float(selected.loc[selected["selected"], "fraction"].item())
    frame, numeric = common.load_data(common.DATA)

    expectations = pd.concat([
        pd.DataFrame({"seed": seed, "condition": condition, "row": dev, "label": frame.loc[dev, "label"].to_numpy()})
        for seed in common.SEEDS for dev in [common.split_rows(frame, seed)[2]] for condition in common.CONDITIONS
    ], ignore_index=True)
    threshold_runs = []
    attack_runs = []
    cap_runs = []
    for name, impute in (("nan_dense", False), ("median_dense", True)):
        parts = []
        for seed in common.SEEDS:
            parts.append(score_seed(common, frame, numeric, seed, meta, fraction, impute))
            print(f"{name}: scored four detectors across all masks for seed {seed}.", flush=True)
        scores = pd.concat(parts, ignore_index=True)
        rules = dict.fromkeys(MODELS, ("condition",))
        rules["full"] = ("clean", "condition")
        metrics, families = common.evaluate(scores, rules)
        threshold_runs.append(metrics.assign(preprocessing=name))
        attack_runs.append(families.assign(preprocessing=name))
        cap_runs.append(empirical_caps(scores, expectations).assign(preprocessing=name))

    sparse_reference = pd.read_csv(research / "Team_Integration" / "comparison_by_seed.csv")
    metrics = pd.concat([*threshold_runs, sparse_reference.assign(preprocessing="median_sparse_original")], ignore_index=True)
    operating_summary = pd.concat([
        common.summarize(table).assign(preprocessing=name)
        for name, table in metrics.groupby("preprocessing", sort=False)
    ], ignore_index=True)
    old_caps = pd.read_csv(research / "Matched_Baselines" / "matched_fpr_by_seed.csv")
    caps = pd.concat([*cap_runs, old_caps.assign(preprocessing="median_sparse_original")], ignore_index=True)
    keys = ["preprocessing", "seed", "condition", "model", "fpr_cap_bp"]
    if len(caps) != 432 or caps.duplicated(keys).any():
        raise ValueError("Expected 432 comparisons across three preprocessing variants.")
    cap_summary = summaries(caps, ["preprocessing", "condition", "model", "fpr_cap_bp"])
    policies = policy_summary(metrics)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in {
        "calibrated_by_seed.csv": metrics,
        "calibrated_summary.csv": operating_summary,
        "matched_fpr_by_seed.csv": caps,
        "matched_fpr_summary.csv": cap_summary,
        "policy_summary.csv": policies,
        "by_attack_dense.csv": pd.concat(attack_runs, ignore_index=True),
    }.items():
        common.write_csv(table, args.out / name)
    audit = {
        "development_only": True,
        "training_sha256": meta["training_sha256"], "split_hashes": meta["split_hashes"],
        "seeds": meta["seeds"], "trees": meta["trees"], "jobs": meta["jobs"], "versions": meta["versions"],
        "augmented_fraction": fraction, "augmented_rows": meta["augmentation_hashes"],
        "training_numeric_nan_entries": int(frame[numeric].isna().sum().sum()),
        "fixed_missing_groups": common.GROUPS,
        "preprocessing": {
            "nan_dense": "Dense, preserve numerical NaN through the fit-fitted RobustScaler.",
            "median_dense": "Same dense pipeline with SimpleImputer(strategy='median') before scaling.",
            "median_sparse_original": "Previously reported values with median imputation and sparse output.",
        },
    }
    (args.out / "metadata.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(cap_summary.loc[cap_summary["fpr_cap_bp"].eq(80), [
        "preprocessing", "condition", "model", "mean_fpr", "mean_recall",
    ]].round(6).to_string(index=False), flush=True)
    print(policies.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
