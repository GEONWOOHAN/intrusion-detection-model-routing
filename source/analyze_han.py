"""Analyze threshold calibration and visible-vector overlap on the development splits."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
KEYS = ["seed", "model", "fraction", "condition", "threshold_rule"]
MATCH_KEYS = ["seed", "condition", "row"]


def read_common(path):
    spec = importlib.util.spec_from_file_location("shared_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def equal_metrics(expected, actual):
    columns = KEYS + ["threshold", "n_normal", "n_attack", "false_positives", "true_positives"]
    first = expected[columns].sort_values(KEYS).reset_index(drop=True)
    second = actual[columns].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(first, second, check_exact=False, rtol=1e-12, atol=1e-12)


def overlap_flags(common, meta):
    frame, numeric = common.load_data(common.DATA)
    flags = []
    for condition in common.CONDITIONS:
        hidden = set(common.GROUPS.get(condition, ()))
        kept = [name for name in [*numeric, *common.CATEGORICAL] if name not in hidden]
        fingerprints = pd.util.hash_pandas_object(frame[kept], index=False)
        for seed in meta["seeds"]:
            fit, cal, dev = common.split_rows(frame, seed)
            actual = {split: common.digest_indices(rows) for split, rows in
                      (("fit", fit), ("cal", cal), ("development", dev))}
            if actual != meta["split_hashes"][str(seed)]:
                raise ValueError(f"Row split mismatch for seed {seed}.")
            seen = fingerprints.loc[dev].isin(fingerprints.loc[fit])
            flags.append(pd.DataFrame({
                "seed": seed, "condition": condition, "row": dev,
                "match_in_fit": seen.to_numpy(),
            }))
    return pd.concat(flags, ignore_index=True)


def threshold_summary(metrics):
    summary = metrics.groupby(["condition", "threshold_rule"], sort=False).agg(
        mean_fpr=("normal_fpr", "mean"), max_fpr=("normal_fpr", "max"),
        mean_recall=("attack_recall", "mean"),
        n_splits_over_target=("normal_fpr", lambda values: (values > 0.01).sum()),
    ).reset_index()
    summary["mean_alerts_per_10000_normal"] = summary["mean_fpr"] * 10000
    return summary


def sensitivity_summary(raw):
    return raw.groupby(["subset", "model", "condition"], sort=False).agg(
        normal_rows_min=("n_normal", "min"), attack_rows_min=("n_attack", "min"),
        mean_fpr=("normal_fpr", "mean"), max_fpr=("normal_fpr", "max"),
        mean_recall=("attack_recall", "mean"),
    ).reset_index()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--common", type=Path, required=True)
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "Han_Experiments")
    args = cli.parse_args()
    common = read_common(args.common)
    results = args.results
    masked_meta = json.loads((results / "masked" / "metadata.json").read_text(encoding="utf-8"))
    router_meta = json.loads((results / "router" / "metadata.json").read_text(encoding="utf-8"))
    keys = ("seeds", "trees", "jobs", "versions", "split_hashes", "training_sha256")
    if masked_meta["quick"] or router_meta["quick"]:
        raise ValueError("Use the regular three-seed development results.")
    if any(masked_meta[key] != router_meta[key] for key in keys):
        raise ValueError("The saved masked and router scores do not use the same settings.")
    if masked_meta["versions"] != common.VERSIONS:
        raise ValueError("Install the pinned dependencies before reproducing router scores.")

    choices = pd.read_csv(results / "merge" / "augmentation_selection.csv")
    fraction = float(choices.loc[choices["selected"], "fraction"].item())
    masked = pd.read_csv(results / "masked" / "scores.csv.gz", float_precision="round_trip")
    masked = masked.loc[masked["fraction"].eq(fraction)].copy()
    threshold_metrics, _ = common.evaluate(masked, {"masked": ("clean", "condition")})
    threshold_previous = pd.read_csv(results / "thresholds" / "metrics.csv", float_precision="round_trip")
    equal_metrics(threshold_previous.loc[threshold_previous["fraction"].eq(fraction)], threshold_metrics)
    print("Reproduced both threshold rules from the exact same saved masked scores.", flush=True)

    router, _, reproduced_meta = common.train_role(SimpleNamespace(
        role="router", data=common.DATA, quick=False, jobs=router_meta["jobs"],
    ))
    if any(reproduced_meta[key] != router_meta[key] for key in keys):
        raise ValueError("Router reproduction metadata mismatch.")
    router = router.loc[router["model"].eq("router")].copy()
    router_metrics, _ = common.evaluate(router, {"router": ("condition",)})
    router_previous = pd.read_csv(results / "router" / "metrics.csv", float_precision="round_trip")
    equal_metrics(router_previous.loc[router_previous["model"].eq("router")], router_metrics)
    print("Reproduced router operating points on every seed and outage.", flush=True)

    hybrid = pd.concat([masked.loc[masked["condition"].ne("volume")],
                        router.loc[router["condition"].eq("volume")]], ignore_index=True)
    hybrid["model"] = "two_model"
    hybrid["fraction"] = fraction
    scores = pd.concat([masked, router, hybrid], ignore_index=True)
    flags = overlap_flags(common, masked_meta)
    calibration = scores.loc[scores["partition"].eq("cal_normal")]
    dev = scores.loc[scores["partition"].eq("development")].merge(
        flags, on=MATCH_KEYS, how="left", validate="many_to_one",
    )
    if dev["match_in_fit"].isna().any():
        raise ValueError("Development scores do not align with the audited rows.")
    rules = {"masked": ("condition",), "router": ("condition",), "two_model": ("condition",)}
    all_metrics, _ = common.evaluate(scores, rules)
    subset = pd.concat([calibration, dev.loc[~dev["match_in_fit"]].drop(columns="match_in_fit")],
                       ignore_index=True)
    subset_metrics, _ = common.evaluate(subset, rules)
    if not all_metrics[KEYS + ["threshold"]].equals(subset_metrics[KEYS + ["threshold"]]):
        raise ValueError("Sensitivity evaluation unexpectedly changed the alarm thresholds.")

    raw = pd.concat([all_metrics.assign(subset="all"),
                     subset_metrics.assign(subset="no_fit_vector_match")], ignore_index=True)
    comparisons = sensitivity_summary(raw)
    by_threshold = threshold_summary(threshold_metrics)
    args.out.mkdir(parents=True, exist_ok=True)
    results_to_save = {
        "threshold_comparison.csv": by_threshold,
        "threshold_by_seed.csv": threshold_metrics,
        "overlap_sensitivity.csv": comparisons,
        "overlap_sensitivity_by_seed.csv": raw,
    }
    for name, table in results_to_save.items():
        table.to_csv(args.out / name, index=False, encoding="utf-8-sig")
    print(f"Saved to {args.out}")
    print(by_threshold.round(5).to_string(index=False))
    print(comparisons.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

