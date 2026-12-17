"""Evaluate transfer to a feature-outage pair withheld from dense NaN training."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_han import read_common
from combined_outages import hide_groups, mixed_augmentation, score
from extra_development import measured_points, outcome, summaries


TARGET = ("volume", "tcp")
MODELS = ("single_only", "held_out_pair", "all_pairs")


def training_designs(common, frame, numeric, single, seed, pairs, target=TARGET):
    all_pairs = mixed_augmentation(common, frame, numeric, single, seed, pairs)
    flags = [f"available_{group}" for group in target]
    forbidden = all_pairs.loc[all_pairs[flags].eq(0).all(axis=1)].index.to_numpy()
    retained = tuple(pair for pair in pairs if pair != target)
    held_out = all_pairs.copy()
    held_out.loc[forbidden] = common.feature_view(frame.loc[forbidden], numeric, "clean", flags=True)
    for groups, replacement in zip(retained, np.array_split(forbidden, len(retained)), strict=True):
        hide_groups(held_out, replacement, groups, common.GROUPS)
    if held_out[flags].eq(0).all(axis=1).any() or not len(forbidden):
        raise ValueError("The held-out training arm must exclude exactly the target pair.")
    counts = {}
    designs = dict(zip(MODELS, (single, held_out, all_pairs), strict=True))
    for name, augmented in designs.items():
        if not augmented.index.equals(single.index):
            raise ValueError(f"Augmented row IDs differ for {name}.")
        counts[name] = {
            "single": int(augmented[common.FLAGS].eq(0).sum(axis=1).eq(1).sum()),
            "double": int(augmented[common.FLAGS].eq(0).sum(axis=1).eq(2).sum()),
            "target_pair": int(augmented[flags].eq(0).all(axis=1).sum()),
        }
    if counts["held_out_pair"]["double"] != counts["all_pairs"]["double"]:
        raise ValueError("Pair masking budgets changed.")
    return designs, counts


def score_design(common, fitted, cal, dev, numeric, conditions):
    labels = dev["label"].to_numpy()
    thresholds = {}
    stats = []
    caps = []
    for condition, groups in conditions.items():
        normal_scores = score(common, fitted, cal, numeric, groups)
        dev_scores = score(common, fitted, dev, numeric, groups)
        threshold = np.quantile(normal_scores, 1 - common.TARGET_FPR, method="higher")
        if np.mean(normal_scores > threshold) > common.TARGET_FPR:
            raise ValueError("The normal calibration cap was exceeded.")
        thresholds[condition] = threshold
        key = {"condition": condition, "missing_groups": len(groups)}
        stats.append({**key, "threshold_rule": "condition", **outcome(dev_scores, labels, threshold)})
        if len(groups) == 2:
            component_threshold = max(thresholds[group] for group in groups)
            stats.append({**key, "threshold_rule": "component_max",
                          **outcome(dev_scores, labels, component_threshold)})
        caps.extend({**key, **record} for record in measured_points(dev_scores, labels))
    return pd.DataFrame(stats), pd.DataFrame(caps)


def verify_native_baseline(stats, reference, seed):
    columns = ["threshold", "false_alerts", "caught"]
    observed = stats.loc[stats["missing_groups"].lt(2)].set_index("condition")[columns].sort_index()
    selected = reference.loc[reference["seed"].eq(seed)].set_index("condition").sort_index()
    expected = selected[["threshold", "false_positives", "true_positives"]].set_axis(columns, axis=1)
    pd.testing.assert_frame_equal(expected, observed, check_exact=False, rtol=1e-12, atol=1e-12)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    common = read_common(args.common)
    research = Path(__file__).resolve().parent
    native = research / "Native_Missing_Comparison"
    baseline = pd.read_csv(native / "calibrated_by_seed.csv", float_precision="round_trip")
    baseline = baseline.loc[baseline["preprocessing"].eq("nan_dense") & baseline["model"].eq("masked")]
    meta = json.loads((native / "metadata.json").read_text(encoding="utf-8"))
    if not meta["development_only"] or meta["versions"] != common.VERSIONS:
        raise ValueError("Use the recorded development protocol and package versions.")
    fraction = meta["augmented_fraction"]
    frame, numeric = common.load_data(common.DATA)
    pairs = tuple(combinations(common.GROUPS, 2))
    conditions = {"clean": (), **{group: (group,) for group in common.GROUPS},
                  **{"+".join(pair): pair for pair in pairs}}
    keys = ["seed", "model"]
    all_stats, all_caps, counts = [], [], {}
    for seed in meta["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        actual = {name: common.digest_indices(ids) for name, ids in
                  (("fit", fit), ("cal", cal), ("development", dev))}
        if actual != meta["split_hashes"][str(seed)]:
            raise ValueError(f"Split mismatch for seed {seed}.")
        training = frame.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))
        normal = frame.loc[cal].loc[lambda subset: subset["label"].eq(0)]
        development = frame.loc[dev]
        single, chosen = common.augmenter(frame, fit, numeric, seed, fraction, masked=True)
        if common.digest_indices(chosen) != meta["augmented_rows"][f"{seed}:{fraction:g}"]:
            raise ValueError(f"Augmentation rows differ for seed {seed}.")
        designs, counts[seed] = training_designs(common, frame, numeric, single, seed, pairs)
        labels = frame.loc[chosen, "label"].to_numpy()
        for name, augmented in designs.items():
            fitted = common.train_model(
                training, numeric + common.FLAGS, seed, meta["jobs"], meta["trees"],
                extra=(augmented, labels), impute_numeric=False, sparse_output=False,
            )
            stats, caps = score_design(common, fitted, normal, development, numeric, conditions)
            if name == "single_only":
                verify_native_baseline(stats, baseline, seed)
            identifiers = dict(zip(keys, (seed, name), strict=True))
            all_stats.append(stats.assign(**identifiers))
            all_caps.append(caps.assign(**identifiers))
        print(f"Seed {seed}: reproduced native baseline and scored all three mask designs.", flush=True)

    metrics = pd.concat(all_stats, ignore_index=True)
    caps = pd.concat(all_caps, ignore_index=True)
    reference = caps.loc[caps["condition"].eq("+".join(TARGET))]
    paired = reference.pivot(index=["seed", "fpr_cap_bp"], columns="model", values="attack_recall")
    differences = pd.DataFrame({
        "held_out_minus_single_pp": 100 * (paired["held_out_pair"] - paired["single_only"]),
        "all_pairs_minus_held_out_pp": 100 * (paired["all_pairs"] - paired["held_out_pair"]),
    }).reset_index()
    cal_group = ["condition", "missing_groups", "model", "threshold_rule"]
    cap_group = ["condition", "missing_groups", "model", "fpr_cap_bp"]
    cal_summary = summaries(metrics, cal_group)
    cap_summary = summaries(caps, cap_group)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in {
        "calibrated_by_seed.csv": metrics,
        "calibrated_summary.csv": cal_summary,
        "matched_fpr_by_seed.csv": caps,
        "matched_fpr_summary.csv": cap_summary,
        "target_pair_deltas.csv": differences,
    }.items():
        common.write_csv(table, args.out / name)
    audit = {
        **meta,
        "augmentation_designs": counts,
        "withheld_pair": list(TARGET),
        "preprocessing": "Dense NaN inputs for every method.",
        "component_max": "Reuse the larger of the two constituent single-outage thresholds.",
    }
    (args.out / "metadata.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(cap_summary.loc[cap_summary["fpr_cap_bp"].eq(80)].round(6).to_string(index=False), flush=True)
    print(cal_summary.loc[cal_summary["condition"].eq("+".join(TARGET))].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
