"""Compare two-model routing with a volume specialist trained for related outages."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from analyze_han import read_common
from combined_outages import hide_groups, mixed_augmentation, score
from extra_development import measured_points, outcome, summaries
from low_fpr_experiments import np_threshold


HERE = Path(__file__).resolve().parent
HARD_PAIR = "volume+tcp"
VOLUME_CONDITIONS = ("volume", "timing+volume", HARD_PAIR)
POLICIES = {
    "masked_default": {},
    "volume_only": {"volume": "volume_clean"},
    "reuse_volume": dict.fromkeys(VOLUME_CONDITIONS, "volume_clean"),
    "replicate_volume": dict.fromkeys(VOLUME_CONDITIONS, "volume_copies"),
    "nested_volume": dict.fromkeys(VOLUME_CONDITIONS, "volume_nested"),
    "exact_pair": {HARD_PAIR: "pair_exact"},
}


def fit_candidates(common, frame, numeric, fit, seed, meta, pairs):
    base = frame.loc[fit]
    single, ids = common.augmenter(
        frame, fit, numeric, seed, meta["augmentation_fraction"], masked=True
    )
    if common.digest_indices(ids) != meta["split_hashes"][str(seed)]["augmentation"]:
        raise ValueError(f"Augmented rows changed for seed {seed}.")
    y_extra = frame.loc[ids, "label"].to_numpy()
    flagged = base.assign(**dict.fromkeys(common.FLAGS, 1.0))
    params = dict(
        seed=seed, jobs=meta["jobs"], trees=meta["trees"],
        impute_numeric=False, sparse_output=False,
    )

    default = mixed_augmentation(common, frame, numeric, single, seed, pairs)
    models = {"default": common.train_model(
        flagged, numeric + common.FLAGS, extra=(default, y_extra), **params
    )}

    visible = [column for column in numeric if column not in common.GROUPS["volume"]]
    models["volume_clean"] = common.train_model(base, visible, **params)
    extra = common.feature_view(frame.loc[ids], numeric, "clean", flags=True)
    expert_columns = visible + ["available_timing", "available_tcp"]
    models["volume_copies"] = common.train_model(
        flagged, expert_columns, extra=(extra, y_extra), **params
    )
    additional = np.random.default_rng(seed + 23317).permutation(ids)
    for group, rows in zip(("timing", "tcp"), np.array_split(additional, 2), strict=True):
        hide_groups(extra, rows, (group,), common.GROUPS)
    models["volume_nested"] = common.train_model(
        flagged, expert_columns, extra=(extra, y_extra), **params
    )

    target_columns = [column for column in visible if column not in common.GROUPS["tcp"]]
    models["pair_exact"] = common.train_model(base, target_columns, **params)
    return models


def storage_size(fitted):
    prep, model = fitted
    return len(pickle.dumps(prep, protocol=5)) + len(model.get_booster().save_raw(raw_format="ubj"))


def visible_subset(train, development, columns):
    fit_keys = pd.util.hash_pandas_object(train[columns], index=False)
    dev_keys = pd.util.hash_pandas_object(development[columns], index=False)
    return ~dev_keys.isin(fit_keys).to_numpy()


def check_default(stats, caps, old_cal, old_cap, seed, condition):
    keys = ["seed", "condition", "model"]
    selection = (seed, condition, "all_pairs")
    observed = pd.DataFrame(caps).set_index("fpr_cap_bp")[["false_alerts", "caught"]]
    saved = old_cap.set_index(keys).loc[[selection]].set_index("fpr_cap_bp")[observed.columns]
    pd.testing.assert_frame_equal(observed, saved)
    reference = old_cal.set_index(keys).loc[selection]
    for key in ("false_alerts", "caught"):
        if reference[key] != stats[key]:
            raise ValueError(f"Existing baseline differs for {seed}, {condition}, {key}.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    prior = HERE / "All_Pair_Holdouts"
    meta = json.loads((prior / "metadata.json").read_text(encoding="utf-8"))
    if (
        not meta["development_only"]
        or meta["versions"] != common.VERSIONS
        or meta["training_sha256"] != common.TRAIN_SHA256
    ):
        raise ValueError("Use the original development data and libraries.")
    old_cap = pd.read_csv(prior / "matched_fpr_by_seed.csv")
    old_cal = pd.read_csv(prior / "calibrated_by_seed.csv")
    old_cal = old_cal.loc[old_cal["threshold_rule"].eq("condition")]
    frame, numeric = common.load_data(common.DATA)
    pairs = tuple(combinations(common.GROUPS, 2))
    conditions = {
        "clean": (), **{group: (group,) for group in common.GROUPS},
        **{"+".join(pair): pair for pair in pairs},
    }
    metrics, matched, subset_records, family_records, size_records = [], [], [], [], []
    hidden = set(common.GROUPS["volume"]) | set(common.GROUPS["tcp"])
    target_visible = [column for column in numeric if column not in hidden] + common.CATEGORICAL
    for seed in meta["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        for name, ids in (("fit", fit), ("cal", cal), ("development", dev)):
            if common.digest_indices(ids) != meta["split_hashes"][str(seed)][name]:
                raise ValueError(f"{seed} {name} split does not match the baseline.")
        models = fit_candidates(common, frame, numeric, fit, seed, meta, pairs)
        normal = frame.loc[cal].loc[lambda rows: rows["label"].eq(0)]
        development = frame.loc[dev]
        y = development["label"].to_numpy()
        fresh = visible_subset(frame.loc[fit], development, target_visible)
        candidate_scores = {}
        for condition, groups in conditions.items():
            names = {routes.get(condition, "default") for routes in POLICIES.values()}
            for name in sorted(names):
                normal_scores = score(common, models[name], normal, numeric, groups)
                dev_scores = score(common, models[name], development, numeric, groups)
                cuts = {
                    "quantile": np.quantile(normal_scores, 1 - common.TARGET_FPR, method="higher"),
                    "conservative": np_threshold(normal_scores, common.TARGET_FPR, 0.10)[0],
                }
                evaluations = {rule: outcome(dev_scores, y, cutoff) for rule, cutoff in cuts.items()}
                caps = list(measured_points(dev_scores, y))
                if name == "default":
                    check_default(evaluations["quantile"], caps, old_cal, old_cap, seed, condition)
                candidate_scores[condition, name] = (dev_scores, evaluations, caps)

        sizes = {name: storage_size(fitted) for name, fitted in models.items()}
        for policy, routes in POLICIES.items():
            used = set()
            thresholds = {}
            for condition in conditions:
                name = routes.get(condition, "default")
                used.add(name)
                values, evaluations, caps = candidate_scores[condition, name]
                key = {"seed": seed, "policy": policy, "condition": condition, "model": name}
                metrics.extend({**key, "calibration": rule, **data} for rule, data in evaluations.items())
                matched.extend({**key, **data} for data in caps)
                thresholds[condition] = evaluations["quantile"]["threshold"]
                if condition == HARD_PAIR:
                    subset_records.extend({**key, **data} for data in measured_points(values[fresh], y[fresh]))
                    matched_cutoff = next(data["threshold"] for data in caps if data["fpr_cap_bp"] == 80)
                    attacks = development.loc[development["label"].eq(1)]
                    for family, rows in attacks.assign(hit=values[y == 1] > matched_cutoff).groupby("attack_cat"):
                        family_records.append({
                            **key, "family": family, "attacks": len(rows),
                            "caught": int(rows["hit"].sum()), "recall": rows["hit"].mean(),
                        })
            metadata = json.dumps({"routes": routes, "thresholds": thresholds}, separators=(",", ":")).encode()
            size_records.append({
                "seed": seed, "policy": policy, "models": len(used),
                "bytes": sum(sizes[name] for name in used) + len(metadata),
            })
        print(f"Seed {seed}: completed five fits and six routing policies.", flush=True)

    cal_frame = pd.DataFrame(metrics)
    cap_frame = pd.DataFrame(matched)
    subset = pd.DataFrame(subset_records)
    cal_groups = ["policy", "condition", "calibration"]
    cal_frame["over_target"] = cal_frame["normal_fpr"].gt(common.TARGET_FPR)
    calibrated = summaries(cal_frame, cal_groups).merge(
        cal_frame.groupby(cal_groups, as_index=False)["over_target"].sum(),
        on=cal_groups, validate="one_to_one",
    )
    cap_summary = summaries(cap_frame, ["policy", "condition", "fpr_cap_bp"])
    target = cap_frame.loc[cap_frame["condition"].eq(HARD_PAIR)]
    paired = target.pivot(index=["seed", "fpr_cap_bp"], columns="policy", values="attack_recall")
    paired = (100 * paired.subtract(paired["volume_only"], axis="index")).reset_index()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in {
        "calibrated_by_seed": cal_frame, "calibrated_summary": calibrated,
        "matched_fpr_by_seed": cap_frame, "matched_fpr_summary": cap_summary,
        "target_deltas_vs_volume_only_pp": paired,
        "new_visible_vectors_by_seed": subset,
        "new_visible_vectors_summary": summaries(subset, ["policy", "fpr_cap_bp"]),
        "family_by_seed": pd.DataFrame(family_records),
        "storage_by_seed": pd.DataFrame(size_records),
    }.items():
        common.write_csv(data, args.out / f"{name}.csv")
    record = {
        "development_only": True, "seeds": meta["seeds"],
        "models_fitted": 5 * len(meta["seeds"]), "augmentation_fraction": meta["augmentation_fraction"],
        "tree_count": meta["trees"], "train_digest": common.TRAIN_SHA256,
        "split_hashes": meta["split_hashes"], "versions": meta["versions"],
        "conservative_threshold": {"target_fpr": common.TARGET_FPR, "delta": 0.10},
        "priority_condition": HARD_PAIR, "policies": POLICIES,
    }
    (args.out / "metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(cap_summary.loc[cap_summary["condition"].eq(HARD_PAIR) &
                          cap_summary["fpr_cap_bp"].eq(80)].to_string(index=False))


if __name__ == "__main__":
    main()
