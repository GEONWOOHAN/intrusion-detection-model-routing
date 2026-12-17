"""Compare training strategies and order-statistic calibration for volume loss."""
from argparse import ArgumentParser
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from analyze_han import read_common
from extra_development import measured_points, outcome, summaries


ROOT = Path(__file__).resolve().parent
CONDITION = "volume"
HARD_FRACTION = 0.05
HARD_WEIGHT = 4.0
CALIBRATION_DELTA = 0.05


def mining_weights(common, train, numeric, seed, meta):
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 1999)
    negative_scores = np.full(len(train), np.nan)
    for fit_idx, hold_idx in splitter.split(train, train["attack_cat"]):
        prep, estimator = common.train_model(train.iloc[fit_idx], numeric, seed, meta["jobs"], meta["trees"])
        normal_idx = hold_idx[train.iloc[hold_idx]["label"].to_numpy() == 0]
        normal_view = common.feature_view(train.iloc[normal_idx], numeric, CONDITION)
        negative_scores[normal_idx] = estimator.predict_proba(prep.transform(normal_view))[:, 1]

    normal = np.flatnonzero(train["label"].to_numpy() == 0)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(negative_scores)), normal)
    count = int(len(normal) * HARD_FRACTION)
    largest = normal[np.argsort(negative_scores[normal], kind="stable")[-count:]]
    random = np.random.default_rng(seed + 967).choice(normal, size=count, replace=False)

    uniform_weights = np.ones(len(train))
    uniform_weights[normal] += (HARD_WEIGHT - 1) * count / len(normal)
    random_weights = np.ones(len(train))
    random_weights[random] = HARD_WEIGHT
    hard_weights = np.ones(len(train))
    hard_weights[largest] = HARD_WEIGHT

    np.testing.assert_allclose([uniform_weights.sum(), random_weights.sum(), hard_weights.sum()],
                               len(train) + (HARD_WEIGHT - 1) * count)
    audit = {"fit_normals": len(normal), "selected_normals": count,
             "random_hard_overlap": int(np.intersect1d(random, largest).size)}
    return uniform_weights, random_weights, hard_weights, audit


def family_outcomes(dev_attacks, scores, threshold, identifiers):
    alerted = dev_attacks.assign(alerted=scores > threshold)
    for family, subset in alerted.groupby("attack_cat"):
        yield {**identifiers, "attack_family": family, "attack_count": len(subset),
               "caught": int(subset["alerted"].sum()), "recall": subset["alerted"].mean()}


def np_threshold(scores, alpha, delta):
    """Choose the least conservative admissible normal-score order statistic."""
    possible_above = np.arange(len(scores))
    bounds = binom.cdf(possible_above, len(scores), alpha)
    eligible = np.flatnonzero(bounds <= delta)
    if eligible.size == 0:
        raise ValueError("Too few independent normal calibration samples for this target.")
    above = int(eligible[-1])
    rank = len(scores) - above
    return float(np.partition(scores, rank - 1)[rank - 1]), rank, float(bounds[above])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--common", type=Path, required=True)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, default=ROOT / "Low_FPR_Experiments")
    args = cli.parse_args()
    common = read_common(args.common)
    meta = json.loads((args.results / "router" / "metadata.json").read_text(encoding="utf-8"))
    if meta["quick"] or meta["versions"] != common.VERSIONS or tuple(meta["seeds"]) != common.SEEDS:
        raise ValueError("Use the regular three-seed artifacts and the recorded package versions.")
    if meta["training_sha256"] != common.TRAIN_SHA256 or meta["target_fpr"] != common.TARGET_FPR:
        raise ValueError("Training data or calibration target changed.")
    reference = pd.read_csv(args.results / "router" / "metrics.csv", float_precision="round_trip")
    reference = reference.loc[reference["model"].eq("router") & reference["condition"].eq(CONDITION)].set_index("seed")
    frame, numeric = common.load_data(common.DATA)
    kept = [name for name in numeric if name not in common.GROUPS[CONDITION]]
    records, matched, by_family, mining, costs = [], [], [], [], []
    for seed in meta["seeds"]:
        ids = dict(zip(("fit", "cal", "development"), common.split_rows(frame, seed), strict=True))
        if {name: common.digest_indices(values) for name, values in ids.items()} != meta["split_hashes"][str(seed)]:
            raise ValueError(f"Split mismatch for seed {seed}.")
        train = frame.loc[ids["fit"]]
        cal = frame.loc[ids["cal"]].loc[lambda rows: rows["label"].eq(0)]
        dev = frame.loc[ids["development"]]
        prep, baseline = common.train_model(train, kept, seed, meta["jobs"], meta["trees"])
        uniform, random, hard, audit = mining_weights(common, train, kept, seed, meta)
        mining.append({"seed": seed, **audit})
        mx_train = prep.transform(train)
        mx_cal = prep.transform(common.feature_view(cal, kept, CONDITION))
        mx_dev = prep.transform(common.feature_view(dev, kept, CONDITION))
        y_fit, y_dev = train["label"].to_numpy(), dev["label"].to_numpy()

        positive_idx = np.flatnonzero(y_fit == 1)
        fuzzers = train["attack_cat"].eq("Fuzzers").to_numpy()
        random_attack = np.random.default_rng(seed + 2243).choice(
            positive_idx, size=int(fuzzers.sum()), replace=False,
        )
        fuzzers_weight = 1.0 + fuzzers
        random_attack_weight = np.ones(len(train))
        random_attack_weight[random_attack] = 2.0
        np.testing.assert_equal(fuzzers_weight.sum(), random_attack_weight.sum())
        family_codes = pd.Categorical(train["attack_cat"])
        group_codes = np.where(y_fit == 0, 0, np.where(fuzzers, 1, 2))
        binary_dev = dev.loc[dev["label"].eq(1), ["attack_cat"]]

        configs = [
            ("baseline_d4", 4, None),
            ("depth6", 6, None),
            ("uniform_negative_weights", 4, uniform),
            ("random_negative_weights", 4, random),
            ("hard_negative_weights", 4, hard),
            ("depth6_hard_negative_weights", 6, hard),
            ("fuzzers_double_weight", 4, fuzzers_weight),
            ("random_attack_double_weight", 4, random_attack_weight),
            ("normal_fuzzers_other_softmax", 4, None),
            ("all_attack_families_softmax", 4, None),
        ]
        multiclass = {
            "normal_fuzzers_other_softmax": (group_codes, 0),
            "all_attack_families_softmax": (family_codes.codes, family_codes.categories.get_loc("Normal")),
        }
        prep_bytes = len(pickle.dumps(prep, protocol=5))
        for name, depth, weights in configs:
            if name == "baseline_d4":
                estimator = baseline
            else:
                estimator = clone(baseline).set_params(max_depth=depth)
                if name in multiclass:
                    target, normal_column = multiclass[name]
                    estimator.set_params(objective="multi:softprob", eval_metric="mlogloss")
                    estimator.fit(mx_train, target)
                else:
                    estimator.fit(mx_train, y_fit, sample_weight=weights)
            model_bytes = len(estimator.get_booster().save_raw(raw_format="ubj"))
            costs.append({"seed": seed, "model": name, "preprocessor_bytes": prep_bytes,
                          "xgboost_ubj_bytes": model_bytes, "specialist_bytes": prep_bytes + model_bytes})
            if name in multiclass:
                cal_scores = 1.0 - estimator.predict_proba(mx_cal)[:, normal_column].astype(float)
                dev_scores = 1.0 - estimator.predict_proba(mx_dev)[:, normal_column].astype(float)
            else:
                cal_scores = estimator.predict_proba(mx_cal)[:, 1].astype(float)
                dev_scores = estimator.predict_proba(mx_dev)[:, 1].astype(float)
            threshold = float(np.quantile(cal_scores, 1 - common.TARGET_FPR, method="higher"))
            np_boundary, rank, bound = np_threshold(cal_scores, common.TARGET_FPR, CALIBRATION_DELTA)
            if np_boundary < threshold:
                raise ValueError("Expected stricter order-statistic threshold.")
            for rule, boundary in (("percentile", threshold), ("order_stat_95", np_boundary)):
                counts = outcome(dev_scores, y_dev, boundary)
                if name == "baseline_d4" and rule == "percentile":
                    actual = [counts["threshold"], counts["normal_count"], counts["attack_count"],
                              counts["false_alerts"], counts["caught"]]
                    expected = reference.loc[seed, ["threshold", "n_normal", "n_attack",
                                                     "false_positives", "true_positives"]].to_numpy(dtype=float)
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
                identifiers = {"seed": seed, "model": name, "threshold_rule": rule}
                records.append({
                    **identifiers, **counts, "calibration_normals": len(cal),
                    "calibration_alerts": int(np.sum(cal_scores > boundary)),
                    "np_order_rank": rank if rule == "order_stat_95" else None,
                    "np_violation_bound": bound if rule == "order_stat_95" else None,
                })
                by_family.extend(family_outcomes(binary_dev, dev_scores[y_dev == 1], boundary, identifiers))
            for point in measured_points(dev_scores, y_dev):
                matched.append({"seed": seed, "model": name, **point})
                if point["fpr_cap_bp"] == 80:
                    identifiers = {"seed": seed, "model": name, "threshold_rule": "matched_0.8pct_dev"}
                    by_family.extend(family_outcomes(binary_dev, dev_scores[y_dev == 1], point["threshold"], identifiers))
        print(f"Reproduced the baseline and evaluated {len(configs)} configurations in split {seed}.", flush=True)

    metrics, matched = pd.DataFrame(records), pd.DataFrame(matched)
    keys = ["model", "threshold_rule"]
    summary = summaries(metrics, keys)
    exceedance = metrics.assign(above_target=metrics["normal_fpr"] > common.TARGET_FPR)
    summary = summary.merge(exceedance.groupby(keys, as_index=False)["above_target"].sum(), on=keys)
    matched_summary = summaries(matched, ["model", "fpr_cap_bp"])
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("metrics_by_seed.csv", metrics), ("summary.csv", summary), ("matched_fpr_summary.csv", matched_summary),
        ("by_attack_family.csv", pd.DataFrame(by_family)), ("mining_counts.csv", pd.DataFrame(mining)),
        ("specialist_storage_by_seed.csv", pd.DataFrame(costs)),
    ):
        table.to_csv(args.out / filename, index=False, encoding="utf-8-sig")
    (args.out / "metadata.json").write_text(json.dumps({
        "partition": "development", "condition": CONDITION, "calibration_fpr_target": common.TARGET_FPR,
        "calibration_violation_probability": CALIBRATION_DELTA, "hard_normal_fraction": HARD_FRACTION,
        "weighted_sample_weight": HARD_WEIGHT, "mining_folds_inside_fit": 3, "seeds": meta["seeds"],
        "common_split_hashes": meta["split_hashes"], "versions": common.VERSIONS,
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print("Ranking diagnostics on development rows at 0.80% empirical FPR:")
    print(matched_summary.loc[matched_summary["fpr_cap_bp"].eq(80)].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

