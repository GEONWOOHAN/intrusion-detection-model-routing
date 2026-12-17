"""Recover from connection-history outages with a fixed augmentation budget."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from analyze_han import read_common
from combined_outages import mixed_augmentation
from extra_development import DIRECTIONAL_MASKS, measured_points, outcome, summaries
from stress_additional_input_conditions import APPLICATION, HISTORY


HERE = Path(__file__).resolve().parent
WORKLOAD = "history+volume"
SMALL_CALIBRATION = (250, 1000)
CALIBRATION_REPEATS = 10


def mask_rows(view, rows, columns, groups):
    view.loc[rows, list(columns)] = np.nan
    for group in groups:
        view.loc[rows, f"available_{group}"] = 0.0


def scenario_definitions(groups):
    scenarios = {"clean": ((), (), "clean", "original")}
    for group, columns in groups.items():
        scenarios[group] = (columns, (group,), group, "original")
    for pair in combinations(groups, 2):
        hidden = tuple(dict.fromkeys(col for group in pair for col in groups[group]))
        name = "+".join(pair)
        scenarios[name] = (hidden, pair, name, "original")
    scenarios["history"] = (HISTORY, (), "clean", "history")
    for group, columns in groups.items():
        scenarios[f"history+{group}"] = (HISTORY + columns, (group,), group, "history")
    for side in ("source", "destination"):
        scenarios[f"{side}_volume"] = (DIRECTIONAL_MASKS[f"{side}_counters"],
                                        ("volume",), "volume", "stress")
    scenarios["application"] = (APPLICATION, (), "clean", "stress")
    return scenarios


def augmentation_designs(common, data, numeric, mixed, seed, scenarios):
    rng = np.random.default_rng(seed + 79441)
    chosen = rng.permutation(mixed.index.to_numpy())[: len(mixed) // 4]
    first, second = np.array_split(chosen, 2)
    other_a, other_b = np.array_split(second, 2)
    changed_a = other_a[: len(second) // 6]
    changed_b = other_b[: len(second) // 3 - len(changed_a)]
    switched = np.concatenate([changed_a, changed_b])
    clean = common.feature_view(data.loc[chosen], numeric, "clean", flags=True)

    def prepare():
        copy_rows = mixed.copy()
        copy_rows.loc[chosen] = clean
        return copy_rows

    single = prepare()
    mask_rows(single, chosen, HISTORY, ())
    heldout = prepare()
    mask_rows(heldout, first, HISTORY, ())
    for name, rows in (("history+timing", other_a), ("history+tcp", other_b)):
        columns, flags, _, _ = scenarios[name]
        mask_rows(heldout, rows, columns, flags)
    included = heldout.copy()
    included.loc[switched] = clean.loc[switched]
    columns, flags, _, _ = scenarios[WORKLOAD]
    mask_rows(included, switched, columns, flags)

    designs = {
        "original": mixed, "history_only": single, "pair_withheld": heldout, "pair_included": included,
    }
    expected_counts = (0, 0, 0, len(switched))
    counts = {}
    for (model, extra), expected in zip(designs.items(), expected_counts, strict=True):
        joint = extra[list(HISTORY) + list(common.GROUPS["volume"])].isna().all(axis=1).sum()
        if joint != expected or not extra.index.equals(mixed.index):
            raise ValueError(f"Unexpected target-pair exposure or training rows for {seed}, {model}.")
        counts[model] = {"joint_copies": int(joint)}
    counts["changed_rows_sha256"] = common.digest_indices(chosen)
    counts["changed_rows"] = len(chosen)
    counts["pair_rows_per_mixed_arm"] = len(second)
    return designs, counts


def view(common, rows, numeric, definition):
    columns, groups, _, _ = definition
    matrix = common.feature_view(rows, numeric, "clean", flags=True)
    mask_rows(matrix, matrix.index, columns, groups)
    return matrix


def prior_counts(rows):
    return (
        rows.set_index(["seed", "condition", "fpr_cap_bp"])
        [["false_alerts", "caught"]].sort_index()
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    original = HERE / "All_Pair_Holdouts"
    stress = HERE / "Additional_Input_Conditions"
    meta = json.loads((original / "metadata.json").read_text(encoding="utf-8"))
    if not meta["development_only"] or meta["versions"] != common.VERSIONS:
        raise ValueError("Matched development data and library versions are required.")
    frame, numeric = common.load_data(common.DATA)
    if not set(HISTORY).isdisjoint(set().union(*map(set, common.GROUPS.values()))):
        raise ValueError("History must be a separate set of columns.")
    if frame[list(HISTORY)].isna().any().any():
        raise ValueError("Expected history values in the raw fitting data.")
    scenarios = scenario_definitions(common.GROUPS)
    groups = tuple(combinations(common.GROUPS, 2))
    metrics, ranks, calibration_size, storage = [], [], [], []
    counts = {}
    for seed in meta["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        recorded = meta["split_hashes"][str(seed)]
        for name, ids in (("fit", fit), ("cal", cal), ("development", dev)):
            if common.digest_indices(ids) != recorded[name]:
                raise ValueError(f"Split changed for {seed}, {name}.")
        _, threshold_ids = train_test_split(
            cal, test_size=0.5, stratify=frame.loc[cal, "label"], random_state=seed + 444,
        )
        normal = frame.loc[threshold_ids].loc[lambda rows: rows["label"].eq(0)]
        development = frame.loc[dev]
        labels = development["label"].to_numpy()
        rng = np.random.default_rng(seed + 46022)
        draws = [rng.permutation(len(normal)) for _ in range(CALIBRATION_REPEATS)]
        fit_view = frame.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))
        original_copy, ids = common.augmenter(
            frame, fit, numeric, seed, meta["augmentation_fraction"], masked=True,
        )
        if common.digest_indices(ids) != recorded["augmentation"]:
            raise ValueError(f"Augmentation row set changed for {seed}.")
        mixed = mixed_augmentation(common, frame, numeric, original_copy, seed, groups)
        designs, counts[seed] = augmentation_designs(common, frame, numeric, mixed, seed, scenarios)
        y_extra = frame.loc[ids, "label"].to_numpy()
        for model, extra in designs.items():
            prep, estimator = common.train_model(
                fit_view, numeric + common.FLAGS, seed, meta["jobs"], meta["trees"],
                extra=(extra, y_extra), impute_numeric=False, sparse_output=False,
            )
            booster = estimator.get_booster()
            storage.append({"seed": seed, "model": model,
                            "ubj_bytes": len(booster.save_raw(raw_format="ubj"))})
            thresholds = {}
            for condition, definition in scenarios.items():
                _, _, parent, family = definition
                n_scores = booster.inplace_predict(prep.transform(view(common, normal, numeric, definition)))
                d_scores = booster.inplace_predict(
                    prep.transform(view(common, development, numeric, definition))
                ).astype(float)
                key = {"seed": seed, "model": model, "condition": condition, "condition_set": family}
                threshold = np.quantile(n_scores, 1 - common.TARGET_FPR, method="higher")
                thresholds[condition] = threshold
                cutoff_rules = {"condition_calibration": threshold}
                if parent != condition:
                    cutoff_rules["reuse_known_threshold"] = thresholds[parent]
                for rule, cutoff in cutoff_rules.items():
                    metrics.append({**key, "threshold_rule": rule, **outcome(d_scores, labels, cutoff)})
                ranks.extend({**key, **point} for point in measured_points(d_scores, labels))
                if condition in ("history", WORKLOAD):
                    for draw_id, draw in enumerate(draws):
                        for size in SMALL_CALIBRATION:
                            cutoff = np.quantile(n_scores[draw[:size]], 1 - common.TARGET_FPR, method="higher")
                            calibration_size.append({
                                **key, "normal_calibration_rows": size, "draw": draw_id,
                                **outcome(d_scores, labels, cutoff),
                            })
            print(f"Seed {seed}: evaluated {model} under {len(scenarios)} conditions.", flush=True)

    measured = pd.DataFrame(ranks)
    baseline = measured.loc[measured["model"].eq("original")]
    known = pd.read_csv(original / "matched_fpr_by_seed.csv")
    known = known.loc[known["model"].eq("all_pairs")]
    external = pd.read_csv(stress / "matched_fpr_by_seed.csv")
    external = external.loc[external["policy"].eq("original_default")]
    for prior in (known, external):
        recorded = prior_counts(prior)
        pd.testing.assert_frame_equal(prior_counts(baseline).loc[recorded.index], recorded)
    calibrated = pd.DataFrame(metrics)
    stored = {
        "matched_fpr_by_seed": measured, "calibrated_by_seed": calibrated,
        "small_calibration_by_seed": pd.DataFrame(calibration_size), "storage_by_seed": pd.DataFrame(storage),
        "matched_fpr_summary": summaries(measured, ["model", "condition", "fpr_cap_bp"]),
        "calibrated_summary": summaries(calibrated, ["model", "condition", "threshold_rule"]),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in stored.items():
        common.write_csv(table, args.out / f"{name}.csv")
    audit = {
        "development_only": True, "seeds": meta["seeds"], "models_fitted": 4 * len(meta["seeds"]),
        "augmentation_fraction": meta["augmentation_fraction"], "changed_copy_fraction": 0.25,
        "augmentation_counts": counts, "conditions": scenarios, "target": WORKLOAD,
        "threshold_target_fpr": common.TARGET_FPR, "small_calibration_sizes": SMALL_CALIBRATION,
        "small_calibration_repeats_per_seed": CALIBRATION_REPEATS,
        "training_sha256": common.TRAIN_SHA256, "versions": common.VERSIONS,
    }
    (args.out / "metadata.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(stored["matched_fpr_summary"].loc[lambda rows:
          rows["fpr_cap_bp"].eq(80) & rows["condition"].eq(WORKLOAD)].to_string(index=False))


if __name__ == "__main__":
    main()
