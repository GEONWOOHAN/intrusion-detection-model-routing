"""Validate outage-specific thresholds precomputed on simulated normal flows."""

from argparse import ArgumentParser
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from analyze_han import read_common
from combined_outages import mixed_augmentation
from compare_history_outage_training import augmentation_designs, scenario_definitions, view, WORKLOAD
from extra_development import outcome, summaries
from low_fpr_experiments import np_threshold


TARGETS = (10, 50, 80, 100)
DELTA = 0.05
CHECKED = ("clean", "volume", "history", WORKLOAD)


def threshold_set(scores, parent_scores, target):
    current = np.quantile(scores, 1 - target, method="higher")
    parent = np.quantile(parent_scores, 1 - target, method="higher")
    conservative, _, bound = np_threshold(scores, target, DELTA)
    return (
        ("reuse_known", parent, np.nan),
        ("outage_quantile", current, np.nan),
        ("outage_binomial", conservative, bound),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    root = Path(__file__).resolve().parent
    setup = json.loads((root / "All_Pair_Holdouts" / "metadata.json").read_text(encoding="utf-8"))
    previous = pd.read_csv(root / "History_Outage_Training" / "calibrated_by_seed.csv").set_index(
        ["seed", "model", "condition", "threshold_rule"]
    )
    if not setup["development_only"] or setup["versions"] != common.VERSIONS:
        raise ValueError("Incorrect development setup or library versions.")
    data, numeric = common.load_data(common.DATA)
    masks = scenario_definitions(common.GROUPS)
    pairs = tuple(combinations(common.GROUPS, 2))
    results = []
    for seed in setup["seeds"]:
        fit, calibration, dev = common.split_rows(data, seed)
        expected = setup["split_hashes"][str(seed)]
        for key, ids in (("fit", fit), ("cal", calibration), ("development", dev)):
            if common.digest_indices(ids) != expected[key]:
                raise ValueError(f"Data split changed for {seed}, {key}.")
        _, threshold = train_test_split(
            calibration, test_size=0.5, random_state=seed + 444, stratify=data.loc[calibration, "label"],
        )
        normal = data.loc[threshold].loc[lambda frame: frame["label"].eq(0)]
        evaluation = data.loc[dev]
        y = evaluation["label"].to_numpy()
        copies, ids = common.augmenter(data, fit, numeric, seed, setup["augmentation_fraction"], masked=True)
        if common.digest_indices(ids) != expected["augmentation"]:
            raise ValueError("Augmentation rows changed.")
        copies = mixed_augmentation(common, data, numeric, copies, seed, pairs)
        training, _ = augmentation_designs(common, data, numeric, copies, seed, masks)
        base = data.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))
        for name in ("original", "history_only"):
            prep, model = common.train_model(
                base, numeric + common.FLAGS, seed, setup["jobs"], setup["trees"],
                extra=(training[name], data.loc[ids, "label"].to_numpy()),
                impute_numeric=False, sparse_output=False,
            )
            booster = model.get_booster()
            refs = {c: booster.inplace_predict(prep.transform(view(common, normal, numeric, masks[c])))
                    for c in CHECKED}
            for condition in CHECKED:
                parent = masks[condition][2]
                scores = booster.inplace_predict(
                    prep.transform(view(common, evaluation, numeric, masks[condition]))
                ).astype(float)
                for bp in TARGETS:
                    for method, cutoff, bound in threshold_set(refs[condition], refs[parent], bp / 10000):
                        if method == "reuse_known" and condition == parent:
                            continue
                        stats = outcome(scores, y, cutoff)
                        if bp == 100 and method in ("outage_quantile", "reuse_known"):
                            old_method = "condition_calibration" if method == "outage_quantile" else "reuse_known_threshold"
                            saved = previous.loc[(seed, name, condition, old_method)]
                            if any(saved[col] != stats[col] for col in ("caught", "false_alerts")):
                                raise ValueError("A previously measured operating point changed.")
                        results.append({
                            "seed": seed, "model": name, "condition": condition, "target_bp": bp,
                            "threshold_rule": method, "normal_calibration_count": len(normal),
                            "nominal_violation_bound": bound,
                            "over_target": stats["normal_fpr"] > bp / 10000, **stats,
                        })
        print(f"Seed {seed}: checked fixed outage thresholds on the development split.", flush=True)

    detail = pd.DataFrame(results)
    keys = ["model", "condition", "target_bp", "threshold_rule"]
    aggregates = summaries(detail, keys).merge(
        detail.groupby(keys, as_index=False)["over_target"].sum(), on=keys, validate="one_to_one",
    )
    size = pd.DataFrame([
        {"fpr_target_bp": bp, "nominal_violation_probability": DELTA,
         "minimum_normal_rows_for_finite_threshold": math.ceil(math.log(DELTA) / math.log1p(-bp / 10000))}
        for bp in TARGETS
    ])
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, table in (("by_seed", detail), ("summary", aggregates), ("normal_sample_requirements", size)):
        common.write_csv(table, args.out / f"{filename}.csv")
    audit = {"development_only": True, "seeds": setup["seeds"], "conditions": CHECKED,
             "fpr_target_bp": TARGETS, "nominal_violation_probability": DELTA,
             "training_sha256": common.TRAIN_SHA256, "versions": common.VERSIONS,
             "historical_normal_reference": "Apply a simulated mask to held-out normal calibration rows.",
             "specialists": False}
    (args.out / "metadata.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(aggregates.loc[aggregates["condition"].eq(WORKLOAD)].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
