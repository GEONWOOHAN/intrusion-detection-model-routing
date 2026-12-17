"""Allocate specialist tree counts under a serialized-size budget on UNSW-NB15."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import pickle
import struct

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from analyze_han import read_common
from combined_outages import hide_groups, mixed_augmentation, score
from extra_development import measured_points, outcome, summaries


HERE = Path(__file__).resolve().parent
EXPERTS = ("volume", "timing+volume", "volume+tcp")
COUNTS = (0, *range(50, 251, 25))
MAX_VOLUME_LOSS = 0.015


@dataclass(frozen=True)
class Candidate:
    trees: int
    bytes: int
    selection_recall: tuple
    depth: int = 4


def recall_at_caps(values, labels):
    return tuple(item["attack_recall"] for item in measured_points(values, labels))


def serialize_size(prep, booster):
    return len(pickle.dumps(prep, protocol=5)) + len(booster.save_raw(raw_format="ubj"))


def choose_routes(options, other_conditions, budget, tree_count):
    def size(allocation):
        return sum(item.bytes for item in allocation)

    full = tuple(max(items, key=lambda item: (item.depth, item.trees)) for items in options)
    volume = (full[0], options[1][0], options[2][0])
    fits = [items for items in product(*options) if size(items) <= budget]
    pair = max(
        (items for items in fits if items[0].trees == items[1].trees == 0),
        key=lambda items: items[2].trees,
    )
    uniform = max(
        (items for items in fits if len({item.trees for item in items}) == 1
         and all(item.depth == 4 for item in items)),
        key=lambda items: items[0].trees,
    )
    guarded = [
        items for items in fits
        if items[0].selection_recall[1] >= volume[0].selection_recall[1] - MAX_VOLUME_LOSS
    ]

    def objective(allocation):
        rates = np.array([item.selection_recall for item in allocation] + other_conditions)
        return (float(rates.min(axis=0).mean()), float(rates.mean()), -size(allocation))

    assert volume[0].trees == tree_count and size(volume) == budget
    return {
        "volume_only": volume,
        "pair_only": pair,
        "equal_trees": uniform,
        "allocated": max(guarded, key=objective),
        "full_bank": full,
    }


def masked_matrix(common, prep, rows, numeric, groups):
    view = common.feature_view(rows, numeric, "clean", flags=True)
    if groups:
        hide_groups(view, view.index, groups, common.GROUPS)
    return prep.transform(view)


def choose_joint(common, default, options, condition_groups, tune, labels, numeric, budget):
    prep, fitted = default
    booster = fitted.get_booster()
    matrices = {name: masked_matrix(common, prep, tune, numeric, groups)
                for name, groups in condition_groups.items()}
    baseline_volume = max(options[0], key=lambda item: (item.depth, item.trees))
    best = None
    for trees in range(100, booster.num_boosted_rounds() + 1, 25):
        prefix = booster if trees == booster.num_boosted_rounds() else booster[:trees]
        default_bytes = serialize_size(prep, prefix)
        default_scores = {name: recall_at_caps(prefix.inplace_predict(mx).astype(float), labels)
                          for name, mx in matrices.items()}
        fixed = [r for name, r in default_scores.items() if name not in EXPERTS]
        refreshed = [
            [Candidate(0, 0, default_scores[name]), *items[1:]]
            for name, items in zip(EXPERTS, options, strict=True)
        ]
        for allocation in product(*refreshed):
            total = default_bytes + sum(item.bytes for item in allocation)
            if (
                total > budget or allocation[0].selection_recall[1]
                < baseline_volume.selection_recall[1] - MAX_VOLUME_LOSS
            ):
                continue
            rates = np.array([item.selection_recall for item in allocation] + fixed)
            key = (float(rates.min(axis=0).mean()), float(rates.mean()), -total)
            if best is None or key > best[0]:
                best = (key, trees, default_bytes, allocation, prefix)
    if best is None:
        raise ValueError("The original configuration must fit the joint model budget.")
    _, trees, default_bytes, allocation, prefix = best
    return trees, default_bytes, allocation, prefix


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compact-volume", action="store_true")
    parser.add_argument("--shrink-default", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    common = read_common(args.common)
    research = HERE / "All_Pair_Holdouts"
    meta = json.loads((research / "metadata.json").read_text(encoding="utf-8"))
    if (
        not meta["development_only"] or meta["versions"] != common.VERSIONS
        or meta["training_sha256"] != common.TRAIN_SHA256
        or meta["trees"] != COUNTS[-1]
    ):
        raise ValueError("Use the recorded training data and pinned dependencies.")
    frame, numeric = common.load_data(common.DATA)
    pairs = tuple(combinations(common.GROUPS, 2))
    condition_groups = {
        "clean": (), **{name: (name,) for name in common.GROUPS},
        **{"+".join(pair): pair for pair in pairs},
    }
    metrics, ranks, routes, grid = [], [], [], []
    for seed in meta["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        for key, ids in (("fit", fit), ("cal", cal), ("development", dev)):
            if common.digest_indices(ids) != meta["split_hashes"][str(seed)][key]:
                raise ValueError(f"Split mismatch for {seed} {key}.")
        tune_ids, threshold_ids = train_test_split(
            cal, test_size=0.5, random_state=seed + 444,
            stratify=frame.loc[cal, "label"],
        )
        tune = frame.loc[tune_ids]
        normals = frame.loc[threshold_ids].loc[lambda rows: rows["label"].eq(0)]
        development = frame.loc[dev]
        y_tune = tune["label"].to_numpy()
        y_dev = development["label"].to_numpy()
        base = frame.loc[fit]
        extra, extra_ids = common.augmenter(
            frame, fit, numeric, seed, meta["augmentation_fraction"], masked=True
        )
        if common.digest_indices(extra_ids) != meta["split_hashes"][str(seed)]["augmentation"]:
            raise ValueError(f"Augmentation mismatch for {seed}.")
        extra = mixed_augmentation(common, frame, numeric, extra, seed, pairs)
        params = dict(seed=seed, jobs=meta["jobs"], trees=meta["trees"],
                      impute_numeric=False, sparse_output=False)
        default = common.train_model(
            base.assign(**dict.fromkeys(common.FLAGS, 1.0)), numeric + common.FLAGS,
            extra=(extra, frame.loc[extra_ids, "label"].to_numpy()), **params,
        )
        default_recall = {
            name: recall_at_caps(score(common, default, tune, numeric, groups), y_tune)
            for name, groups in condition_groups.items()
        }
        default_bytes = serialize_size(default[0], default[1].get_booster())
        fixed_recall = [values for name, values in default_recall.items() if name not in EXPERTS]
        option_sets, experts = [], {}
        for name in EXPERTS:
            groups = condition_groups[name]
            hidden = set().union(*(set(common.GROUPS[group]) for group in groups))
            visible = [feature for feature in numeric if feature not in hidden]
            preprocessor, estimator = common.train_model(base, visible, **params)
            variants = {4: estimator}
            if args.compact_volume and name == "volume":
                variants[3] = clone(estimator).set_params(max_depth=3)
                variants[3].fit(preprocessor.transform(base), base["label"].to_numpy())
            boosters = {depth: model.get_booster() for depth, model in variants.items()}
            matrix = preprocessor.transform(tune)
            options = [Candidate(0, 0, default_recall[name])]
            for depth, booster in boosters.items():
                for trees in COUNTS[1:]:
                    prefix = booster if trees == meta["trees"] else booster[:trees]
                    scores = prefix.inplace_predict(matrix).astype(float)
                    if trees == meta["trees"]:
                        np.testing.assert_array_equal(
                            scores, variants[depth].predict_proba(matrix)[:, 1]
                        )
                    options.append(Candidate(trees, serialize_size(preprocessor, prefix),
                                             recall_at_caps(scores, y_tune), depth))
            option_sets.append(options)
            experts[name] = (preprocessor, boosters)
            grid.extend(
                {"seed": seed, "condition": name, "trees": item.trees, "depth": item.depth, "bytes": item.bytes,
                 "recall_005": item.selection_recall[0], "recall_008": item.selection_recall[1],
                 "recall_010": item.selection_recall[2]}
                for item in options
            )

        budget = next(item.bytes for item in option_sets[0]
                      if item.depth == 4 and item.trees == meta["trees"])
        policies = choose_routes(option_sets, fixed_recall, budget, meta["trees"])
        default_options = {policy: (meta["trees"], default_bytes, None) for policy in policies}
        if args.shrink_default:
            trees, small_bytes, selected, prefix = choose_joint(
                common, default, option_sets, condition_groups, tune, y_tune, numeric,
                default_bytes + budget,
            )
            policies["joint_allocation"] = selected
            default_options["joint_allocation"] = (trees, small_bytes, prefix)
        prediction_cache = {}
        for policy, allocation in policies.items():
            expert_choices = dict(zip(EXPERTS, allocation, strict=True))
            default_trees, active_default_bytes, default_prefix = default_options[policy]
            payload = active_default_bytes + sum(item.bytes for item in allocation)
            calibration_cuts, route_ids = [], []
            for name, groups in condition_groups.items():
                trees = expert_choices[name].trees if name in expert_choices else 0
                depth = expert_choices[name].depth if trees else 0
                key = (name, trees, depth, 0 if trees else default_trees)
                if key not in prediction_cache:
                    if trees:
                        prep, boosters = experts[name]
                        booster = boosters[depth]
                        prefix = booster if trees == meta["trees"] else booster[:trees]
                        regular = prefix.inplace_predict(prep.transform(normals)).astype(float)
                        evaluation = prefix.inplace_predict(prep.transform(development)).astype(float)
                    elif default_prefix is not None and default_trees < meta["trees"]:
                        prep = default[0]
                        regular = default_prefix.inplace_predict(
                            masked_matrix(common, prep, normals, numeric, groups)
                        ).astype(float)
                        evaluation = default_prefix.inplace_predict(
                            masked_matrix(common, prep, development, numeric, groups)
                        ).astype(float)
                    else:
                        regular = score(common, default, normals, numeric, groups)
                        evaluation = score(common, default, development, numeric, groups)
                    cutoff = np.quantile(regular, 1 - common.TARGET_FPR, method="higher")
                    prediction_cache[key] = (
                        float(cutoff), outcome(evaluation, y_dev, cutoff),
                        tuple(measured_points(evaluation, y_dev)),
                    )
                threshold, stats, caps = prediction_cache[key]
                route_ids.append(EXPERTS.index(name) + 1 if trees else 0)
                calibration_cuts.append(threshold)
                identifiers = {"seed": seed, "policy": policy, "condition": name, "trees": trees, "depth": depth}
                metrics.append({**identifiers, **stats})
                ranks.extend({**identifiers, **point} for point in caps)
            config = struct.pack("<7B7d", *route_ids, *calibration_cuts)
            budget_total = default_bytes + budget + len(config)
            total_bytes = payload + len(config)
            if policy != "full_bank" and total_bytes > budget_total:
                raise ValueError(f"Policy {policy} exceeds serialized-size budget.")
            routes.append({
                "seed": seed, "policy": policy, "total_bytes": total_bytes, "byte_budget": budget_total,
                "experts": sum(item.trees > 0 for item in allocation),
                "default_trees": default_trees,
                **{f"trees_{name}": item.trees for name, item in expert_choices.items()},
                **{f"depth_{name}": item.depth if item.trees else 0
                   for name, item in expert_choices.items()},
                "tuning_volume_delta_pp": 100 * (
                    allocation[0].selection_recall[1] - policies["volume_only"][0].selection_recall[1]
                ),
                "tuning_split_sha256": common.digest_indices(tune_ids),
                "threshold_split_sha256": common.digest_indices(threshold_ids),
            })
        selected = tuple((item.depth, item.trees) for item in policies["allocated"])
        print(f"Seed {seed}: selected (depth, trees) {selected}.", flush=True)
        if args.shrink_default:
            print(f"Seed {seed}: jointly selected {default_options['joint_allocation'][0]} default trees and "+
                  f"{tuple(item.trees for item in policies['joint_allocation'])} expert trees.", flush=True)

    calibrated, matched = pd.DataFrame(metrics), pd.DataFrame(ranks)
    table = pd.DataFrame(routes)
    results = {
        "calibrated_by_seed": calibrated,
        "matched_fpr_by_seed": matched,
        "allocation_by_seed": table,
        "selection_grid": pd.DataFrame(grid),
        "matched_fpr_summary": summaries(matched, ["policy", "condition", "fpr_cap_bp"]),
        "calibrated_summary": summaries(calibrated, ["policy", "condition"]),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in results.items():
        common.write_csv(data, args.out / f"{name}.csv")
    audit = {
        "development_only": True, "seeds": meta["seeds"],
        "models_fitted": (4 + int(args.compact_volume)) * len(meta["seeds"]),
        "compact_volume": args.compact_volume, "shrink_default": args.shrink_default,
        "tree_candidates": COUNTS, "max_tuning_volume_loss_pp": 100 * MAX_VOLUME_LOSS,
        "specialist_conditions": EXPERTS, "training_sha256": common.TRAIN_SHA256,
        "versions": meta["versions"], "split_hashes": meta["split_hashes"],
        "selection": "Use half of prior calibration labels at matched FPR caps; maximize average worst-condition recall.",
        "threshold": "Use normal rows of the disjoint remaining calibration half for each condition.",
        "size": "UBJ models, fitted preprocessing pickles, and a fixed-width routing/threshold table.",
    }
    (args.out / "metadata.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(table[["seed", "policy", "total_bytes", "tuning_volume_delta_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
