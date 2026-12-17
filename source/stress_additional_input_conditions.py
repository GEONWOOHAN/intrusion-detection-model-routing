"""Test frozen fallback models on five additional feature-loss conditions."""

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


HERE = Path(__file__).resolve().parent
HISTORY = (
    "ct_srv_src", "ct_srv_dst", "ct_src_ltm", "ct_dst_ltm", "ct_dst_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm",
)
APPLICATION = ("trans_depth", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd")


def score_view(common, prep, booster, dataset, numeric, hidden, volume_changed):
    view = common.feature_view(dataset, numeric, "clean", flags=True)
    if hidden:
        view[list(hidden)] = np.nan
    if volume_changed:
        view["available_volume"] = 0.0
    return booster.inplace_predict(prep.transform(view)).astype(float)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    base = HERE / "All_Pair_Holdouts"
    meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    joint = pd.read_csv(HERE / "Byte_Budget_Joint_Allocation" / "allocation_by_seed.csv")
    joint = joint.loc[joint["policy"].eq("joint_allocation")].set_index("seed")
    if meta["versions"] != common.VERSIONS or not meta["development_only"]:
        raise ValueError("Use the original development setup.")
    frame, numeric = common.load_data(common.DATA)
    groups = common.GROUPS
    patterns = {
        "source_volume": (DIRECTIONAL_MASKS["source_counters"], "volume"),
        "destination_volume": (DIRECTIONAL_MASKS["destination_counters"], "volume"),
        "history": (HISTORY, "clean"),
        "application": (APPLICATION, "clean"),
        "history+volume": (HISTORY + groups["volume"], "volume"),
    }
    if any(set(hidden) - set(numeric) for hidden, _ in patterns.values()):
        raise ValueError("Unexpected feature in stress conditions.")
    pairs = tuple(combinations(groups, 2))
    metrics, ranks = [], []
    for seed in meta["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        hashes = meta["split_hashes"][str(seed)]
        if any(common.digest_indices(ids) != hashes[key] for key, ids in
               (("fit", fit), ("cal", cal), ("development", dev))):
            raise ValueError(f"Original split changed for {seed}.")
        _, threshold = train_test_split(
            cal, test_size=0.5, random_state=seed + 444, stratify=frame.loc[cal, "label"],
        )
        if common.digest_indices(threshold) != joint.at[seed, "threshold_split_sha256"]:
            raise ValueError("Calibration split does not match frozen experiment.")
        normals = frame.loc[threshold].loc[lambda rows: rows["label"].eq(0)]
        evaluation = frame.loc[dev]
        labels = evaluation["label"].to_numpy()
        original, ids = common.augmenter(frame, fit, numeric, seed, meta["augmentation_fraction"], masked=True)
        if common.digest_indices(ids) != hashes["augmentation"]:
            raise ValueError(f"Original augmentation changed for {seed}.")
        augmented = mixed_augmentation(common, frame, numeric, original, seed, pairs)
        prep, model = common.train_model(
            frame.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0)), numeric + common.FLAGS,
            seed, meta["jobs"], meta["trees"], extra=(augmented, frame.loc[ids, "label"].to_numpy()),
            impute_numeric=False, sparse_output=False,
        )
        full = model.get_booster()
        trees = int(joint.at[seed, "default_trees"])
        for policy, booster in (("original_default", full), ("joint_default", full[:trees])):
            threshold_scores = {
                "clean": score_view(common, prep, booster, normals, numeric, (), False),
                "volume": score_view(common, prep, booster, normals, numeric, groups["volume"], True),
            }
            for condition, (hidden, parent) in patterns.items():
                changed_volume = parent == "volume"
                dev_scores = score_view(common, prep, booster, evaluation, numeric, hidden, changed_volume)
                direct_scores = score_view(common, prep, booster, normals, numeric, hidden, changed_volume)
                key = {"seed": seed, "policy": policy, "condition": condition, "hidden_columns": len(hidden)}
                for rule, ref in (("reuse_parent", threshold_scores[parent]), ("calibrate_new", direct_scores)):
                    cutoff = np.quantile(ref, 1 - common.TARGET_FPR, method="higher")
                    metrics.append({**key, "threshold_rule": rule, **outcome(dev_scores, labels, cutoff)})
                ranks.extend({**key, **row} for row in measured_points(dev_scores, labels))
        print(f"Seed {seed}: evaluated five new conditions with frozen fallback capacities.", flush=True)

    calibrated, matched = pd.DataFrame(metrics), pd.DataFrame(ranks)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in {
        "calibrated_by_seed": calibrated,
        "matched_fpr_by_seed": matched,
        "calibrated_summary": summaries(calibrated, ["policy", "condition", "threshold_rule"]),
        "matched_fpr_summary": summaries(matched, ["policy", "condition", "fpr_cap_bp"]),
    }.items():
        common.write_csv(rows, args.out / f"{name}.csv")
    audit = {
        "development_only": True, "conditional_specialists_used": False,
        "seeds": meta["seeds"], "training_sha256": common.TRAIN_SHA256, "versions": common.VERSIONS,
        "patterns": {name: {"columns": hidden, "parent_threshold": parent}
                     for name, (hidden, parent) in patterns.items()},
        "joint_default_trees": {seed: int(joint.at[seed, "default_trees"]) for seed in meta["seeds"]},
    }
    (args.out / "metadata.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(summaries(matched.loc[matched["fpr_cap_bp"].eq(80)],
                    ["policy", "condition"])[["policy", "condition", "mean_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
