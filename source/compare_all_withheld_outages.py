"""Test transfer to every held-out pair of feature outages on development data."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import pandas as pd

from analyze_han import read_common
from compare_withheld_outage import TARGET, score_design, training_designs
from extra_development import summaries


HERE = Path(__file__).resolve().parent
SEEDS = (42, 123, 2026, 31415, 27182)


def compare_legacy(records, reference, seed, model, legacy_model, keys):
    def ordered(table, name):
        return (
            table.loc[table["seed"].eq(seed) & table["model"].eq(name)]
            .set_index(keys)[["false_alerts", "caught"]]
            .sort_index()
        )

    pd.testing.assert_frame_equal(
        ordered(records, model), ordered(reference, legacy_model)
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    prior = HERE / "Withheld_Outage_Comparison"
    meta = json.loads((prior / "metadata.json").read_text(encoding="utf-8"))
    if (
        not meta["development_only"]
        or meta["versions"] != common.VERSIONS
        or meta["training_sha256"] != common.TRAIN_SHA256
    ):
        raise ValueError("Use the recorded training data and package versions.")
    old_cal = pd.read_csv(prior / "calibrated_by_seed.csv")
    old_cap = pd.read_csv(prior / "matched_fpr_by_seed.csv")
    fraction = meta["augmented_fraction"]

    frame, numeric = common.load_data(common.DATA)
    pairs = tuple(combinations(common.GROUPS, 2))
    held_names = {pair: "held_out_" + "+".join(pair) for pair in pairs}
    conditions = {
        "clean": (),
        **{group: (group,) for group in common.GROUPS},
        **{"+".join(pair): pair for pair in pairs},
    }
    stats, caps, split_hashes, counts = [], [], {}, {}
    for seed in SEEDS:
        fit, cal, dev = common.split_rows(frame, seed)
        training = frame.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))
        calibration = frame.loc[cal].loc[lambda rows: rows["label"].eq(0)]
        development = frame.loc[dev]
        single, ids = common.augmenter(frame, fit, numeric, seed, fraction, masked=True)
        digest = dict(zip(("fit", "cal", "development"),
                          map(common.digest_indices, (fit, cal, dev)), strict=True))
        augmentation_hash = common.digest_indices(ids)
        if seed in meta["seeds"] and (
            digest != meta["split_hashes"][str(seed)]
            or augmentation_hash != meta["augmented_rows"][f"{seed}:{fraction:g}"]
        ):
            raise ValueError(f"Original split or augmentation rows changed for seed {seed}.")
        split_hashes[seed] = {**digest, "augmentation": augmentation_hash}

        designs = {"single_only": single}
        seed_counts = {}
        for pair in pairs:
            generated, design_counts = training_designs(
                common, frame, numeric, single, seed, pairs, target=pair
            )
            held = generated["held_out_pair"]
            shared = generated["all_pairs"]
            designs.setdefault("all_pairs", shared)
            name = held_names[pair]
            designs[name] = held
            seed_counts[name] = {
                "double_mask_rows": design_counts["held_out_pair"]["double"],
                "reassigned_rows": design_counts["all_pairs"]["target_pair"],
            }
        counts[seed] = seed_counts

        extra_labels = frame.loc[ids, "label"].to_numpy()
        for model, extra in designs.items():
            fitted = common.train_model(
                training, numeric + common.FLAGS, seed, meta["jobs"], meta["trees"],
                extra=(extra, extra_labels), impute_numeric=False, sparse_output=False,
            )
            cal_stats, cap_stats = score_design(
                common, fitted, calibration, development, numeric, conditions
            )
            cal_stats = cal_stats.assign(seed=seed, model=model)
            cap_stats = cap_stats.assign(seed=seed, model=model)
            legacy_model = "held_out_pair" if model == held_names[TARGET] else model
            if seed in meta["seeds"] and legacy_model in old_cap["model"].values:
                compare_legacy(cal_stats, old_cal, seed, model, legacy_model,
                               ["condition", "threshold_rule"])
                compare_legacy(cap_stats, old_cap, seed, model, legacy_model,
                               ["condition", "fpr_cap_bp"])
            stats.append(cal_stats)
            caps.append(cap_stats)
            print(f"Seed {seed}: completed {model}.", flush=True)

    calibrated = pd.concat(stats, ignore_index=True)
    matched = pd.concat(caps, ignore_index=True)
    contrast = []
    for pair in pairs:
        condition = "+".join(pair)
        matched_pair = matched.loc[matched["condition"].eq(condition)]
        values = matched_pair.pivot(
            index=["seed", "fpr_cap_bp"], columns="model", values="attack_recall"
        )
        contrast.append(pd.DataFrame({
            "single_only": values["single_only"],
            "held_out": values[held_names[pair]],
            "all_pairs": values["all_pairs"],
            "held_out_minus_single_pp": 100 * (values[held_names[pair]] - values["single_only"]),
            "all_pairs_minus_held_out_pp": 100 * (values["all_pairs"] - values[held_names[pair]]),
        }).reset_index().assign(condition=condition))
    paired = pd.concat(contrast, ignore_index=True)
    calibrated["exceeded_target"] = calibrated["normal_fpr"].gt(common.TARGET_FPR)
    cal_keys = ["condition", "model", "threshold_rule"]
    cal_summary = summaries(calibrated, cal_keys).merge(
        calibrated.groupby(cal_keys, as_index=False)["exceeded_target"].sum(),
        on=cal_keys, validate="one_to_one",
    )
    cap_summary = summaries(matched, ["condition", "model", "fpr_cap_bp"])
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in {
        "calibrated_by_seed": calibrated,
        "calibrated_summary": cal_summary,
        "matched_fpr_by_seed": matched,
        "matched_fpr_summary": cap_summary,
        "held_out_contrasts": paired,
    }.items():
        common.write_csv(rows, args.out / f"{name}.csv")
    audit = {
        "development_only": True,
        "training_sha256": common.TRAIN_SHA256,
        "versions": common.VERSIONS,
        "seeds": SEEDS,
        "counts": counts,
        "split_hashes": split_hashes,
        "models_fitted": len(SEEDS) * len(designs),
        "conditions_per_model": len(conditions),
        "trees": meta["trees"],
        "jobs": meta["jobs"],
        "augmentation_fraction": fraction,
        "calibration_target_fpr": common.TARGET_FPR,
    }
    (args.out / "metadata.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    columns = ["single_only", "held_out", "all_pairs", "all_pairs_minus_held_out_pp"]
    print(paired.loc[paired["fpr_cap_bp"].eq(80)].groupby("condition")[columns].mean(),
          flush=True)


if __name__ == "__main__":
    main()
