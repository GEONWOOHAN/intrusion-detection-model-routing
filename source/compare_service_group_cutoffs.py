"""Compare defensive alert cutoffs under a prespecified service-mix stress test."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from analyze_han import read_common
from check_normal_service_mix import CONDITIONS, DELTA, MULTIPLIERS, SERVICE_GROUP, TARGET
from combined_outages import mixed_augmentation
from compare_history_outage_training import augmentation_designs, scenario_definitions, view
from low_fpr_experiments import np_threshold


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    root = Path(__file__).resolve().parent
    setup = json.loads((root / "All_Pair_Holdouts" / "metadata.json").read_text(encoding="utf-8"))
    additional = json.loads((root / "Normal_Service_Mix_Extended" / "metadata.json").read_text(encoding="utf-8"))
    assert all(m["development_only"] and m["versions"] == common.VERSIONS
               and m["training_sha256"] == common.TRAIN_SHA256 for m in (setup, additional))
    seeds = setup["seeds"] + additional["seeds"]
    assert len(seeds) == len(set(seeds)) == 10
    hashes = {**setup["split_hashes"], **additional["split_hashes"]}
    previous = pd.concat([
        pd.read_csv(root / location / "by_seed.csv")
        for location in ("Normal_Service_Mix", "Normal_Service_Mix_Extended")
    ])
    previous = previous.loc[previous["model"].eq("history_only")].set_index(
        ["seed", "condition", "dns_http_weight"], verify_integrity=True
    )

    data, numeric = common.load_data(common.DATA)
    masks = scenario_definitions(common.GROUPS)
    pairs = tuple(combinations(common.GROUPS, 2))
    records = []
    for seed in seeds:
        fit, calibration, dev = common.split_rows(data, seed)
        copies, ids = common.augmenter(data, fit, numeric, seed, setup["augmentation_fraction"], masked=True)
        keys = dict(zip(("fit", "cal", "development", "augmentation"), (fit, calibration, dev, ids), strict=True))
        if any(common.digest_indices(idx) != hashes[str(seed)][key] for key, idx in keys.items()):
            raise ValueError(f"Split or augmentation mismatch for {seed}.")

        _, normal_ref_rows = train_test_split(
            calibration, test_size=0.5, random_state=seed + 444, stratify=data.loc[calibration, "label"]
        )
        normal_ref = data.loc[normal_ref_rows].loc[lambda frame: frame["label"].eq(0)]
        ref_group = normal_ref["service"].isin(SERVICE_GROUP).to_numpy()
        evaluation = data.loc[dev]
        dev_group = evaluation["service"].isin(SERVICE_GROUP).to_numpy()
        is_normal = evaluation["label"].eq(0).to_numpy()

        mixed = mixed_augmentation(common, data, numeric, copies, seed, pairs)
        training, _ = augmentation_designs(common, data, numeric, mixed, seed, masks)
        base = data.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))
        prep, model = common.train_model(
            base, numeric + common.FLAGS, seed, setup["jobs"], setup["trees"],
            extra=(training["history_only"], data.loc[ids, "label"].to_numpy()),
            impute_numeric=False, sparse_output=False,
        )
        booster = model.get_booster()
        for condition in CONDITIONS:
            reference = booster.inplace_predict(
                prep.transform(view(common, normal_ref, numeric, masks[condition]))
            )
            scores = booster.inplace_predict(
                prep.transform(view(common, evaluation, numeric, masks[condition]))
            ).astype(float)
            pooled, _, _ = np_threshold(reference, TARGET, DELTA)
            group_cutoffs = [np_threshold(reference[ref_group == group], TARGET, DELTA / 2)
                             for group in (False, True)]
            other, dns_http = (entry[0] for entry in group_cutoffs)
            joint_bound = sum(entry[2] for entry in group_cutoffs)
            cutoffs = {
                "pooled": pooled,
                "shared_max": max(other, dns_http),
                "per_group": np.where(dev_group, dns_http, other),
            }
            for rule, cutoff in cutoffs.items():
                flags = scores > cutoff
                recall = flags[~is_normal].mean()
                for multiplier in MULTIPLIERS:
                    weights = np.where(dev_group[is_normal], multiplier, 1.0)
                    fpr = np.average(flags[is_normal], weights=weights)
                    if rule == "pooled":
                        old = previous.loc[(seed, condition, multiplier)]
                        if not np.allclose([fpr, recall], [old["weighted_fpr"], old["attack_recall"]], rtol=0, atol=1e-14):
                            raise ValueError(f"Pooled baseline changed for {seed}, {condition}, {multiplier}.")
                    records.append({
                        "seed": seed, "condition": condition, "rule": rule,
                        "weight": multiplier, "dns_http_share": np.average(dev_group[is_normal], weights=weights),
                        "recall": recall, "weighted_fpr": fpr, "over_target": fpr > TARGET,
                        "ref_dns_http": int(ref_group.sum()), "ref_other": int((~ref_group).sum()),
                        "pooled_cutoff": pooled, "dns_http_cutoff": dns_http, "other_cutoff": other,
                        "nominal_joint_exceedance_bound": joint_bound,
                    })
        print(f"Seed {seed}: pooled baseline rechecked and both safeguards evaluated.", flush=True)

    detail = pd.DataFrame(records)
    summary = detail.groupby(["condition", "rule", "weight"], as_index=False).agg(
        mean_recall=("recall", "mean"), mean_fpr=("weighted_fpr", "mean"),
        max_fpr=("weighted_fpr", "max"), n_exceeds=("over_target", "sum"), n_splits=("seed", "size"),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    common.write_csv(detail, args.out / "by_seed.csv")
    common.write_csv(summary, args.out / "summary.csv")
    (args.out / "metadata.json").write_text(json.dumps({
        "development_only": True, "training_sha256": common.TRAIN_SHA256, "versions": common.VERSIONS,
        "seeds": seeds, "split_hashes": hashes, "model": "history_only", "target_fpr": TARGET,
        "pooled_bound": DELTA, "per_group_bound": DELTA / 2, "service_group": SERVICE_GROUP,
        "mixture_weights": MULTIPLIERS, "conditions": CONDITIONS,
        "design": "Reproduce fitted models, then use only masked calibration-normal scores for all cutoffs. "
                  "Use the same weighted development normals and attack examples for paired comparisons.",
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
