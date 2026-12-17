"""Check false-alarm sensitivity to normal-service mixture in development only."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from analyze_han import read_common
from combined_outages import mixed_augmentation
from compare_history_outage_training import WORKLOAD, augmentation_designs, scenario_definitions, view
from low_fpr_experiments import np_threshold


TARGET = 0.005
DELTA = 0.05
SERVICE_GROUP = ("dns", "http")
MULTIPLIERS = (0.5, 1.0, 2.0)
CONDITIONS = ("clean", WORKLOAD)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--new-seeds", type=int, nargs="+", help="Run on additional development splits.")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    root = Path(__file__).resolve().parent
    setup = json.loads((root / "All_Pair_Holdouts" / "metadata.json").read_text(encoding="utf-8"))
    seeds = args.new_seeds or setup["seeds"]
    if args.new_seeds and (len(set(seeds)) != len(seeds) or set(seeds).intersection(setup["seeds"])):
        parser.error("--new-seeds must be unique and disjoint from the historical seed list.")
    previous = pd.read_csv(root / "History_Precalibration" / "by_seed.csv")
    previous = previous.loc[
        previous["threshold_rule"].eq("outage_binomial") & previous["target_bp"].eq(50)
    ].set_index(["seed", "model", "condition"])
    if not setup["development_only"] or setup["versions"] != common.VERSIONS:
        raise ValueError("Incorrect development setup or library versions.")

    data, numeric = common.load_data(common.DATA)
    masks = scenario_definitions(common.GROUPS)
    pairs = tuple(combinations(common.GROUPS, 2))
    results = []
    split_hashes = {}
    for seed in seeds:
        fit, calibration, dev = common.split_rows(data, seed)
        expected = setup["split_hashes"].get(str(seed))
        fingerprints = {key: common.digest_indices(ids) for key, ids in
                        (("fit", fit), ("cal", calibration), ("development", dev))}

        _, threshold_rows = train_test_split(
            calibration, test_size=0.5, random_state=seed + 444, stratify=data.loc[calibration, "label"]
        )
        normal = data.loc[threshold_rows].loc[lambda frame: frame["label"].eq(0)]
        evaluation = data.loc[dev]
        normal_rows = evaluation["label"].eq(0).to_numpy()
        in_service_group = evaluation.loc[normal_rows, "service"].isin(SERVICE_GROUP).to_numpy()
        copies, ids = common.augmenter(data, fit, numeric, seed, setup["augmentation_fraction"], masked=True)
        fingerprints["augmentation"] = common.digest_indices(ids)
        if expected is not None and any(expected[key] != value for key, value in fingerprints.items()):
            raise ValueError(f"Historical split or augmentation changed for seed {seed}.")
        split_hashes[str(seed)] = fingerprints
        copies = mixed_augmentation(common, data, numeric, copies, seed, pairs)
        training, _ = augmentation_designs(common, data, numeric, copies, seed, masks)
        base = data.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))

        for name in ("original", "history_only"):
            preprocessor, model = common.train_model(
                base, numeric + common.FLAGS, seed, setup["jobs"], setup["trees"],
                extra=(training[name], data.loc[ids, "label"].to_numpy()),
                impute_numeric=False, sparse_output=False,
            )
            booster = model.get_booster()
            for condition in CONDITIONS:
                reference = booster.inplace_predict(preprocessor.transform(view(common, normal, numeric, masks[condition])))
                threshold, _, _ = np_threshold(reference, TARGET, DELTA)
                scores = booster.inplace_predict(
                    preprocessor.transform(view(common, evaluation, numeric, masks[condition]))
                ).astype(float)
                alarms = scores > threshold
                normal_alarms = alarms[normal_rows]
                if expected is not None:
                    saved = previous.loc[(seed, name, condition)]
                    if (normal_alarms.sum() != saved["false_alerts"]
                            or alarms[~normal_rows].sum() != saved["caught"]
                            or not np.isclose(threshold, saved["threshold"], rtol=0.0, atol=1e-13)):
                        raise ValueError("A previously measured operating point changed.")

                for multiplier in MULTIPLIERS:
                    weights = np.where(in_service_group, multiplier, 1.0)
                    fpr = np.average(normal_alarms, weights=weights)
                    results.append({
                        "seed": seed, "model": name, "condition": condition,
                        "dns_http_weight": multiplier,
                        "dns_http_share": np.average(in_service_group, weights=weights),
                        "normal_count": len(normal_alarms), "target_fpr": TARGET,
                        "weighted_fpr": fpr, "false_alerts_per_10000_normal_flows": fpr * 10000,
                        "over_target": fpr > TARGET,
                        "attack_recall": alarms[~normal_rows].mean(),
                    })
        print(f"Seed {seed}: evaluated both models and all service mixtures.", flush=True)

    detail = pd.DataFrame(results)
    summary = detail.groupby(["model", "condition", "dns_http_weight"], as_index=False).agg(
        mean_dns_http_share=("dns_http_share", "mean"),
        mean_fpr=("weighted_fpr", "mean"), max_fpr=("weighted_fpr", "max"),
        mean_false_alerts_per_10000=("false_alerts_per_10000_normal_flows", "mean"),
        n_over_target=("over_target", "sum"), mean_attack_recall=("attack_recall", "mean"),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    common.write_csv(detail, args.out / "by_seed.csv")
    common.write_csv(summary, args.out / "summary.csv")
    (args.out / "metadata.json").write_text(json.dumps({
        "development_only": True, "training_sha256": common.TRAIN_SHA256, "versions": common.VERSIONS,
        "normal_service_group": SERVICE_GROUP, "relative_weight": MULTIPLIERS, "conditions": CONDITIONS,
        "target_fpr": TARGET, "nominal_exceedance_probability_in_reference_population": DELTA,
        "seeds": seeds, "split_hashes": split_hashes,
        "trees": setup["trees"], "augmentation_fraction": setup["augmentation_fraction"],
        "design": "Change the normal-service mixture by reweighting held-out observations. "
                  "The model, cutoff, and attack evaluation rows are fixed.",
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
