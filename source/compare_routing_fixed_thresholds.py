"""Evaluate existing IDS routing rules at a fixed development-only FPR target."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from analyze_han import read_common
from check_normal_service_mix import DELTA, MULTIPLIERS, SERVICE_GROUP, TARGET
from compare_nested_volume_router import POLICIES, fit_candidates, score
from extra_development import measured_points
from low_fpr_experiments import np_threshold


ROUTING_POLICIES = ("masked_default", "volume_only", "nested_volume", "exact_pair")


def records_for_scores(reference_scores, eval_scores, ref_services, dev_services, is_normal):
    pooled = np_threshold(reference_scores, TARGET, DELTA)[0]
    other, dns_http = [
        np_threshold(reference_scores[ref_services == group], TARGET, DELTA / 2)[0]
        for group in (False, True)
    ]
    for name, cutoff in (
        ("pooled", pooled),
        ("per_group", np.where(dev_services, dns_http, other)),
    ):
        alarms = eval_scores > cutoff
        recall = alarms[~is_normal].mean()
        for weight in MULTIPLIERS:
            normal_weights = np.where(dev_services[is_normal], weight, 1.0)
            fpr = np.average(alarms[is_normal], weights=normal_weights)
            yield {
                "calibration": name,
                "dns_http_weight": weight,
                "attack_recall": recall,
                "weighted_fpr": fpr,
                "over_target": fpr > TARGET,
                "pooled_threshold": pooled,
                "dns_http_threshold": dns_http,
                "other_threshold": other,
                "normal_dns_http": int(ref_services.sum()),
                "normal_other": int((~ref_services).sum()),
            }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    prior = args.research / "Nested_Volume_Routing"
    metadata = json.loads((prior / "metadata.json").read_text(encoding="utf-8"))
    setup = json.loads((args.research / "All_Pair_Holdouts/metadata.json").read_text(encoding="utf-8"))
    if (
        not metadata["development_only"]
        or metadata["versions"] != common.VERSIONS
        or metadata["train_digest"] != common.TRAIN_SHA256
        or metadata["split_hashes"] != setup["split_hashes"]
    ):
        raise ValueError("The training dataset, splits, and library versions must match the previous experiment.")
    reported = pd.read_csv(prior / "matched_fpr_by_seed.csv")
    reported = reported.loc[reported["fpr_cap_bp"].eq(80)].set_index(["seed", "policy", "condition"])
    frame, numeric = common.load_data(common.DATA)
    pairs = tuple(combinations(common.GROUPS, 2))
    conditions = {"clean": (), **{name: (name,) for name in common.GROUPS}}
    conditions.update({"+".join(pair): pair for pair in pairs})
    records = []
    for seed in metadata["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        for label, indices in (("fit", fit), ("cal", cal), ("development", dev)):
            if common.digest_indices(indices) != setup["split_hashes"][str(seed)][label]:
                raise ValueError(f"Split mismatch for {seed}: {label}.")
        _, ref_indices = train_test_split(
            cal, test_size=0.5, random_state=seed + 444, stratify=frame.loc[cal, "label"]
        )
        normal_ref = frame.loc[ref_indices].loc[lambda subset: subset["label"].eq(0)]
        evaluation = frame.loc[dev]
        ref_services = normal_ref["service"].isin(SERVICE_GROUP).to_numpy()
        dev_services = evaluation["service"].isin(SERVICE_GROUP).to_numpy()
        labels = evaluation["label"].to_numpy()
        is_normal = labels == 0
        models = fit_candidates(common, frame, numeric, fit, seed, setup, pairs)

        for condition, groups in conditions.items():
            cached = {}
            for policy in ROUTING_POLICIES:
                model_name = POLICIES[policy].get(condition, "default")
                if model_name not in cached:
                    ref_scores = score(common, models[model_name], normal_ref, numeric, groups)
                    dev_scores = score(common, models[model_name], evaluation, numeric, groups)
                    cap = next(row for row in measured_points(dev_scores, labels) if row["fpr_cap_bp"] == 80)
                    results = list(records_for_scores(ref_scores, dev_scores, ref_services, dev_services, is_normal))
                    cached[model_name] = (cap, results)
                cap, results = cached[model_name]
                prior_row = reported.loc[seed, policy, condition]
                if any(cap[key] != prior_row[key] for key in ("false_alerts", "caught")):
                    raise ValueError(f"Original benchmark changed for {seed}, {policy}, {condition}.")
                records.extend({"seed": seed, "condition": condition, "policy": policy, **x} for x in results)
        print(f"Seed {seed}. Verified prior benchmark and evaluated fixed thresholds.", flush=True)

    detail = pd.DataFrame(records)
    group_columns = ["policy", "condition", "calibration", "dns_http_weight"]
    summary = detail.groupby(group_columns, as_index=False).agg(
        mean_recall=("attack_recall", "mean"),
        mean_fpr=("weighted_fpr", "mean"),
        target_exceedances=("over_target", "sum"),
        splits=("seed", "size"),
    )
    assert len(detail) == len(metadata["seeds"]) * len(conditions) * len(ROUTING_POLICIES) * len(MULTIPLIERS) * 2
    args.out.mkdir(parents=True, exist_ok=False)
    common.write_csv(detail, args.out / "by_seed.csv")
    common.write_csv(summary, args.out / "summary.csv")
    (args.out / "metadata.json").write_text(json.dumps({
        "development_only": True,
        "source_training_sha256": common.TRAIN_SHA256,
        "package_versions": metadata["versions"],
        "seeds": metadata["seeds"],
        "split_hashes": metadata["split_hashes"],
        "routing_policies": ROUTING_POLICIES,
        "target_fpr": TARGET,
        "pooled_exceedance_bound": DELTA,
        "group_exceedance_bound": DELTA / 2,
        "normal_weights": MULTIPLIERS,
        "threshold_data": "Normal flows from the same half-calibration partition as the service-mix experiment.",
    }, indent=2) + "\n", encoding="utf-8")
    focus = summary.loc[summary["condition"].eq("volume+tcp") & summary["dns_http_weight"].isin([1.0, 2.0])]
    print(focus.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
