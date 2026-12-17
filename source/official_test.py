"""Frozen UNSW-NB15 benchmark evaluation with training-only calibration."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import run as common
from compare_nested_volume_router import POLICIES, fit_candidates, score
from low_fpr_experiments import np_threshold


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(args, protocol, conditions, pairs):
    setup = json.loads((ROOT / "fit_setup.json").read_text(encoding="utf-8"))
    if setup["versions"] != common.VERSIONS:
        raise ValueError("Dependency versions differ from the frozen fit setup.")
    frame, numeric = common.load_data(args.train)
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in protocol["seeds"]:
        fit, cal, dev = common.split_rows(frame, seed)
        for name, indices in (("fit", fit), ("cal", cal), ("development", dev)):
            if common.digest_indices(indices) != setup["split_hashes"][str(seed)][name]:
                raise ValueError(f"Unexpected {name} split for seed {seed}")
        _, reference = train_test_split(
            cal, test_size=0.5, random_state=seed + 444, stratify=frame.loc[cal, "label"]
        )
        normals = frame.loc[reference].loc[lambda subset: subset["label"].eq(0)]
        service = normals["service"].isin(protocol["service_group"]).to_numpy()
        models = fit_candidates(common, frame, numeric, fit, seed, setup, pairs)
        names = {name for policy in protocol["routing"] for name in POLICIES[policy].values()}
        models = {name: model for name, model in models.items() if name == "default" or name in names}
        cutoffs = {}
        for condition, groups in conditions.items():
            for name in {POLICIES[policy].get(condition, "default") for policy in protocol["routing"]}:
                ref = score(common, models[name], normals, numeric, groups)
                target, delta = protocol["target_fpr"], protocol["delta"]
                cutoffs[(condition, name)] = {
                    "pooled": np_threshold(ref, target, delta)[0],
                    "per_group": [np_threshold(ref[service == group], target, delta / 2)[0]
                                  for group in (False, True)],
                }
        with (args.out / f"seed_{seed}.pkl").open("xb") as stream:
            pickle.dump((numeric, models, cutoffs), stream)
        print(f"Frozen seed {seed}", flush=True)
    write_json(args.out / "prepared.json", {
        "protocol_sha256": digest(PROTOCOL),
        "fit_setup_sha256": digest(ROOT / "fit_setup.json"),
        "checkpoints": {str(seed): digest(args.out / f"seed_{seed}.pkl") for seed in protocol["seeds"]},
    })


def evaluate(args, protocol, conditions):
    prepared = json.loads((args.out / "prepared.json").read_text(encoding="utf-8"))
    if prepared["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("Protocol changed after preparation.")
    for seed in protocol["seeds"]:
        if prepared["checkpoints"][str(seed)] != digest(args.out / f"seed_{seed}.pkl"):
            raise ValueError(f"Checkpoint changed after preparation: {seed}")
    test = pd.read_csv(args.test, encoding="utf-8-sig")
    if len(test) != 82332 or not test["id"].is_unique:
        raise ValueError("Unexpected test partition dimensions.")
    with (args.out / "evaluation_started.json").open("x", encoding="utf-8") as stream:
        json.dump({"test_sha256": digest(args.test), **prepared}, stream, indent=2)
    service = test["service"].isin(protocol["service_group"]).to_numpy()
    records, by_family = [], []
    for seed in protocol["seeds"]:
        with (args.out / f"seed_{seed}.pkl").open("rb") as stream:
            numeric, models, cutoffs = pickle.load(stream)
        expected = set(numeric + common.CATEGORICAL + ["id", "label", "attack_cat"])
        if set(test.columns) != expected:
            raise ValueError("Test and training schemas differ.")
        test[numeric] = test[numeric].apply(pd.to_numeric, errors="raise")
        test[numeric] = test[numeric].replace([np.inf, -np.inf], np.nan)
        # Keep labels out of every feature transform and scoring call.
        inputs = test[numeric + common.CATEGORICAL]
        normal = test["label"].eq(0).to_numpy()
        if int(normal.sum()) != 37000 or set(test["label"].unique()) != {0, 1}:
            raise ValueError("Unexpected test class counts.")
        family = test["attack_cat"].astype(str).to_numpy()
        for condition, groups in conditions.items():
            scores = {
                name: score(common, models[name], inputs, numeric, groups)
                for name in {POLICIES[policy].get(condition, "default") for policy in protocol["routing"]}
            }
            for policy in protocol["routing"]:
                name = POLICIES[policy].get(condition, "default")
                thresholds = cutoffs[(condition, name)]
                for calibration in protocol["calibration"]:
                    cutoff = thresholds[calibration]
                    if calibration == "per_group":
                        cutoff = np.where(service, cutoff[1], cutoff[0])
                    alarm = scores[name] > cutoff
                    keys = dict(seed=seed, condition=condition, policy=policy, calibration=calibration)
                    fpr = alarm[normal].mean()
                    records.append({
                        **keys, "attack_recall": alarm[~normal].mean(), "fpr": fpr,
                        "exceeds_target": fpr > protocol["target_fpr"],
                        "fp": int(alarm[normal].sum()), "tp": int(alarm[~normal].sum()),
                        "n_normal": int(normal.sum()), "n_attack": int((~normal).sum()),
                    })
                    for label in np.unique(family[~normal]):
                        mask = (~normal) & (family == label)
                        by_family.append({**keys, "attack_family": label,
                                          "caught": int(alarm[mask].sum()), "total": int(mask.sum())})
        print(f"Scored seed {seed}", flush=True)
    detail = pd.DataFrame(records)
    summary = detail.groupby(["condition", "policy", "calibration"], as_index=False).agg(
        recall=("attack_recall", "mean"), fpr=("fpr", "mean"),
        exceedances=("exceeds_target", "sum"),
    )
    detail.to_csv(args.out / "official_by_seed.csv", index=False)
    summary.to_csv(args.out / "official_summary.csv", index=False)
    pd.DataFrame(by_family).to_csv(args.out / "official_by_family.csv", index=False)
    write_json(args.out / "evaluation_completed.json", {"conditions_scored": len(detail)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if (args.stage == "prepare" and args.train is None) or (args.stage == "evaluate" and args.test is None):
        parser.error("Use --train for prepare or --test for evaluate.")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    pairs = tuple(combinations(common.GROUPS, 2))
    conditions = {"clean": (), **{name: (name,) for name in common.GROUPS}}
    conditions.update({"+".join(pair): pair for pair in pairs})
    if args.stage == "prepare":
        prepare(args, protocol, conditions, pairs)
    else:
        evaluate(args, protocol, conditions)


if __name__ == "__main__":
    main()
