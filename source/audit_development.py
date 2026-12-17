"""Audit frozen IDS predictions on development rows by service and feature overlap."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

import run as common
from compare_nested_volume_router import POLICIES, score


def partitions(fit, development, numeric, groups):
    hidden = {column for group in groups for column in common.GROUPS[group]}
    visible = [column for column in numeric + common.CATEGORICAL if column not in hidden]
    # Exact equality on observed predictors, using the same feature mask for both sets.
    fit_keys = pd.MultiIndex.from_frame(fit[visible])
    dev_keys = pd.MultiIndex.from_frame(development[visible])
    overlaps_fit = dev_keys.isin(fit_keys)
    services = development["service"].astype(str)
    return {
        "fit_match": overlaps_fit,
        "no_fit_match": ~overlaps_fit,
        "dns": services.eq("dns").to_numpy(),
        "http": services.eq("http").to_numpy(),
        "other": ~services.isin(("dns", "http")).to_numpy(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    setup = json.loads((root / "fit_setup.json").read_text(encoding="utf-8"))
    prepared = json.loads((args.checkpoints / "prepared.json").read_text(encoding="utf-8"))
    from official_test import digest

    if prepared["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("Mismatch with the frozen protocol.")
    pairs = tuple(combinations(common.GROUPS, 2))
    conditions = {"clean": (), **{name: (name,) for name in common.GROUPS}}
    conditions.update({"+".join(pair): pair for pair in pairs})
    frame, numeric = common.load_data(args.train)
    records = []
    for seed in protocol["seeds"]:
        fit_indices, _, dev_indices = common.split_rows(frame, seed)
        hashes = setup["split_hashes"][str(seed)]
        if (common.digest_indices(fit_indices) != hashes["fit"] or
                common.digest_indices(dev_indices) != hashes["development"]):
            raise ValueError(f"Development indices changed for seed {seed}.")
        checkpoint = args.checkpoints / f"seed_{seed}.pkl"
        if digest(checkpoint) != prepared["checkpoints"][str(seed)]:
            raise ValueError(f"Checkpoint mismatch for {seed}.")
        with checkpoint.open("rb") as stream:
            columns, models, cutoffs = pickle.load(stream)
        if columns != numeric:
            raise ValueError("Feature schema mismatch.")
        fit = frame.loc[fit_indices]
        development = frame.loc[dev_indices]
        is_attack = development["label"].eq(1).to_numpy()
        service = development["service"].isin(protocol["service_group"]).to_numpy()
        for condition, groups in conditions.items():
            strata = partitions(fit, development, numeric, groups)
            predictions = {}
            for policy in protocol["routing"]:
                model = POLICIES[policy].get(condition, "default")
                if model not in predictions:
                    predictions[model] = score(common, models[model], development, numeric, groups)
                for calibration in protocol["calibration"]:
                    threshold = cutoffs[(condition, model)][calibration]
                    if calibration == "per_group":
                        threshold = np.where(service, threshold[1], threshold[0])
                    alarm = predictions[model] > threshold
                    for name, mask in strata.items():
                        attacks, normals = is_attack & mask, (~is_attack) & mask
                        records.append({
                            "seed": seed, "condition": condition, "policy": policy,
                            "calibration": calibration, "stratum": name,
                            "n_attack": int(attacks.sum()), "n_normal": int(normals.sum()),
                            "caught": int((attacks & alarm).sum()),
                            "false_alerts": int((normals & alarm).sum()),
                        })
        print(f"Audited development seed {seed}", flush=True)
    detail = pd.DataFrame(records)
    assert len(detail) == 700
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        detail.to_csv(stream, index=False)


if __name__ == "__main__":
    main()
