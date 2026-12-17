"""Measure deployment size for the actual dense NaN routing policies."""

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

from analyze_han import read_common
from benchmark_cost import build_models, prepare_deployments, validate_predictions


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    common = read_common(args.common)
    reference = Path(__file__).resolve().parent / "Native_Missing_Comparison"
    meta = json.loads((reference / "metadata.json").read_text(encoding="utf-8"))
    if (
        not meta["development_only"]
        or meta["versions"] != common.VERSIONS
        or meta["training_sha256"] != common.TRAIN_SHA256
    ):
        raise ValueError("Use the matching development data and pinned libraries.")
    meta["augmentation_hashes"] = meta["augmented_rows"]

    metrics = pd.read_csv(reference / "calibrated_by_seed.csv", float_precision="round_trip")
    metrics = metrics.loc[metrics["preprocessing"].eq("nan_dense")]
    thresholds = {
        name: metrics.loc[metrics["model"].eq(name)].set_index(["seed", "condition"])
        for name in ("masked", "router")
    }
    frame, numeric = common.load_data(common.DATA)
    records = []
    for seed in meta["seeds"]:
        fit, cal, dev_ids = common.split_rows(frame, seed)
        actual = {name: common.digest_indices(rows) for name, rows in
                  (("fit", fit), ("cal", cal), ("development", dev_ids))}
        if actual != meta["split_hashes"][str(seed)]:
            raise ValueError(f"Seed {seed} split changed.")
        models = build_models(
            common, frame, numeric, seed, meta, meta["augmented_fraction"], fit,
            impute_numeric=False, sparse_output=False,
        )
        bundles, sizes = prepare_deployments(common, models, thresholds, seed, meta["jobs"])
        dev = frame.loc[dev_ids]
        views = {
            condition: common.feature_view(dev, numeric, condition, flags=True)
            for condition in common.CONDITIONS
        }
        validate_predictions(common, bundles, views, dev, thresholds, seed)
        records.extend(sizes)
        print(f"Seed {seed}: reloaded dense bundles and verified development alerts.", flush=True)

    sizes = pd.DataFrame(records)
    summary = sizes.groupby("policy", as_index=False, sort=False).agg(
        models=("models_stored", "first"), mean_bytes=("total_bytes", "mean"),
        min_bytes=("total_bytes", "min"), max_bytes=("total_bytes", "max"),
    )
    summary["mean_kib"] = summary["mean_bytes"] / 1024
    args.out.mkdir(parents=True, exist_ok=False)
    common.write_csv(sizes, args.out / "storage_by_seed.csv")
    common.write_csv(summary, args.out / "storage_summary.csv")
    audit = {
        "development_only": True, "preprocessing": "nan_dense",
        "seeds": meta["seeds"], "trees": meta["trees"], "versions": meta["versions"],
        "training_sha256": meta["training_sha256"], "models_fitted": 5 * len(meta["seeds"]),
        "size_definition": "Uncompressed UBJ booster, protocol-5 preprocessing pickle, and routing/threshold JSON.",
        "verification": "Reloaded models reproduce development false-positive and true-positive counts.",
    }
    (args.out / "metadata.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
