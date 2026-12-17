"""Measure serialized deployment size and batch-one latency on development flows."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import pickle
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd

from analyze_han import read_common


ROOT = Path(__file__).resolve().parent
POLICIES = ("masked", "two_model", "full_router")


def build_models(common, frame, numeric, seed, meta, fraction, fit, **train_options):
    base = frame.loc[fit]
    augmented, copied_rows = common.augmenter(frame, fit, numeric, seed, fraction, masked=True)
    if common.digest_indices(copied_rows) != meta["augmentation_hashes"][f"{seed}:{fraction:g}"]:
        raise ValueError("Fitting augmentation differs from the main development run.")
    masked = common.train_model(
        base.assign(**dict.fromkeys(common.FLAGS, 1.0)), [*numeric, *common.FLAGS],
        seed, meta["jobs"], meta["trees"],
        extra=(augmented, frame.loc[copied_rows, "label"].to_numpy()), **train_options,
    )
    models = {"masked": masked}
    for condition in common.CONDITIONS:
        hidden = set(common.GROUPS.get(condition, ()))
        available = [feature for feature in numeric if feature not in hidden]
        models["full_" + condition] = common.train_model(
            base, available, seed, meta["jobs"], meta["trees"], **train_options,
        )
    return models


def prepare_deployments(common, fitted, threshold_tables, seed, threads):
    runtime = {}
    sizes = {}
    for name, (prep, classifier) in fitted.items():
        prep_bytes = pickle.dumps(prep, protocol=5)
        weights = classifier.get_booster().save_raw(raw_format="ubj")
        booster = common.xgboost.Booster()
        booster.load_model(weights)
        booster.set_param({"nthread": threads, "device": "cpu"})
        runtime[name] = (pickle.loads(prep_bytes), booster)
        sizes[name] = (len(prep_bytes), len(weights))
    routes = {
        "masked": {condition: "masked" for condition in common.CONDITIONS},
        "two_model": {condition: "full_volume" if condition == "volume" else "masked"
                      for condition in common.CONDITIONS},
        "full_router": {condition: "full_" + condition for condition in common.CONDITIONS},
    }
    configuration = {}
    size_records = []
    for policy, assignments in routes.items():
        thresholds = {
            condition: float(threshold_tables[
                "masked" if model == "masked" else "router"
            ].loc[(seed, condition), "threshold"])
            for condition, model in assignments.items()
        }
        configuration[policy] = {
            condition: (runtime[model], thresholds[condition])
            for condition, model in assignments.items()
        }
        files = set(assignments.values())
        meta_bytes = len(json.dumps(
            {"routes": assignments, "thresholds": thresholds}, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8"))
        prep_bytes = sum(sizes[model][0] for model in files)
        model_bytes = sum(sizes[model][1] for model in files)
        size_records.append({
            "seed": seed, "policy": policy, "models_stored": len(files),
            "preprocessing_bytes": prep_bytes, "xgboost_bytes": model_bytes,
            "routing_metadata_bytes": meta_bytes, "total_bytes": prep_bytes + model_bytes + meta_bytes,
        })
    return configuration, size_records


def predict(entry, rows):
    (preprocess, booster), _ = entry
    return booster.inplace_predict(preprocess.transform(rows))


def flag(entry, row):
    return bool(predict(entry, row).item() > entry[1])


def validate_predictions(common, bundles, views, dev, thresholds, seed):
    y = dev["label"].to_numpy()
    for policy, reference in (("masked", "masked"), ("full_router", "router")):
        for condition in common.CONDITIONS:
            entry = bundles[policy][condition]
            flags = predict(entry, views[condition]) > entry[1]
            prior = thresholds[reference].loc[(seed, condition)]
            if int(flags[y == 0].sum()) != int(prior.false_positives):
                raise ValueError(f"{policy} false-positive count mismatch for seed {seed}, {condition}.")
            if int(flags[y == 1].sum()) != int(prior.true_positives):
                raise ValueError(f"{policy} recall count mismatch for seed {seed}, {condition}.")


def benchmark(common, bundles, views, seed, n_samples):
    rng = np.random.default_rng(seed + 3901)
    indices = rng.choice(len(next(iter(views.values()))), size=n_samples, replace=False)
    events = [(condition, views[condition].iloc[[i]]) for i in indices for condition in common.CONDITIONS]
    for condition, view in views.items():
        first = view.iloc[[0]]
        for policy in POLICIES:
            for _ in range(8):
                flag(bundles[policy][condition], first)

    records = []
    for event_index in rng.permutation(len(events)):
        condition, row = events[event_index]
        for policy_index in rng.permutation(len(POLICIES)):
            policy = POLICIES[policy_index]
            start = perf_counter_ns()
            flag(bundles[policy][condition], row)
            elapsed = perf_counter_ns() - start
            records.append({
                "seed": seed, "condition": condition, "policy": policy,
                "sample": int(event_index), "latency_us": elapsed / 1000,
            })
    return records


def latency_summary(timings, keys):
    return timings.groupby(keys, as_index=False, sort=False).agg(
        runs=("latency_us", "size"), p50_us=("latency_us", "median"),
        p95_us=("latency_us", lambda values: values.quantile(0.95)),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "Cost_Benchmark")
    parser.add_argument("--samples", type=int, default=120, help="Rows per seed and condition")
    parser.add_argument("--cpu-label", default=platform.processor(), help="Reported CPU model")
    args = parser.parse_args()
    if not 10 <= args.samples <= 1000:
        parser.error("--samples must be between 10 and 1000.")
    common = read_common(args.common)
    results = args.results
    meta = json.loads((results / "masked" / "metadata.json").read_text(encoding="utf-8"))
    prior = json.loads((results / "router" / "metadata.json").read_text(encoding="utf-8"))
    if meta["quick"] or tuple(meta["seeds"]) != common.SEEDS or meta["versions"] != common.VERSIONS:
        raise ValueError("Use the regular three-seed development output and pinned libraries.")
    for key in ("jobs", "trees", "seeds", "versions", "split_hashes", "training_sha256"):
        if prior[key] != meta[key]:
            raise ValueError(f"Saved model runs differ in {key}.")

    selection = pd.read_csv(results / "merge" / "augmentation_selection.csv")
    fraction = float(selection.loc[selection["selected"], "fraction"].item())
    mask = pd.read_csv(results / "masked" / "metrics.csv", float_precision="round_trip")
    router = pd.read_csv(results / "router" / "metrics.csv", float_precision="round_trip")
    thresholds = {
        "masked": mask.loc[mask["fraction"].eq(fraction)].set_index(["seed", "condition"]),
        "router": router.loc[router["model"].eq("router")].set_index(["seed", "condition"]),
    }
    frame, numeric = common.load_data(common.DATA)
    records = []
    size_records = []
    for seed in meta["seeds"]:
        fit, cal, dev_ids = common.split_rows(frame, seed)
        actual = {kind: common.digest_indices(rows) for kind, rows in
                  (("fit", fit), ("cal", cal), ("development", dev_ids))}
        if meta["split_hashes"][str(seed)] != actual:
            raise ValueError(f"Seed {seed} split did not reproduce.")
        print(f"Fitting and serializing the models for seed {seed}.", flush=True)
        fitted = build_models(common, frame, numeric, seed, meta, fraction, fit)
        deployments, sizes = prepare_deployments(common, fitted, thresholds, seed, meta["jobs"])
        dev = frame.loc[dev_ids]
        views = {condition: common.feature_view(dev, numeric, condition, flags=True)
                 for condition in common.CONDITIONS}
        validate_predictions(common, deployments, views, dev, thresholds, seed)
        print(f"Validated deployment scores and timing single-flow requests for seed {seed}.", flush=True)
        records.extend(benchmark(common, deployments, views, seed, args.samples))
        size_records.extend(sizes)

    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    timing = pd.DataFrame(records)
    sizes = pd.DataFrame(size_records)
    stats = latency_summary(timing, ["policy"])
    size_stats = sizes.groupby("policy", as_index=False, sort=False).agg(
        mean_bytes=("total_bytes", "mean"), min_bytes=("total_bytes", "min"),
        max_bytes=("total_bytes", "max"), models_stored=("models_stored", "first"),
    )
    summary = size_stats.merge(stats, on="policy", validate="one_to_one")
    summary["mean_kib"] = summary["mean_bytes"] / 1024
    tables = {
        "cost_summary.csv": summary,
        "storage_by_seed.csv": sizes,
        "latency_by_policy_condition.csv": latency_summary(timing, ["policy", "condition"]),
        "latency_by_seed.csv": latency_summary(timing, ["seed", "policy"]),
        "latency_samples.csv": timing,
    }
    for name, table in tables.items():
        table.to_csv(output / name, index=False, encoding="utf-8-sig")
    details = {
        "cpu": args.cpu_label, "system": platform.system(), "python": platform.python_version(),
        "threads": meta["jobs"], "versions": meta["versions"], "seeds": meta["seeds"],
        "sample_rows_per_seed_per_condition": args.samples,
        "timed": "Select one model, transform one prepared input row, predict and check alarm.",
        "size": "Sum of uncompressed UBJ model, protocol 5 preprocessor pickle, and JSON routing metadata.",
        "split_hashes": meta["split_hashes"],
        "common_code_sha256": hashlib.sha256(args.common.read_bytes()).hexdigest(),
    }
    (output / "benchmark_metadata.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(summary.round(2).to_string(index=False), flush=True)
    print(f"Results at {output}", flush=True)


if __name__ == "__main__":
    main()

