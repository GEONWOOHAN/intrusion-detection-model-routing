"""Compare operating points and structured partial losses on development data."""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from analyze_han import equal_metrics, read_common

ROOT = Path(__file__).resolve().parent
FPR_LIMITS_BP = (50, 80, 100)
DIRECTIONAL_MASKS = {
    "source_counters": ("spkts", "sbytes", "sloss", "smean", "rate", "sload"),
    "destination_counters": (
        "dpkts", "dbytes", "dloss", "dmean", "rate", "dload", "response_body_len",
    ),
}


def outcome(scores, labels, threshold):
    normal, attack = labels == 0, labels == 1
    alerted = scores > threshold
    false_alerts = int(alerted[normal].sum())
    caught = int(alerted[attack].sum())
    return {
        "threshold": float(threshold), "normal_count": int(normal.sum()),
        "attack_count": int(attack.sum()), "false_alerts": false_alerts, "caught": caught,
        "normal_fpr": false_alerts / normal.sum(), "attack_recall": caught / attack.sum(),
    }


def measured_points(scores, labels):
    """Return empirical recall under each FPR cap, including score ties."""
    normal_scores = scores[labels == 0]
    for limit in FPR_LIMITS_BP:
        budget = len(normal_scores) * limit // 10000
        boundary = len(normal_scores) - budget - 1
        threshold = np.partition(normal_scores, boundary)[boundary]
        record = outcome(scores, labels, threshold)
        if record["false_alerts"] > budget:
            raise ValueError("Empirical threshold violated the false-alarm cap.")
        yield {"fpr_cap_bp": limit, "false_alert_budget": budget, **record}


def paired_development(masked, router):
    left = masked.loc[masked["partition"].eq("development"), ["seed", "condition", "row", "label", "score"]]
    right = router.loc[router["partition"].eq("development"), left.columns]
    paired = left.merge(right, on=["seed", "condition", "row"], suffixes=("_masked", "_router"),
                        how="outer", indicator=True, validate="one_to_one")
    if not paired["_merge"].eq("both").all() or not paired["label_masked"].eq(paired["label_router"]).all():
        raise ValueError("Evaluation rows or labels differ between methods.")
    return paired.drop(columns="_merge")


def score_partial(common, dev, numeric, fitted, columns):
    prep, classifier = fitted
    view = common.feature_view(dev, numeric, "clean", flags=True)
    view[list(columns)] = np.nan
    view["available_volume"] = 0.0
    return classifier.predict_proba(prep.transform(view))[:, 1].astype(float)


def partial_development(common, paired, meta, fraction, old_masked, old_router):
    frame, numeric = common.load_data(common.DATA)
    if set().union(*map(set, DIRECTIONAL_MASKS.values())) != set(common.GROUPS["volume"]):
        raise ValueError("Both directional masks should reconstruct the original volume outage.")

    records = []
    matched = []
    volume = paired.loc[paired["condition"].eq("volume")]
    for seed in meta["seeds"]:
        fit, _, dev_ids = common.split_rows(frame, seed)
        current = volume.loc[volume["seed"].eq(seed)].set_index("row").loc[dev_ids]
        y = current["label_masked"].to_numpy()
        dev = frame.loc[dev_ids]
        if not np.array_equal(y, dev["label"].to_numpy()):
            raise ValueError("Unexpected labels in the volume development partition.")
        extra, extra_ids = common.augmenter(frame, fit, numeric, seed, fraction, masked=True)
        if common.digest_indices(extra_ids) != meta["augmentation_hashes"][f"{seed}:{fraction:g}"]:
            raise ValueError("Masked augmentation rows do not match the original model.")
        fitted = common.train_model(
            frame.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0)),
            [*numeric, *common.FLAGS], seed, meta["jobs"], meta["trees"],
            extra=(extra, frame.loc[extra_ids, "label"].to_numpy()),
        )
        full_mask = score_partial(common, dev, numeric, fitted, common.GROUPS["volume"])
        if not np.array_equal(full_mask, current["score_masked"].to_numpy()):
            raise ValueError("Reproduced masked scores differ on the original volume outage.")
        thresholds = {
            "masked_keep_visible": float(old_masked.loc[(seed, "volume"), "threshold"]),
            "route_to_volume_specialist": float(old_router.loc[(seed, "volume"), "threshold"]),
        }
        volume_router = current["score_router"].to_numpy()
        for condition, columns in {**DIRECTIONAL_MASKS, "full_volume": common.GROUPS["volume"]}.items():
            available = full_mask if condition == "full_volume" else score_partial(common, dev, numeric, fitted, columns)
            # On the specialist route the remaining volume columns are excluded by the model.
            candidates = {"masked_keep_visible": available, "route_to_volume_specialist": volume_router}
            for model, scores in candidates.items():
                identifiers = {"seed": seed, "condition": condition, "model": model,
                               "masked_volume_columns": len(columns)}
                records.append({**identifiers, **outcome(scores, y, thresholds[model])})
                for point in measured_points(scores, y):
                    matched.append({**identifiers, **point})
        print(f"Compared directional losses for seed {seed}.", flush=True)
    return pd.DataFrame(records), pd.DataFrame(matched)


def summaries(records, by):
    return records.groupby(by, sort=False, as_index=False).agg(
        mean_fpr=("normal_fpr", "mean"), mean_recall=("attack_recall", "mean"),
        max_fpr=("normal_fpr", "max"), min_recall=("attack_recall", "min"),
        max_recall=("attack_recall", "max"), n_splits=("seed", "nunique"),
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--common", type=Path, required=True)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, default=ROOT / "Extra_Development")
    args = cli.parse_args()
    common = read_common(args.common)
    results = args.results
    meta = json.loads((results / "masked" / "metadata.json").read_text(encoding="utf-8"))
    if meta["quick"] or meta["versions"] != common.VERSIONS or tuple(meta["seeds"]) != common.SEEDS:
        raise ValueError("Use the regular three-seed results and matching package versions.")
    selection = pd.read_csv(results / "merge" / "augmentation_selection.csv")
    fraction = float(selection.loc[selection["selected"], "fraction"].item())
    masked = pd.read_csv(results / "masked" / "scores.csv.gz", float_precision="round_trip")
    masked = masked.loc[masked["fraction"].eq(fraction)]
    print(f"Using selected masked augmentation {fraction:.0%}.", flush=True)
    router, _, replay = common.train_role(SimpleNamespace(
        role="router", data=common.DATA, quick=False, jobs=meta["jobs"],
    ))
    for key in ("seeds", "trees", "jobs", "versions", "split_hashes", "training_sha256"):
        if replay[key] != meta[key]:
            raise ValueError(f"Router used a different {key} from the saved masked run.")
    router = router.loc[router["model"].eq("router")]
    router_metrics, _ = common.evaluate(router, {"router": ("condition",)})
    old_router = pd.read_csv(results / "router" / "metrics.csv", float_precision="round_trip")
    equal_metrics(old_router.loc[old_router["model"].eq("router")], router_metrics)
    print("Reproduced original per-seed router thresholds and counts.", flush=True)

    paired = paired_development(masked, router)
    matched = []
    for (seed, condition), subset in paired.groupby(["seed", "condition"], sort=False):
        y = subset["label_masked"].to_numpy()
        for model in ("masked", "router"):
            for point in measured_points(subset[f"score_{model}"].to_numpy(), y):
                matched.append({"seed": seed, "condition": condition, "model": model, **point})
    matched = pd.DataFrame(matched)
    old_masked = pd.read_csv(results / "masked" / "metrics.csv", float_precision="round_trip")
    old_masked = old_masked.loc[old_masked["fraction"].eq(fraction)].set_index(["seed", "condition"])
    fixed, partial_matched = partial_development(
        common, paired, meta, fraction, old_masked, router_metrics.set_index(["seed", "condition"]),
    )
    # Confirm that the full-volume rows of the new test give the original metrics.
    for model, reference in [("masked_keep_visible", old_masked),
                             ("route_to_volume_specialist", router_metrics.set_index(["seed", "condition"]))]:
        replayed = fixed.loc[fixed["model"].eq(model) & fixed["condition"].eq("full_volume")].set_index("seed")
        expected = reference.xs("volume", level="condition")
        for col in ("normal_fpr", "attack_recall"):
            np.testing.assert_allclose(replayed.loc[expected.index, col], expected[col], rtol=0, atol=1e-12)

    tables = {
        "matched_fpr_by_seed.csv": matched,
        "matched_fpr_summary.csv": summaries(matched, ["condition", "model", "fpr_cap_bp"]),
        "partial_volume_fixed_by_seed.csv": fixed,
        "partial_volume_fixed_summary.csv": summaries(fixed, ["condition", "model", "masked_volume_columns"]),
        "partial_volume_matched_by_seed.csv": partial_matched,
        "partial_volume_matched_summary.csv": summaries(partial_matched, ["condition", "model", "fpr_cap_bp"]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / name, encoding="utf-8-sig", index=False)
    print("3-seed means on the volume outage at matched FPR caps:")
    summary = tables["matched_fpr_summary.csv"]
    print(summary.loc[summary["condition"].eq("volume")].round(6).to_string(index=False))
    print("Partial volume loss with thresholds from full-volume calibration:")
    print(tables["partial_volume_fixed_summary.csv"].round(6).to_string(index=False))
    print("Partial volume loss at a matched 0.8% FPR cap:")
    summary = tables["partial_volume_matched_summary.csv"]
    print(summary.loc[summary["fpr_cap_bp"].eq(80)].round(6).to_string(index=False))
    print(f"Saved CSVs to {args.out}")


if __name__ == "__main__":
    main()

