"""Evaluate simultaneous feature group loss on the existing development splits."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_han import read_common
from extra_development import outcome, summaries


HERE = Path(__file__).resolve().parent


def hide_groups(view, rows, groups, definitions):
    columns = sorted({column for group in groups for column in definitions[group]})
    view.loc[rows, columns] = np.nan
    view.loc[rows, [f"available_{group}" for group in groups]] = 0.0


def mixed_augmentation(common, frame, numeric, single, seed, pairs):
    """Use the same selected rows and replace half of the single-group masks."""
    rng = np.random.default_rng(seed + 17027)
    mixed = single.copy()
    to_replace = rng.permutation(mixed.index.to_numpy())[: len(mixed) // 2]
    mixed.loc[to_replace] = common.feature_view(
        frame.loc[to_replace], numeric, "clean", flags=True,
    )
    for groups, rows in zip(pairs, np.array_split(to_replace, len(pairs)), strict=True):
        hide_groups(mixed, rows, groups, common.GROUPS)
    return mixed


def score(common, fitted, rows, numeric, groups):
    view = common.feature_view(rows, numeric, "clean", flags=True)
    if groups:
        hide_groups(view, view.index, groups, common.GROUPS)
    prep, model = fitted
    return model.predict_proba(prep.transform(view))[:, 1].astype(float)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--common", required=True, type=Path)
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "Combined_Outages")
    args = cli.parse_args()
    common = read_common(args.common)
    meta = json.loads((args.results / "masked" / "metadata.json").read_text(encoding="utf-8"))
    if meta["quick"] or meta["versions"] != common.VERSIONS or tuple(meta["seeds"]) != common.SEEDS:
        raise ValueError("Use the regular three-seed artifacts and the recorded dependency versions.")
    reference = pd.read_csv(args.results / "masked" / "scores.csv.gz", float_precision="round_trip")
    selection = pd.read_csv(args.results / "merge" / "augmentation_selection.csv")
    fraction = float(selection.loc[selection["selected"], "fraction"].item())
    reference = reference.loc[reference["fraction"].eq(fraction)]
    frame, numeric = common.load_data(common.DATA)
    if meta["training_sha256"] != common.TRAIN_SHA256 or meta["target_fpr"] != common.TARGET_FPR:
        raise ValueError("Training data or calibration target changed.")

    pairs = list(combinations(common.GROUPS, 2))
    singles = [(), *((group,) for group in common.GROUPS)]
    conditions = {"+".join(groups) or "clean": groups for groups in [*singles, *pairs]}
    records = []
    for seed in meta["seeds"]:
        fit_ids, cal_ids, dev_ids = common.split_rows(frame, seed)
        split_ids = dict(zip(("fit", "cal", "development"), (fit_ids, cal_ids, dev_ids), strict=True))
        checksums = {name: common.digest_indices(ids) for name, ids in split_ids.items()}
        if checksums != meta["split_hashes"][str(seed)]:
            raise ValueError(f"Split mismatch for seed {seed}.")
        cal = frame.loc[cal_ids].loc[lambda rows: rows["label"].eq(0)]
        dev = frame.loc[dev_ids]
        train = frame.loc[fit_ids].assign(**dict.fromkeys(common.FLAGS, 1.0))
        single, chosen = common.augmenter(frame, fit_ids, numeric, seed, fraction, masked=True)
        if common.digest_indices(chosen) != meta["augmentation_hashes"][f"{seed}:{fraction:g}"]:
            raise ValueError(f"Augmentation selection mismatch for seed {seed}.")
        mixed = mixed_augmentation(common, frame, numeric, single, seed, pairs)
        extra_labels = frame.loc[chosen, "label"].to_numpy()
        labels = dev["label"].to_numpy()

        for method, extra in (("single_mask", single), ("mixed_masks", mixed)):
            fitted = common.train_model(train, numeric + common.FLAGS, seed, meta["jobs"],
                                        meta["trees"], extra=(extra, extra_labels))
            reused = []
            for name, groups in conditions.items():
                cal_scores = score(common, fitted, cal, numeric, groups)
                dev_scores = score(common, fitted, dev, numeric, groups)
                threshold = np.quantile(cal_scores, 1 - common.TARGET_FPR, method="higher")
                if np.mean(cal_scores > threshold) > common.TARGET_FPR:
                    raise ValueError("Calibration false-alarm cap was exceeded.")
                if method == "single_mask" and len(groups) < 2:
                    expected = reference.loc[reference["seed"].eq(seed) & reference["condition"].eq(name)]
                    for partition, rows, scores in (
                        ("cal_normal", cal, cal_scores), ("development", dev, dev_scores),
                    ):
                        saved = expected.loc[expected["partition"].eq(partition)].set_index("row")
                        np.testing.assert_array_equal(scores, saved.loc[rows.index, "score"].to_numpy())
                    reused.append(threshold)
                identifiers = {"seed": seed, "condition": name, "missing_groups": len(groups), "model": method}
                records.append({**identifiers, "threshold_rule": "condition_calibrated",
                                **outcome(dev_scores, labels, threshold)})
                if method == "single_mask" and len(groups) == 2:
                    records.append({**identifiers, "threshold_rule": "max_known_threshold",
                                    **outcome(dev_scores, labels, max(reused))})
        print(f"Verified baseline and evaluated both training strategies for seed {seed}.", flush=True)

    metrics = pd.DataFrame(records)
    summary_keys = ["condition", "missing_groups", "model", "threshold_rule"]
    summary = summaries(metrics, summary_keys)
    exceedances = metrics.assign(above_target=metrics["normal_fpr"] > common.TARGET_FPR)
    exceedances = exceedances.groupby(summary_keys, as_index=False)["above_target"].sum()
    summary = summary.merge(exceedances, on=summary_keys, validate="one_to_one")
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / "metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "summary.csv", index=False, encoding="utf-8-sig")
    (args.out / "metadata.json").write_text(json.dumps({
        "partition": "development", "training_sha256": common.TRAIN_SHA256,
        "versions": common.VERSIONS, "split_hashes": meta["split_hashes"],
        "target_fpr": common.TARGET_FPR, "augmentation_fraction": fraction,
        "half_selected_rows_reassigned_to_pairwise_masks": True,
        "calibration": "99th percentile with higher interpolation; alarm on strictly greater scores",
        "reused_threshold": "maximum calibrated threshold over clean and single group loss",
        "hidden_columns": {name: sorted({column for group in groups for column in common.GROUPS[group]})
                           for name, groups in conditions.items()},
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

