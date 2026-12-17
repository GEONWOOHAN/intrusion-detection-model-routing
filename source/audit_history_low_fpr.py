"""Check low-FPR separation and the effect of score ties for a compound outage."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_han import read_common
from combined_outages import mixed_augmentation
from compare_history_outage_training import augmentation_designs, scenario_definitions, view, WORKLOAD
from extra_development import outcome


def empirical_point(scores, labels, cap_bp):
    normals = scores[labels == 0]
    budget = len(normals) * cap_bp // 10000
    boundary = len(normals) - budget - 1
    cutoff = np.partition(normals, boundary)[boundary]
    stats = outcome(scores, labels, cutoff)
    tied = scores == cutoff
    tied_normal = int(tied[labels == 0].sum())
    tied_attack = int(tied[labels == 1].sum())
    fraction = (budget - stats["false_alerts"]) / tied_normal
    if not (0.0 <= fraction <= 1.0):
        raise ValueError("Tie interpolation went outside the false-alert budget.")
    expected = (stats["caught"] + fraction * tied_attack) / stats["attack_count"]
    return {
        "fpr_cap_bp": cap_bp, "false_alert_budget": budget, **stats,
        "tied_normal": tied_normal, "tied_attack": tied_attack,
        "expected_recall_at_exact_budget": expected,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    common = read_common(args.common)
    root = Path(__file__).resolve().parent
    meta = json.loads((root / "All_Pair_Holdouts" / "metadata.json").read_text(encoding="utf-8"))
    stored = pd.read_csv(root / "History_Outage_Training" / "matched_fpr_by_seed.csv").set_index(
        ["seed", "model", "condition", "fpr_cap_bp"]
    )
    if not meta["development_only"] or meta["versions"] != common.VERSIONS:
        raise ValueError("Different development setup or library versions.")
    data, numeric = common.load_data(common.DATA)
    groups = tuple(combinations(common.GROUPS, 2))
    scenarios = scenario_definitions(common.GROUPS)
    rows = []
    for seed in meta["seeds"]:
        fit, cal, dev = common.split_rows(data, seed)
        recorded = meta["split_hashes"][str(seed)]
        if any(common.digest_indices(ids) != recorded[key]
               for key, ids in (("fit", fit), ("cal", cal), ("development", dev))):
            raise ValueError(f"Split differs for seed {seed}.")
        base = data.loc[fit].assign(**dict.fromkeys(common.FLAGS, 1.0))
        original, ids = common.augmenter(data, fit, numeric, seed, meta["augmentation_fraction"], masked=True)
        if common.digest_indices(ids) != recorded["augmentation"]:
            raise ValueError("Copy rows do not match the original experiment.")
        mixture = mixed_augmentation(common, data, numeric, original, seed, groups)
        designs, _ = augmentation_designs(common, data, numeric, mixture, seed, scenarios)
        evaluation = data.loc[dev]
        labels = evaluation["label"].to_numpy()
        for name in ("original", "history_only", "pair_included"):
            prep, classifier = common.train_model(
                base, numeric + common.FLAGS, seed, meta["jobs"], meta["trees"],
                extra=(designs[name], data.loc[ids, "label"].to_numpy()),
                impute_numeric=False, sparse_output=False,
            )
            matrices = {key: prep.transform(view(common, evaluation, numeric, scenarios[key]))
                        for key in ("history", WORKLOAD)}
            for condition, matrix in matrices.items():
                scores = classifier.get_booster().inplace_predict(matrix).astype(float)
                for cap in (5, 10, 50, 80):
                    record = empirical_point(scores, labels, cap)
                    if cap in (50, 80):
                        earlier = stored.loc[(seed, name, condition, cap)]
                        if any(earlier[key] != record[key] for key in ("caught", "false_alerts")):
                            raise ValueError("Strict-threshold scores differ from the main run.")
                    rows.append({"seed": seed, "model": name, "condition": condition, **record})
        print(f"Seed {seed}: reproduced old metrics and checked tighter FPR caps and ties.", flush=True)
    detailed = pd.DataFrame(rows)
    result = detailed.groupby(["condition", "model", "fpr_cap_bp"], as_index=False).agg(
        strict_fpr=("normal_fpr", "mean"), strict_recall=("attack_recall", "mean"),
        exact_budget_expected_recall=("expected_recall_at_exact_budget", "mean"),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    common.write_csv(detailed, args.out / "by_seed.csv")
    common.write_csv(result, args.out / "summary.csv")
    print(result.loc[result["condition"].eq(WORKLOAD)].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
