"""Compare all four development detectors under identical empirical FPR caps."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from analyze_han import equal_metrics, read_common
from extra_development import FPR_LIMITS_BP, measured_points, paired_development, summaries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    common = read_common(args.common)
    research = Path(__file__).resolve().parent
    results = research / "results"
    selected = pd.read_csv(research / "Team_Integration" / "augmentation_selection.csv")
    fraction = float(selected.loc[selected["selected"], "fraction"].item())
    masked_meta = common.read_metadata(results, "masked", quick=False)
    duplicate_meta = common.read_metadata(results, "duplicate", quick=False)
    if masked_meta["versions"] != common.VERSIONS:
        raise ValueError("Use the package versions in the team run metadata.")
    frame, numeric = common.load_data(common.DATA)

    duplicate_scores, _, replay = common.train_role(SimpleNamespace(
        role="duplicate", data=common.DATA, quick=False, jobs=masked_meta["jobs"],
    ))
    if replay != duplicate_meta:
        raise ValueError("Replayed duplicate control uses different settings.")
    duplicate_metrics, _ = common.evaluate(duplicate_scores, {"duplicate": ("condition",)})
    equal_metrics(pd.read_csv(results / "duplicate" / "metrics.csv"), duplicate_metrics)

    clean_scores = []
    for seed in common.SEEDS:
        fit, cal, dev = common.split_rows(frame, seed)
        actual = {key: common.digest_indices(indices) for key, indices in
                  (("fit", fit), ("cal", cal), ("development", dev))}
        if actual != masked_meta["split_hashes"][str(seed)]:
            raise ValueError(f"Replayed clean control uses different rows in seed {seed}.")
        fitted = common.train_model(frame.loc[fit], numeric, seed, masked_meta["jobs"], masked_meta["trees"])
        normal = frame.loc[cal].loc[lambda rows: rows["label"].eq(0)]
        for condition in common.CONDITIONS:
            scored = common.scores_for(fitted, normal, frame.loc[dev], numeric, condition)
            clean_scores.append(scored.assign(seed=seed, model="full", fraction=0.0))
        print(f"Scored clean-fit control in seed {seed}.", flush=True)

    clean_scores = pd.concat(clean_scores, ignore_index=True)
    clean_metrics, _ = common.evaluate(clean_scores, {"full": ("condition",)})
    integrated = pd.read_csv(research / "Team_Integration" / "comparison_by_seed.csv")
    equal_metrics(integrated.loc[integrated["model"].eq("full")], clean_metrics)

    masked_scores = pd.read_csv(results / "masked" / "scores.csv.gz", float_precision="round_trip")
    selected_masked = masked_scores.loc[masked_scores["fraction"].eq(fraction)]
    previous = pd.read_csv(research / "Extra_Development" / "matched_fpr_by_seed.csv", float_precision="round_trip")
    records = []
    for name, scores in (("full", clean_scores), ("duplicate", duplicate_scores), ("masked", selected_masked)):
        paired = paired_development(selected_masked, scores)
        for (seed, condition), subset in paired.groupby(["seed", "condition"], sort=False):
            labels = subset["label_masked"].to_numpy()
            for point in measured_points(subset["score_router"].to_numpy(), labels):
                records.append({"seed": seed, "condition": condition, "model": name, **point})

    measured = pd.DataFrame(records)
    keys = ["seed", "condition", "model", "fpr_cap_bp"]
    pd.testing.assert_frame_equal(
        previous.loc[previous["model"].eq("masked")].sort_values(keys).reset_index(drop=True),
        measured.loc[measured["model"].eq("masked")].sort_values(keys).reset_index(drop=True),
        check_exact=False, rtol=1e-12, atol=1e-12,
    )
    combined = pd.concat([measured, previous.loc[previous["model"].eq("router")]], ignore_index=True)
    expected = len(common.SEEDS) * len(common.CONDITIONS) * 4 * len(FPR_LIMITS_BP)
    if len(combined) != expected or combined.duplicated(keys).any():
        raise ValueError("Missing or duplicate low-FPR comparisons.")
    combined = combined.sort_values(keys)
    summary = summaries(combined, ["condition", "model", "fpr_cap_bp"])
    pivot = combined.pivot(index=["seed", "condition", "fpr_cap_bp"], columns="model", values="attack_recall")
    effects = pd.DataFrame({
        "masked_vs_clean_fit_pp": 100 * (pivot["masked"] - pivot["full"]),
        "masked_vs_clean_copies_pp": 100 * (pivot["masked"] - pivot["duplicate"]),
        "router_vs_masked_pp": 100 * (pivot["router"] - pivot["masked"]),
    }).reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("matched_fpr_by_seed.csv", combined), ("matched_fpr_summary.csv", summary),
                        ("paired_recall_deltas.csv", effects)):
        common.write_csv(table, args.out / name)
    print(summary.loc[summary["fpr_cap_bp"].eq(80)].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
