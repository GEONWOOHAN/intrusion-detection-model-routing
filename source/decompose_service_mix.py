"""Post-evaluation decomposition of FPR changes, without inference or retuning."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
from statistics import mean


SERVICES = ("dns", "http", "other")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--holdout", type=Path, required=True)
    cli.add_argument("--development", type=Path, required=True)
    cli.add_argument("--heldout-counts", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()

    with args.holdout.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    known = {
        "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559",
        "7ec02e7e44d72bd265716b33fda0c7f2188b658e3a4ae1aa2c4b306134cd818c",
    }
    if checksum not in known:
        raise ValueError("Unexpected held-out CSV checksum.")
    # Only the benign service proportions are extracted from the held-out CSV.
    with args.holdout.open(encoding="utf-8-sig", newline="") as stream:
        counts = Counter(
            row["service"] if row["service"] in ("dns", "http") else "other"
            for row in csv.DictReader(stream)
            if row["label"] == "0"
        )
    if counts.total() != 37000:
        raise ValueError("Unexpected benign support in held-out CSV.")

    key = ("seed", "condition", "policy", "calibration")
    development = {
        (*(r[k] for k in key), r["stratum"]): r
        for r in read(args.development)
        if r["stratum"] in SERVICES
    }
    by_condition = {}
    for evaluation in read(args.heldout_counts):
        identity = tuple(evaluation[k] for k in key)
        strata = [development[(*identity, group)] for group in SERVICES]
        fp = [int(r["false_alerts"]) for r in strata]
        support = [int(r["n_normal"]) for r in strata]
        original = sum(fp) / sum(support)
        mix_only = sum(
            f / n * counts[group] / counts.total()
            for f, n, group in zip(fp, support, SERVICES, strict=True)
        )
        heldout = int(evaluation["fp"]) / int(evaluation["n_normal"])
        by_condition.setdefault(identity[1:], []).append((original, mix_only, heldout))

    with args.out.open("x", encoding="utf-8", newline="") as stream:
        fields = [
            "condition", "policy", "calibration", "development_fpr", "mix_only_fpr",
            "heldout_fpr", "development_exceedances", "mix_only_exceedances",
            "heldout_exceedances",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for identity, repeats in sorted(by_condition.items()):
            if len(repeats) != 5:
                raise ValueError(f"Unexpected fit count for {identity}")
            columns = tuple(zip(*repeats, strict=True))
            rates = [mean(column) for column in columns]
            exceeds = [sum(rate > 0.005 for rate in column) for column in columns]
            writer.writerow(dict(zip(fields, (*identity, *rates, *exceeds), strict=True)))
    print(f"Benign held-out support by service: {dict(counts)}")


if __name__ == "__main__":
    main()
