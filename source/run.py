"""Common development experiments for AI Lab's missing-feature IDS project."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import vstack
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
import xgboost


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "UNSW_NB15_training-set.csv"
TRAIN_SHA256 = "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"
SEEDS = (42, 123, 2026)
GROUPS = {
    "timing": ("dur", "sinpkt", "dinpkt", "sjit", "djit", "tcprtt",
               "synack", "ackdat", "rate", "sload", "dload"),
    "volume": ("spkts", "dpkts", "sbytes", "dbytes", "rate", "sload",
               "dload", "sloss", "dloss", "smean", "dmean", "response_body_len"),
    "tcp": ("sttl", "dttl", "swin", "dwin", "stcpb", "dtcpb",
            "ct_state_ttl", "tcprtt", "synack", "ackdat"),
}
CONDITIONS = ("clean", *GROUPS)
CATEGORICAL = ["proto", "service", "state"]
FLAGS = ["available_" + group for group in GROUPS]
TARGET_FPR = 0.01
METRIC_KEYS = ["seed", "model", "fraction", "condition", "threshold_rule"]
VERSIONS = {
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
}


def digest_indices(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def load_data(path):
    with path.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != TRAIN_SHA256:
        raise ValueError("Data checksum mismatch. Obtain the training CSV listed in the source README.")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    excluded = {"id", "attack_cat", "label", *CATEGORICAL}
    numeric = [column for column in frame if column not in excluded]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)
    fingerprint = pd.util.hash_pandas_object(frame[numeric + CATEGORICAL], index=False)
    conflicts = frame["label"].groupby(fingerprint).transform("nunique").gt(1)
    retained = frame.loc[~conflicts & ~fingerprint.duplicated()]
    print(f"Rows: {len(frame):,} raw, {len(retained):,} after deduplication", flush=True)
    return retained, numeric


def split_rows(frame, seed):
    fit, rest = train_test_split(
        frame.index.to_numpy(), test_size=0.30,
        stratify=frame["attack_cat"], random_state=seed,
    )
    cal, dev = train_test_split(
        rest, test_size=0.50, stratify=frame.loc[rest, "attack_cat"],
        random_state=seed + 1,
    )
    return fit, cal, dev


def feature_view(rows, numeric, condition, flags=False):
    view = rows[numeric + CATEGORICAL].copy()
    if flags:
        for group in GROUPS:
            view["available_" + group] = float(group != condition)
    if condition != "clean":
        # Specialists lack these columns; preserve the remaining columns.
        columns = [column for column in GROUPS[condition] if column in view]
        view[columns] = np.nan
    return view


def augmenter(frame, fit, numeric, seed, fraction, masked):
    rng = np.random.default_rng(seed + 2026)
    selected = rng.choice(fit, size=int(len(fit) * fraction), replace=False)
    extra = feature_view(frame.loc[selected], numeric, "clean", flags=True)
    if masked:
        assignments = rng.integers(len(GROUPS), size=len(extra))
        for group_number, (group, columns) in enumerate(GROUPS.items()):
            rows = extra.index[assignments == group_number]
            extra.loc[rows, list(columns)] = np.nan
            extra.loc[rows, "available_" + group] = 0.0
    return extra, selected


def train_model(rows, numeric, seed, jobs, trees, extra=None, *, impute_numeric=True, sparse_output=True):
    numeric_prep = make_pipeline(SimpleImputer(strategy="median"), RobustScaler()) if impute_numeric else RobustScaler()
    prep = ColumnTransformer(
        [
            ("numeric", numeric_prep, numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output), CATEGORICAL),
        ],
        sparse_threshold=1.0 if sparse_output else 0.0,
    )
    matrix = prep.fit_transform(rows)
    labels = rows["label"].to_numpy()
    if extra is not None:
        extra_view, extra_labels = extra
        extra_matrix = prep.transform(extra_view)
        if sparse_output:
            matrix = vstack([matrix, extra_matrix], format="csr")
        else:
            matrix = np.concatenate([matrix, extra_matrix], axis=0)
        labels = np.concatenate([labels, extra_labels])
    model = xgboost.XGBClassifier(
        n_estimators=trees, max_depth=4, learning_rate=0.07, subsample=0.85,
        colsample_bytree=0.85, objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", n_jobs=jobs, random_state=seed,
    )
    model.fit(matrix, labels)
    return prep, model


def scores_for(fitted, cal, dev, numeric, condition, flags=False):
    prep, model = fitted
    outputs = []
    for name, rows in (("cal_normal", cal), ("development", dev)):
        score = model.predict_proba(prep.transform(feature_view(rows, numeric, condition, flags)))[:, 1]
        outputs.append(pd.DataFrame({
            "partition": name, "condition": condition, "row": rows.index,
            "label": rows["label"].to_numpy(), "attack_cat": rows["attack_cat"].to_numpy(),
            "score": score.astype(float),
        }))
    return pd.concat(outputs, ignore_index=True)


def evaluate(scores, rules):
    rows = []
    families = []
    setup = ["seed", "model", "fraction"]
    for key, group in scores.groupby(setup, sort=False):
        calibration = group.loc[group["partition"] == "cal_normal"]
        limits = calibration.groupby("condition")["score"].quantile(
            1 - TARGET_FPR, interpolation="higher",
        )
        dev = group.loc[group["partition"] == "development"]
        for condition, evaluation in dev.groupby("condition", sort=False):
            labels = evaluation["label"].to_numpy()
            normal = labels == 0
            attack = labels == 1
            n_normal, n_attack = int(normal.sum()), int(attack.sum())
            for rule in rules[key[1]]:
                threshold_key = "clean" if rule == "clean" else condition
                threshold = float(limits[threshold_key])
                predict = evaluation["score"].to_numpy() > threshold
                false_positives = int(predict[normal].sum())
                true_positives = int(predict[attack].sum())
                row = dict(zip(METRIC_KEYS, (*key, condition, rule), strict=True))
                rows.append({
                    **row, "threshold": threshold, "n_normal": n_normal, "n_attack": n_attack,
                    "false_positives": false_positives, "true_positives": true_positives,
                    "normal_fpr": false_positives / n_normal, "attack_recall": true_positives / n_attack,
                })
                attack_rows = evaluation.loc[attack, ["attack_cat"]].assign(detected=predict[attack])
                for family, subset in attack_rows.groupby("attack_cat", sort=True):
                    count = int(subset["detected"].sum())
                    families.append({
                        **row, "attack_cat": family, "n_attack": len(subset),
                        "true_positives": count, "attack_recall": count / len(subset),
                    })
    return pd.DataFrame(rows), pd.DataFrame(families)


def summarize(metrics):
    return metrics.groupby(METRIC_KEYS[1:], sort=False, as_index=False).agg(
        fpr_mean=("normal_fpr", "mean"), fpr_max=("normal_fpr", "max"),
        recall_mean=("attack_recall", "mean"), recall_std=("attack_recall", "std"),
        n_seeds=("seed", "nunique"),
    )


def train_role(args):
    frame, numeric = load_data(args.data)
    seeds = (42,) if args.quick else SEEDS
    trees = 12 if args.quick else 250
    fractions = (0.25, 0.50, 1.00) if args.role == "masked" else (0.50,)
    score_records = []
    splits = {}
    selections = {}
    for seed in seeds:
        fit, cal, dev = split_rows(frame, seed)
        train = frame.loc[fit]
        cal_normal = frame.loc[cal].loc[lambda rows: rows["label"] == 0]
        evaluation = frame.loc[dev]
        splits[str(seed)] = {kind: digest_indices(ids) for kind, ids in
                             (("fit", fit), ("cal", cal), ("development", dev))}
        print(f"{args.role}: seed {seed}, fit/cal/dev = {len(fit)}/{len(cal)}/{len(dev)}", flush=True)
        if args.role == "router":
            full = train_model(train, numeric, seed, args.jobs, trees)
            for condition in CONDITIONS:
                base = scores_for(full, cal_normal, evaluation, numeric, condition)
                score_records.append(base.assign(seed=seed, model="full", fraction=0.0))
                if condition == "clean":
                    routed = base
                else:
                    use = [column for column in numeric if column not in GROUPS[condition]]
                    specialist = train_model(train, use, seed, args.jobs, trees)
                    routed = scores_for(specialist, cal_normal, evaluation, use, condition)
                score_records.append(routed.assign(seed=seed, model="router", fraction=0.0))
        else:
            for fraction in fractions:
                extra, selection = augmenter(frame, fit, numeric, seed, fraction, args.role == "masked")
                selections[f"{seed}:{fraction:g}"] = digest_indices(selection)
                print(f"  augmentation {fraction:.0%}: {len(selection):,} copied rows", flush=True)
                train_ready = train.assign(**dict.fromkeys(FLAGS, 1.0))
                fitted = train_model(
                    train_ready, numeric + FLAGS, seed, args.jobs, trees,
                    extra=(extra, frame.loc[selection, "label"].to_numpy()),
                )
                for condition in CONDITIONS:
                    rows = scores_for(fitted, cal_normal, evaluation, numeric, condition, flags=True)
                    score_records.append(rows.assign(seed=seed, model=args.role, fraction=fraction))
    scores = pd.concat(score_records, ignore_index=True)
    rules = {"full": ("clean",), "router": ("condition",)} if args.role == "router" else {
        args.role: ("condition",),
    }
    metadata = {
        "role": args.role, "development_only": True, "quick": args.quick,
        "training_sha256": TRAIN_SHA256, "seeds": list(seeds), "trees": trees,
        "target_fpr": TARGET_FPR, "jobs": args.jobs, "versions": VERSIONS,
        "split_hashes": splits, "augmentation_hashes": selections,
    }
    return scores, rules, metadata


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def save_role(out, metrics, families, metadata, scores=None):
    out.mkdir(parents=True, exist_ok=False)
    write_csv(metrics, out / "metrics.csv")
    write_csv(families, out / "by_attack.csv")
    write_csv(summarize(metrics), out / "summary.csv")
    if scores is not None:
        scores.to_csv(out / "scores.csv.gz", index=False, compression="gzip")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}", flush=True)


def read_metadata(root, role, quick):
    path = root / role / "metadata.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run the role or copy its complete results folder.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (meta["role"] != role or meta["quick"] != quick or not meta["development_only"]
            or meta["training_sha256"] != TRAIN_SHA256):
        raise ValueError(f"An incompatible run was found in {path}.")
    return meta


def compare_thresholds(root, quick, out):
    meta = read_metadata(root, "masked", quick)
    scores = pd.read_csv(root / "masked" / "scores.csv.gz", float_precision="round_trip")
    metrics, families = evaluate(scores, {"masked": ("clean", "condition")})
    save_role(out, metrics, families, {**meta, "role": "thresholds"})


def merge(root, quick, out):
    roles = ("router", "masked", "duplicate", "thresholds")
    metadata = {role: read_metadata(root, role, quick) for role in roles}
    shared_keys = ("seeds", "trees", "target_fpr", "jobs", "versions", "split_hashes")
    if any(metadata[role][key] != metadata["masked"][key] for role in roles for key in shared_keys):
        raise ValueError("Result folders differ in split, model settings, CPU threads or package versions. Check metadata.json.")
    for key, value in metadata["duplicate"]["augmentation_hashes"].items():
        if metadata["masked"]["augmentation_hashes"].get(key) != value:
            raise ValueError("The 50% control copies different fitting rows from masked augmentation.")
    if metadata["masked"]["augmentation_hashes"] != metadata["thresholds"]["augmentation_hashes"]:
        raise ValueError("Threshold results came from a different masked run.")
    model_roles = roles[:3]
    metrics = pd.concat(
        [pd.read_csv(root / role / "metrics.csv") for role in model_roles], ignore_index=True,
    )
    summary = summarize(metrics)
    masked = summary.loc[summary["model"] == "masked"]
    choices = masked.groupby("fraction", as_index=False).agg(
        worst_condition_recall=("recall_mean", "min"),
        highest_condition_mean_fpr=("fpr_mean", "max"), highest_seed_fpr=("fpr_max", "max"),
    )
    choices["meets_mean_fpr_target"] = choices["highest_condition_mean_fpr"] <= TARGET_FPR
    eligible = choices.loc[choices["meets_mean_fpr_target"]]
    if len(eligible):
        best = eligible.sort_values(
            ["worst_condition_recall", "highest_condition_mean_fpr", "fraction"],
            ascending=[False, True, True],
        ).iloc[0]
    else:
        best = choices.sort_values(
            ["highest_condition_mean_fpr", "worst_condition_recall", "fraction"],
            ascending=[True, False, True],
        ).iloc[0]
    chosen = float(best["fraction"])
    choices["selected"] = choices["fraction"] == chosen
    main_table = summary.loc[(summary["model"].isin(["full", "router"])) |
                             ((summary["model"] == "masked") & (summary["fraction"] == chosen))]
    paired = metrics.loc[(metrics["model"] == "router") |
                         ((metrics["model"] == "masked") & (metrics["fraction"] == chosen))].pivot(
        index=["seed", "condition"], columns="model", values=["attack_recall", "normal_fpr"],
    )
    deltas = pd.DataFrame({
        "router_recall_gain_pp": 100 * (paired["attack_recall"]["router"] - paired["attack_recall"]["masked"]),
        "router_fpr_change_pp": 100 * (paired["normal_fpr"]["router"] - paired["normal_fpr"]["masked"]),
    }).reset_index()
    out.mkdir(parents=True, exist_ok=False)
    write_csv(choices, out / "augmentation_selection.csv")
    write_csv(main_table, out / "main_table.csv")
    write_csv(deltas, out / "paired_deltas.csv")
    write_csv(summary.loc[(summary["fraction"] == 0.50) & summary["model"].isin(["masked", "duplicate"])],
              out / "duplicate_control.csv")
    threshold_summary = pd.read_csv(root / "thresholds" / "summary.csv")
    write_csv(threshold_summary.loc[threshold_summary["fraction"] == chosen], out / "threshold_comparison.csv")
    families = pd.concat(
        [pd.read_csv(root / role / "by_attack.csv") for role in model_roles], ignore_index=True,
    )
    write_csv(families, out / "by_attack.csv")
    print(f"Selected masked augmentation: {chosen:.0%}. Saved comparison files: {out}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("router", "masked", "duplicate", "thresholds", "merge"))
    parser.add_argument("--data", type=Path, default=DATA, help="Path to the UNSW-NB15 training CSV")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="Results root")
    parser.add_argument("--jobs", type=int, default=4, help="CPU threads used by each fit")
    parser.add_argument("--quick", action="store_true", help="One seed and 12 trees, for setup checks")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.results / "_quick" if args.quick else args.results
    out = root / args.role
    if out.exists():
        parser.error(f"{out} already exists. Choose a new --results directory to rerun.")
    try:
        if args.role == "thresholds":
            compare_thresholds(root, args.quick, out)
        elif args.role == "merge":
            merge(root, args.quick, out)
        else:
            scores, rules, metadata = train_role(args)
            metrics, families = evaluate(scores, rules)
            save_role(out, metrics, families, metadata, scores if args.role == "masked" else None)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

