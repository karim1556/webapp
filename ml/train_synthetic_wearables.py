"""Generate synthetic wearable recordings and fit offline simulation benchmarks."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from ml.signal_threshold import (
    MAX_PACKET_GAP_SECONDS, REFERENCE_SAMPLES, WINDOW_SIZE, _seconds, window_features,
)
from ml.synthetic_wearable import DEVICE_FIELDS, SCENARIOS, simulate_session


SEED = 490
SPLIT_SIZES = {"train": 256, "calibration": 80, "test": 128, "challenge": 96}
SUMMARY_NAMES = ("level", "reference_delta", "short_change", "spread")
WINDOW_STRIDE = 3
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "synthetic_benchmark"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"


def feature_names(device):
    return [f"{key}__{summary}" for key in DEVICE_FIELDS[device] for summary in SUMMARY_NAMES]


def window_vector(device, reference, current):
    """Compute features from sensor values in two consecutive causal windows."""
    if len(reference) != WINDOW_SIZE or len(current) != WINDOW_SIZE:
        return None
    if not window_features(reference) or not window_features(current):
        return None
    if not 0 < _seconds(current[0]) - _seconds(reference[-1]) <= MAX_PACKET_GAP_SECONDS:
        return None

    def values(rows, key, minimum):
        samples = [value for row in rows if (value := row.get(key)) is not None and np.isfinite(value)]
        return np.asarray(samples) if len(samples) >= minimum else np.array([])

    def typical(samples):
        return float(np.median(samples)) if len(samples) else np.nan

    vector = []
    for key in DEVICE_FIELDS[device]:
        recent = values(current, key, 12)
        baseline = values(reference, key, 12)
        head = values(current[:10], key, 4)
        tail = values(current[-7:], key, 4)
        level = typical(recent)
        spread = float(np.subtract(*np.quantile(recent, (0.75, 0.25)))) if len(recent) else np.nan
        vector.extend((level, level - typical(baseline), typical(tail) - typical(head), spread))
    return np.asarray(vector)


def generate(device, output, seed, split_sizes):
    rng = np.random.default_rng(seed)
    by_split = {}
    with gzip.open(output, "wt", encoding="utf-8", newline="") as file:
        writer = None
        for split, session_count in split_sizes.items():
            features, labels, scenarios = [], [], []
            total = rejected = packet_count = active_windows = 0
            scenario_order = np.resize(SCENARIOS, session_count)
            rng.shuffle(scenario_order)
            for index, scenario in enumerate(scenario_order):
                wearer = f"{device}:{split}:{index:04}"
                rows = list(simulate_session(device, rng, wearer, split, str(scenario)))
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                packet_count += len(rows)
                for end in range(REFERENCE_SAMPLES, len(rows) + 1, WINDOW_STRIDE):
                    total += 1
                    label = rows[end - 1]["synthetic_episode_active"]
                    active_windows += label
                    middle = end - WINDOW_SIZE
                    vector = window_vector(device, rows[end - REFERENCE_SAMPLES:middle], rows[middle:end])
                    if vector is None:
                        rejected += 1
                        continue
                    features.append(vector)
                    labels.append(label)
                    scenarios.append(str(scenario))
            by_split[split] = {
                "features": np.asarray(features), "labels": np.asarray(labels), "scenarios": np.asarray(scenarios),
                "sessions": session_count, "packets": packet_count, "total_windows": total,
                "rejected_windows": rejected, "active_windows": active_windows,
            }
    return by_split


def choose_cutoff(probabilities, labels):
    negative = probabilities[labels == 0]
    if not len(negative):
        raise ValueError("Calibration needs simulated windows without an active episode.")
    limit = float(np.quantile(negative, 0.90, method="higher"))
    return min(1.0, float(np.nextafter(limit, 1.0)))


def metrics(test, probability, cutoff):
    labels = test["labels"]
    predicted = probability >= cutoff
    scenario_counts = {}
    for scenario in SCENARIOS:
        keep = test["scenarios"] == scenario
        scenario_counts[scenario] = {
            "scored_windows": int(sum(keep)),
            "above_cutoff": int(sum(predicted[keep])),
            "active_labels": int(sum(labels[keep])),
        }
    return {
        "simulated_sessions": test["sessions"],
        "packets": test["packets"],
        "scored_windows": len(labels),
        "abstained_windows": test["rejected_windows"],
        "coverage": len(labels) / test["total_windows"],
        "roc_auc": float(roc_auc_score(labels, probability)),
        "average_precision": float(average_precision_score(labels, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "sensitivity_at_cutoff": float(np.mean(predicted[labels == 1])),
        "detection_including_abstentions": float(sum(predicted & (labels == 1)) / test["active_windows"]),
        "false_crossings_at_cutoff": float(np.mean(predicted[labels == 0])),
        "scenarios": scenario_counts,
    }


def train(device, data_dir, model_dir, split_sizes):
    seed = SEED + (1 if device == "device_1" else 2)
    dataset = data_dir / f"{device}_synthetic.csv.gz"
    splits = generate(device, dataset, seed, split_sizes)
    train_rows, calibration = splits["train"], splits["calibration"]
    with threadpool_limits(limits=2):
        model = HistGradientBoostingClassifier(
            max_iter=140, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=30,
            l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=seed,
        ).fit(train_rows["features"], train_rows["labels"])
        # Typical pulse change is a transparent baseline evaluated on identical windows.
        baseline = LogisticRegression(class_weight="balanced").fit(train_rows["features"][:, [1]], train_rows["labels"])
        cutoff = choose_cutoff(model.predict_proba(calibration["features"])[:, 1], calibration["labels"])
        results = {}
        for split in ("test", "challenge"):
            samples = splits[split]
            probability = model.predict_proba(samples["features"])[:, 1]
            report = metrics(samples, probability, cutoff)
            report["pulse_delta_baseline_auc"] = float(roc_auc_score(
                samples["labels"], baseline.predict_proba(samples["features"][:, [1]])[:, 1],
            ))
            results[split] = report

    artifact = model_dir / f"{device}_benchmark.joblib"
    metadata = {
        "device": device, "evidence": "synthetic_only", "seed": seed, "features": feature_names(device),
        "window_packets": WINDOW_SIZE, "reference_packets": WINDOW_SIZE, "cutoff": cutoff,
        "sklearn_version": sklearn_version, "validation": results,
    }
    joblib.dump({**metadata, "estimator": model}, artifact, compress=3)
    return {
        **metadata,
        "dataset": dataset.name,
        "model": artifact.name,
        "generated_packets": sum(part["packets"] for part in splits.values()),
        "split_sessions": {name: part["sessions"] for name, part in splits.items()},
        "training_windows": len(train_rows["labels"]),
        "calibration_windows": len(calibration["labels"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    report = {"devices": {}}
    for device in ("device_2", "device_1"):
        result = train(device, args.data_dir, args.model_dir, SPLIT_SIZES)
        report["devices"][device] = result
        print(f"{device}: {result['generated_packets']:,} packets · "
              f"test balanced accuracy {result['validation']['test']['balanced_accuracy']:.1%} · "
              f"challenge balanced accuracy {result['validation']['challenge']['balanced_accuracy']:.1%}",
              flush=True)
    (args.data_dir / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
