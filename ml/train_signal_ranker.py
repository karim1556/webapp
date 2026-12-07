"""Fit research rankers from the licensed PainMonit clinical or experimental ZIP."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import combinations
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ml.signal_threshold import (
    DEVICE_1_MODEL_PATH, FEATURES, MAX_REFERENCE_AGE_SECONDS, MODEL_PATH, WINDOW_SIZE,
    rank_score, window_features,
)

FS = 250
TICK_SECONDS = 2
MIN_RATING_DIFFERENCE = 2
MIN_SEPARATION_SECONDS = (WINDOW_SIZE - 1) * TICK_SECONDS + 8
REPORT_GUARD_SECONDS = 2
CLINICAL_FILE = re.compile(r"/(P\d+)_\d+/P\d+_\d+\.csv$")
EXPERIMENTAL_FILE = re.compile(r"/(S_\d+)-synchronised-data\.csv$")
PULSE_FILTER = butter(3, (0.5, 4), btype="bandpass", fs=FS, output="sos")
ECG_FILTER = butter(3, (5, 20), btype="bandpass", fs=FS, output="sos")
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def pulse_rate(block, ecg=False):
    """Extract BPM using only the trailing 8 seconds available at a packet."""
    if len(block) != 8 * FS or not np.isfinite(block).all():
        return None
    filtered = sosfiltfilt(ECG_FILTER if ecg else PULSE_FILTER, block)
    if ecg:
        # Detect QRS energy peaks independently of ECG lead polarity.
        filtered = np.convolve(filtered ** 2, np.ones(FS // 12) / (FS // 12), mode="same")
    amplitude = np.quantile(filtered, 0.9) - np.quantile(filtered, 0.1)
    if amplitude <= 1e-7:
        return None
    peaks, _ = find_peaks(filtered, distance=0.3 * FS, prominence=0.25 * amplitude)
    intervals = np.diff(peaks) / FS
    plausible = intervals[(60 / 200 <= intervals) & (intervals <= 60 / 35)]
    if len(plausible) < 4 or len(plausible) < 0.8 * len(intervals):
        return None
    typical = np.median(plausible)
    if np.median(np.abs(plausible - typical)) > 0.2 * typical:
        return None
    return float(60 / typical)


def study_windows(frame, channel, anchors, ratings, *, guard_seconds):
    seconds = frame["Seconds"].to_numpy()
    signal = frame[channel].to_numpy()
    packet_times = np.arange(8, int(seconds[-1]) + 1, TICK_SECONDS)
    rows = []
    for ts in packet_times:
        stop = np.searchsorted(seconds, ts, side="left")
        start = np.searchsorted(seconds, ts - 8, side="left")
        bpm = pulse_rate(signal[start:stop], ecg=channel == "Ecg")
        rows.append({"ts": (EPOCH + timedelta(seconds=int(ts))).isoformat(),
                     "heart_rate": bpm, "finger_detected": bpm is not None})
    windows = []
    seen = set()
    for report_time, rating in zip(anchors, ratings):
        end = np.searchsorted(packet_times, report_time - guard_seconds, side="right")
        if end < WINDOW_SIZE or not 0 <= rating <= 10 or end in seen:
            continue
        seen.add(end)
        features = window_features(rows[end - WINDOW_SIZE:end])
        if features is not None:
            windows.append((float(packet_times[end - 1]), float(rating), np.array(features)))
    return windows


def experimental_ratings(frame):
    # Stimulus timing selects alignment only. The target is the person's CoVAS report.
    seconds = frame["Seconds"].to_numpy()
    temperature = frame["Heater_cleaned"].to_numpy()
    covas = frame["COVAS"].to_numpy()
    starts = np.flatnonzero((temperature[:-1] == 32) & (temperature[1:] > 32)) + 1
    times, ratings = [], []
    for start in starts:
        end = np.searchsorted(seconds, seconds[start] + 9)
        if end >= len(covas) or not np.all(temperature[start:end] > 32):
            continue
        instant = seconds[end]
        final_seconds = covas[np.searchsorted(seconds, instant - 3):end]
        if len(final_seconds) and np.isfinite(final_seconds).all():
            times.append(instant)
            ratings.append(float(np.median(final_seconds)) / 10)
    return times, ratings


def study_pairs(path, channel):
    deltas, labels, groups = [], [], []
    rated_rows = usable_windows = sessions = 0
    ecg = channel == "Ecg"
    with ZipFile(path) as source:
        for name in sorted(source.namelist()):
            match = (EXPERIMENTAL_FILE if ecg else CLINICAL_FILE).search(name)
            if not match:
                continue
            usecols = ["Seconds", channel, *(["Heater_cleaned", "COVAS"] if ecg else ["Pain rates"])]
            with source.open(name) as file:
                frame = pd.read_csv(file, sep=";", decimal=",", usecols=usecols)
            if ecg:
                anchors, ratings = experimental_ratings(frame)
            else:
                label_rows = frame.loc[frame["Pain rates"].notna()]
                anchors, ratings = label_rows["Seconds"].to_numpy(), label_rows["Pain rates"].to_numpy()
            sessions += 1
            rated_rows += len(ratings)
            windows = study_windows(frame, channel, anchors, ratings, guard_seconds=0 if ecg else REPORT_GUARD_SECONDS)
            usable_windows += len(windows)
            for (earlier, older_rating, previous), (later, rating, current) in combinations(windows, 2):
                difference = rating - older_rating
                if (not MIN_SEPARATION_SECONDS <= later - earlier <= MAX_REFERENCE_AGE_SECONDS
                        or abs(difference) < MIN_RATING_DIFFERENCE):
                    continue
                deltas.append(current - previous)
                labels.append(int(difference > 0))
                groups.append(match[1])
    return np.asarray(deltas), np.asarray(labels), np.asarray(groups), {
        "recordings": sessions, "ratings": rated_rows, "usable_windows": usable_windows,
    }


def weights_for(deltas, labels, people):
    # Symmetric pairs remove chronological orientation as a training shortcut.
    counts = Counter(people)
    sample_weights = np.array([1 / counts[person] for person in people])
    sample_weights *= len(people) / np.sum(sample_weights)
    X = np.concatenate((deltas, -deltas))
    y = np.concatenate((labels, 1 - labels))
    weights = np.tile(sample_weights, 2)
    scaler = StandardScaler(with_mean=False).fit(X, sample_weight=weights)
    model = LogisticRegression(C=0.1, fit_intercept=False).fit(
        scaler.transform(X), y, sample_weight=weights,
    )
    return model.coef_[0] / scaler.scale_


def evaluate(deltas, labels, people):
    outcome, baseline, cut_low, cut_high = [], [], [], []
    for develop, holdout in GroupKFold(n_splits=min(5, len(set(people)))).split(deltas, labels, people):
        # Calibrate the cutoff using predictions from separately held-out development people.
        lows = []
        for fit, calibrate in GroupKFold(n_splits=4).split(deltas[develop], labels[develop], people[develop]):
            fit, calibrate = develop[fit], develop[calibrate]
            ws = weights_for(deltas[fit], labels[fit], people[fit])
            lows.extend(rank_score(-deltas[i] if labels[i] else deltas[i], ws) for i in calibrate)
        threshold = max(0.5001, float(np.quantile(lows, 0.90, method="higher")))
        ws = weights_for(deltas[develop], labels[develop], people[develop])
        for i in holdout:
            direction = 1 if labels[i] else -1
            score = rank_score(direction * deltas[i], ws)
            outcome.append((people[i], float(np.sign(score - 0.5) / 2 + 0.5)))
            baseline.append((people[i], float(np.sign(direction * deltas[i][0]) / 2 + 0.5)))
            cut_low.append((people[i], float(1 - score >= threshold)))
            cut_high.append((people[i], float(score >= threshold)))

    def person_means(records):
        pairs = pd.DataFrame(records, columns=["person", "value"])
        return pairs.groupby("person").value.mean().to_numpy()

    person_rank = person_means(outcome)
    person_baseline = person_means(baseline)
    rng = np.random.default_rng(490)
    resample = rng.integers(0, len(person_rank), (2500, len(person_rank)))
    return {
        "ranking_accuracy": float(person_rank.mean()),
        "ranking_95pct_subject_bootstrap": np.quantile(person_rank[resample].mean(axis=1), [.025, .975]).tolist(),
        "median_heart_rate_baseline_accuracy": float(person_baseline.mean()),
        "difference_vs_baseline_95pct_subject_bootstrap": np.quantile(
            (person_rank - person_baseline)[resample].mean(axis=1), [.025, .975],
        ).tolist(),
        "lower_rated_pairs_above_cutoff": float(person_means(cut_low).mean()),
        "higher_rated_pairs_above_cutoff": float(person_means(cut_high).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official PMCD.zip or PMED.zip")
    parser.add_argument("--channel", choices=("Bvp_RB", "Bvp", "Ecg"), default="Bvp_RB")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ecg = args.channel == "Ecg"
    output = args.output or (DEVICE_1_MODEL_PATH if ecg else MODEL_PATH)
    deltas, labels, people, coverage = study_pairs(args.archive, args.channel)
    subject_count = len(set(people))
    if subject_count < 10:
        raise SystemExit(f"Usable paired comparisons span only {subject_count} participants")
    validation = evaluate(deltas, labels, people)
    ws = weights_for(deltas, labels, people)
    # Use out-of-fold lower-window scores for the final research cutoff as well.
    lower_scores = []
    for fit, calibrate in GroupKFold(n_splits=5).split(deltas, labels, people):
        fold_ws = weights_for(deltas[fit], labels[fit], people[fit])
        lower_scores.extend(rank_score(-deltas[i] if labels[i] else deltas[i], fold_ws) for i in calibrate)
    artifact = {
        "dataset": "PainMonit Experimental Dataset v3" if ecg else "PainMonit Clinical Dataset v3",
        "study_doi": "10.1038/s41597-024-03878-w",
        "channel": args.channel, "features": list(FEATURES), "weights": ws.tolist(),
        "threshold": max(0.5001, float(np.quantile(lower_scores, 0.90, method="higher"))),
        "participant_count": subject_count, "pair_count": len(labels),
        "coverage": coverage, "validation": validation, "window_packets": WINDOW_SIZE,
    }
    output.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    print(json.dumps(artifact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
