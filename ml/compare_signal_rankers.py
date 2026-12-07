"""Exploratory, nested participant-held-out analysis of short-window features."""

import argparse
from collections import Counter
from datetime import timedelta
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ml.signal_threshold import MAX_REFERENCE_AGE_SECONDS, WINDOW_SIZE, window_features
from ml.train_signal_ranker import (
    CLINICAL_FILE, EXPERIMENTAL_FILE, EPOCH, ECG_FILTER, FS, PULSE_FILTER, REPORT_GUARD_SECONDS,
    experimental_ratings, pulse_rate,
)

QUALITY_CHANNELS = ("rolling_hrv", "optical_breath")
VARIANTS = {
    "long_pulse": (0, 1, 2),
    "short_pulse": (0, 3, 4, 5, 6),
    "combined_pulse": tuple(range(7)),
    "median_pulse": (0,),
}


def beat_variability_and_respiration(block, ecg):
    """Use up to 24 past seconds to estimate the optional research signals."""
    if len(block) != 24 * FS or not np.isfinite(block).all():
        return None, None
    filtered = sosfiltfilt(ECG_FILTER if ecg else PULSE_FILTER, block)
    if ecg:
        filtered = np.convolve(filtered ** 2, np.ones(FS // 12) / (FS // 12), mode="same")
    later = filtered[-8 * FS:]
    amplitude = np.quantile(later, .9) - np.quantile(later, .1)
    if amplitude <= 1e-7:
        return None, None
    peaks, _ = find_peaks(filtered, distance=0.3 * FS, prominence=0.25 * amplitude)
    ibi = np.diff(peaks) / FS
    valid = (ibi >= .3) & (ibi <= 60 / 35)
    recent = peaks[:-1] >= 16 * FS
    plausible = ibi[recent & valid]
    if len(plausible) < 4 or len(plausible) < .8 * recent.sum():
        return None, None
    rate_interval = np.median(plausible)
    if np.median(np.abs(plausible - rate_interval)) > .2 * rate_interval:
        return None, None
    tail_ibi = ibi[-16:]
    tail_valid = valid[-16:] & (np.abs(tail_ibi - rate_interval) <= .3 * rate_interval)
    adjacent = tail_valid[1:] & tail_valid[:-1]
    hrv = 1000 * float(np.sqrt(np.mean(np.diff(tail_ibi)[adjacent] ** 2))) if sum(adjacent) >= 8 else None

    rr = None
    if not ecg:
        smooth = float(ibi[0])
        rising = False
        last_peak = None
        last_valid = None
        for interval, rising_peak, ok in zip(ibi, peaks[1:] / FS, valid):
            if not ok or abs(interval - rate_interval) > .3 * rate_interval:
                last_peak = None
                rising = False
                continue
            previous = smooth
            smooth = .7 * smooth + .3 * interval
            if smooth > previous:
                rising = True
            elif smooth < previous and rising:
                rising = False
                if last_peak is not None and 2 <= rising_peak - last_peak <= 7.5:
                    instant = 60 / (rising_peak - last_peak)
                    rr = instant if rr is None else .75 * rr + .25 * instant
                    last_valid = rising_peak
                last_peak = rising_peak
        if last_valid is None or last_valid < 14:
            rr = None
    return hrv, rr


def short_features(rows):
    recent = [r["heart_rate"] for r in rows[-5:] if r["finger_detected"]]
    middle = [r["heart_rate"] for r in rows[-10:] if r["finger_detected"]]
    early = [r["heart_rate"] for r in rows[:12] if r["finger_detected"]]
    if len(recent) < 3 or len(middle) < 7:
        return None
    recent_median = np.median(recent)
    early_median = np.median(early)
    additional = [
        recent_median,
        recent_median - early_median,
        np.median(middle) - early_median,
        np.median(np.abs(np.asarray(recent) - recent_median)),
    ]
    for channel in QUALITY_CHANNELS:
        earlier = [r[channel] for r in rows[:12] if r[channel] is not None]
        latter = [r[channel] for r in rows[-5:] if r[channel] is not None]
        if len(earlier) >= 8 and len(latter) >= 3:
            additional.extend([np.median(latter), np.median(latter) - np.median(earlier)])
        else:
            additional.extend([np.nan, np.nan])
    return additional


def extract(path, channel):
    ecg = channel == "Ecg"
    pairs, groups, labels = [], [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            match = (EXPERIMENTAL_FILE if ecg else CLINICAL_FILE).search(name)
            if not match:
                continue
            with archive.open(name) as file:
                label_columns = ["Heater_cleaned", "COVAS"] if ecg else ["Pain rates"]
                frame = pd.read_csv(file, sep=";", decimal=",", usecols=["Seconds", channel, *label_columns])
            if ecg:
                marks, ratings = experimental_ratings(frame)
            else:
                marked = frame.loc[frame["Pain rates"].notna()]
                marks, ratings = marked.Seconds.to_numpy(), marked["Pain rates"].to_numpy()
            times = frame.Seconds.to_numpy()
            wave = frame[channel].to_numpy()
            packet_times = np.arange(8, int(times[-1]) + 1, 2)
            rows = []
            for tick in packet_times:
                end = np.searchsorted(times, tick)
                short_start = np.searchsorted(times, tick - 8)
                hr = pulse_rate(wave[short_start:end], ecg=ecg)
                hrv, rr = None, None
                if tick >= 24 and hr is not None:
                    long_start = np.searchsorted(times, tick - 24)
                    hrv, rr = beat_variability_and_respiration(wave[long_start:end], ecg)
                rows.append({
                    "ts": (EPOCH + timedelta(seconds=int(tick))).isoformat(),
                    "heart_rate": hr,
                    "finger_detected": hr is not None,
                    "rolling_hrv": hrv,
                    "optical_breath": rr,
                })
            eligible = []
            seen = set()
            guard = 0 if ecg else REPORT_GUARD_SECONDS
            for mark, rating in zip(marks, ratings):
                end = np.searchsorted(packet_times, mark - guard, side="right")
                if end < WINDOW_SIZE or end in seen:
                    continue
                seen.add(end)
                window = rows[end - WINDOW_SIZE:end]
                feat = window_features(window)
                more = short_features(window) if feat is not None else None
                if more is not None:
                    eligible.append((packet_times[end - 1], rating, np.asarray((*feat, *more))))
            for (first, earlier_rating, earlier), (last, later_rating, later) in combinations(eligible, 2):
                # The final five packets and their pulse extraction support do not overlap.
                # Earlier contextual features may overlap within a person.
                difference = later_rating - earlier_rating
                if 20 <= last - first <= MAX_REFERENCE_AGE_SECONDS and abs(difference) >= 2:
                    pairs.append(later - earlier)
                    labels.append(int(difference > 0))
                    groups.append(match[1])
    return np.asarray(pairs, dtype=float).reshape(-1, 11), np.asarray(labels), np.asarray(groups)


def fit(x, y, people, c, nonlinear):
    counts = Counter(people)
    weights = np.array([1 / counts[p] for p in people])
    weights *= len(people) / weights.sum()
    x = np.concatenate([x, -x])
    y = np.concatenate([y, 1 - y])
    weights = np.tile(weights, 2)
    scaler = StandardScaler(with_mean=False).fit(x, sample_weight=weights)

    def transform(data):
        z = scaler.transform(data)
        if nonlinear:
            return np.column_stack([z, np.clip(z, -1, 1)])
        return z

    model = LogisticRegression(C=c, fit_intercept=False).fit(transform(x), y, sample_weight=weights)
    return lambda data: model.decision_function(transform(data))


def person_means(values, people):
    return np.array([np.mean(values[people == person]) for person in np.unique(people)])


def nested(x, y, groups, variants):
    settings = [(name, cols, c, nonlinear) for name, cols in variants.items()
                for c in (0.03, 0.3, 3) for nonlinear in (False, True)]
    orientation = 2 * y - 1
    oof, base, threshold_hit, false_hit = (np.zeros(len(y)) for _ in range(4))
    configs = []
    for develop, holdout in GroupKFold(n_splits=5).split(x, y, groups):
        inner = list(GroupKFold(n_splits=4).split(x[develop], y[develop], groups[develop]))
        candidate_results = []
        for name, cols, c, nonlinear in settings:
            scored = np.zeros(len(develop))
            for fit_idx, check_idx in inner:
                a, b = develop[fit_idx], develop[check_idx]
                model = fit(x[a][:, cols], y[a], groups[a], c, nonlinear)
                scored[check_idx] = orientation[b] * model(x[b][:, cols])
            quality = person_means((1 + np.sign(scored)) / 2, groups[develop]).mean()
            candidate_results.append((quality, scored, name, cols, c, nonlinear))
        _, scores, name, cols, c, nonlinear = max(candidate_results, key=lambda item: item[0])
        configs.append([name, c, nonlinear])
        model = fit(x[develop][:, cols], y[develop], groups[develop], c, nonlinear)
        held = orientation[holdout] * model(x[holdout][:, cols])
        cutoff = max(1e-6, float(np.quantile(-scores, 0.90, method="higher")))
        oof[holdout] = (1 + np.sign(held)) / 2
        threshold_hit[holdout] = held >= cutoff
        false_hit[holdout] = -held >= cutoff
        baseline = fit(x[develop, :1], y[develop], groups[develop], 0.3, False)
        base[holdout] = (1 + np.sign(orientation[holdout] * baseline(x[holdout, :1]))) / 2
    oof, base = person_means(oof, groups), person_means(base, groups)
    rng = np.random.default_rng(490)
    indices = rng.integers(0, len(oof), size=(2500, len(oof)))
    return {
        "participants": len(oof),
        "pairs": len(y),
        "rank": oof.mean(),
        "rank_interval": np.quantile(oof[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        "fitted_pulse_baseline": base.mean(),
        "improvement_interval": np.quantile((oof - base)[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        "higher_rating_crossings": person_means(threshold_hit, groups).mean(),
        "lower_rating_crossings": person_means(false_hit, groups).mean(),
        "outer_models": configs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official PainMonit PMCD.zip or PMED.zip")
    parser.add_argument("--channel", choices=("Bvp_RB", "Ecg"), default="Bvp_RB")
    args = parser.parse_args()
    x, y, people = extract(args.archive, args.channel)
    variants = {
        "multiscale_hr": (np.isfinite(x[:, :7]).all(axis=1), VARIANTS),
        "multiscale_with_hrv": (
            np.isfinite(x[:, :9]).all(axis=1), {**VARIANTS, "pulse_and_hrv": tuple(range(9))},
        ),
    }
    if args.channel != "Ecg":
        cols = (*range(7), 9, 10)
        variants["multiscale_with_optical_respiration"] = (
            np.isfinite(x[:, cols]).all(axis=1), {**VARIANTS, "pulse_and_optical_respiration": cols},
        )
    result = {"channel": args.channel, "all_comparisons": len(y), "experiments": {}}
    for name, (keep, configuration) in variants.items():
        count = len(set(people[keep]))
        if count < 15:
            result["experiments"][name] = {
                "status": "insufficient_participants", "participants": count, "pairs": int(keep.sum()),
            }
            continue
        metrics = nested(x[keep], y[keep], people[keep], configuration)
        metrics["passed_gate"] = bool(
            metrics["rank_interval"][0] > 0.5
            and metrics["improvement_interval"][0] > 0
            and metrics["higher_rating_crossings"] > metrics["lower_rating_crossings"]
        )
        result["experiments"][name] = metrics
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
