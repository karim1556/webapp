"""Research-only model of pulse changes observed before Device 2 SOS marks."""

from math import exp, isfinite
from statistics import median

from ml.signal_threshold import WINDOW_SIZE, usable_mark_window, window_features

# Fixed scaling for bpm, dispersion in bpm, and change in bpm.
SCALES = (10.0, 5.0, 8.0)
MIN_TRAINING_DAYS = 3


def mark_windows(rows, end):
    if not usable_mark_window(rows, end):
        return None
    return window_features(rows[:WINDOW_SIZE]), window_features(rows[WINDOW_SIZE:])


def compare_windows(earlier, recent):
    return tuple((after - before) / scale for before, after, scale in zip(earlier, recent, SCALES))


def mark_example(rows, end):
    windows = mark_windows(rows, end)
    return compare_windows(*windows) if windows is not None else None


def similarity(example, prototype):
    distance = sum((value - target) ** 2 for value, target in zip(example, prototype)) / len(SCALES)
    return round(exp(-distance / 2), 4)


def fit_adaptive(examples):
    """Replay daily summaries in order, reserving the newest day for testing."""
    by_day = {}
    for day, example in examples:
        by_day.setdefault(day, []).append(example)
    dates = sorted(by_day)
    if len(dates) <= MIN_TRAINING_DAYS:
        return None
    daily = [tuple(median(column) for column in zip(*by_day[day])) for day in dates]
    prototype = daily[0]
    for example in daily[1:-1]:
        # Give newer days more weight while limiting the effect of a single outlier.
        prototype = tuple(
            prior + 0.25 * max(-2, min(2, value - prior))
            for prior, value in zip(prototype, example)
        )
    held_out = [similarity(example, prototype) for example in by_day[dates[-1]]]
    return {
        "prototype": prototype,
        "training_days": len(dates) - 1,
        "test_marks": len(held_out),
        "test_similarity": round(median(held_out), 4),
    }


ADAPTIVE_MATCH = 0.8


def validate_combination(prototype, marked, comparisons):
    """Require an added held-out hit and bound added flags on unmarked windows."""
    extra_marks = sum(not baseline and similarity(example, prototype) >= ADAPTIVE_MATCH
                      for example, baseline in marked)
    extra_comparisons = sum(not baseline and similarity(example, prototype) >= ADAPTIVE_MATCH
                            for example, baseline in comparisons)
    return {
        "enabled": len(marked) >= 3 and len(comparisons) >= 10 and extra_marks > 0
        and 10 * extra_comparisons <= len(comparisons),
        "held_out_marks": len(marked), "comparison_windows": len(comparisons),
        "added_mark_hits": extra_marks, "added_comparison_flags": extra_comparisons,
    }


SENSOR_MIN_CHANGE = {"respiration_rate": 2.0, "muscle_spasm_jerk": 1.0}


def threshold_window_value(rows, field):
    if window_features(rows) is None:
        return None
    values = [value for row in rows if row.get("finger_detected") is True
              and type(value := row.get(field)) in (int, float) and isfinite(value)
              and (value > 0 and value != 16 if field == "respiration_rate" else value >= 0)]
    return round(median(values), 2) if len(values) >= 20 else None


def learn_pulse_threshold(training, marked, unmarked, *, min_change=3):
    """Fit an absolute BPM rule and check it on later readings."""
    if len({day for day, _, _ in training}) < 3 or len(marked) < 3 or len(unmarked) < 10:
        return None
    direction = 1 if median(recent - prior for _, prior, recent in training) > 0 else -1
    typical = median(recent for _, _, recent in training)
    bpm = round(typical, 1)
    if sum(direction * (recent - prior) >= min_change for _, prior, recent in training) * 3 < len(training) * 2:
        return None
    hits = sum(direction * (value - bpm) >= 0 for value in marked)
    extra = sum(direction * (value - bpm) >= 0 for value in unmarked)
    if 3 * hits < 2 * len(marked) or 10 * extra > len(unmarked):
        return None
    return {"bpm": bpm, "direction": "above" if direction > 0 else "below"}
