"""Causal window scoring shared by the clinical trainer and both live feeds."""

from datetime import datetime
from functools import lru_cache
import json
from math import exp, isfinite
from pathlib import Path
from statistics import median, quantiles

WINDOW_SIZE = 25
REFERENCE_SAMPLES = 2 * WINDOW_SIZE
MAX_PACKET_GAP_SECONDS = 7
MAX_REFERENCE_AGE_SECONDS = 180
FEATURES = ("typical_hr", "hr_spread", "recent_hr_change")
MODEL_PATH = Path(__file__).resolve().parent / "models" / "clinical_signal_ranker.json"
DEVICE_1_MODEL_PATH = MODEL_PATH.with_name("ecg_signal_ranker.json")


def _seconds(row):
    return datetime.fromisoformat(row["ts"].replace("Z", "+00:00")).timestamp()


def window_features(rows):
    if len(rows) != WINDOW_SIZE or any(row.get("haptic_active") is True for row in rows):
        return None
    times = [_seconds(row) for row in rows]
    if not 36 <= times[-1] - times[0] <= 65 or any(
        not 0 < later - earlier <= MAX_PACKET_GAP_SECONDS for earlier, later in zip(times, times[1:])
    ):
        return None

    valid = []
    gap = 0
    for index, row in enumerate(rows):
        bpm = row.get("heart_rate")
        if row.get("finger_detected") is True and type(bpm) in (int, float) and 35 <= bpm <= 200:
            valid.append((index, bpm))
            gap = 0
        else:
            gap += 1
            if gap >= 3:
                return None
    if len(valid) < 20 or valid[-1][0] != WINDOW_SIZE - 1:
        return None
    rates = [bpm for _, bpm in valid]
    early = [bpm for index, bpm in valid if index < WINDOW_SIZE // 2]
    late = [bpm for index, bpm in valid if index >= WINDOW_SIZE // 2]
    lower, _, upper = quantiles(rates, n=4, method="inclusive")
    return median(rates), upper - lower, median(late) - median(early)


@lru_cache(maxsize=2)
def load_model(device):
    try:
        path = DEVICE_1_MODEL_PATH if device == "device_1" else MODEL_PATH
        model = json.loads(path.read_text())
        if (model["features"] == list(FEATURES)
                and len(model["weights"]) == len(FEATURES)
                and all(isfinite(weight) for weight in model["weights"])
                and 0.5 <= model["threshold"] < 1):
            return model
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def rank_score(delta, weights):
    logit = sum(value * weight for value, weight in zip(delta, weights))
    return 1 / (1 + exp(-max(-40, min(40, logit))))


def score_windows(rows, model):
    """Return one assessment per packet in ascending timestamp order."""
    if not model:
        return [{"status": "model_unavailable", "score": None} for _ in rows]
    times = [_seconds(row) for row in rows]
    summaries = [None] * (WINDOW_SIZE - 1)
    summaries.extend(window_features(rows[end - WINDOW_SIZE + 1:end + 1])
                     for end in range(WINDOW_SIZE - 1, len(rows)))
    results = []
    threshold = model["threshold"]
    session_start = 0
    reference_end = None
    for end in range(len(rows)):
        if end and not 0 < times[end] - times[end - 1] <= MAX_PACKET_GAP_SECONDS:
            session_start = end
            reference_end = None
        assessment = {"status": "collecting", "score": None}
        if end - session_start >= REFERENCE_SAMPLES - 1:
            candidate = end - WINDOW_SIZE
            if summaries[candidate] is not None:
                reference_end = candidate
            current = summaries[end]
            assessment["status"] = "insufficient_signal"
            if (current is not None and reference_end is not None
                    and times[end] - times[reference_end] <= MAX_REFERENCE_AGE_SECONDS):
                reference = summaries[reference_end]
                delta = [value - prior for value, prior in zip(current, reference)]
                score = rank_score(delta, model["weights"])
                assessment.update(status="above" if score >= threshold else "below",
                                  score=round(score, 4),
                                  pulse_comparison={"earlier": round(reference[0], 2), "recent": round(current[0], 2)},
                                  changes={name: round(value, 2) for name, value in zip(FEATURES, delta)})
        results.append(assessment)
    return results


def usable_mark_window(rows, marked_at):
    """Check two clean, consecutive windows ending shortly before the SOS mark."""
    if len(rows) != REFERENCE_SAMPLES:
        return False
    latest = _seconds(rows[-1])
    return (
        0 <= marked_at.timestamp() - latest <= MAX_PACKET_GAP_SECONDS
        and 0 < _seconds(rows[WINDOW_SIZE]) - _seconds(rows[WINDOW_SIZE - 1]) <= MAX_PACKET_GAP_SECONDS
        and window_features(rows[:WINDOW_SIZE]) is not None
        and window_features(rows[WINDOW_SIZE:]) is not None
    )
