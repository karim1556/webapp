"""Device-specific synthetic sessions for offline research and QA."""

from datetime import datetime, timedelta, timezone

import numpy as np


# These are simulation settings, not clinical limits or pain biomarkers.
# Each field has a nominal level, packet noise, and allowed simulated range.
COMMON = {
    "heart_rate": (75, 1.8, 40, 165),
    "hrv_rmssd": (45, 4, 4, 135),
    "respiration_rate": (15, 1, 6, 35),
    "posture_score": (14, 3, 0, 100),
}
DEVICE_FIELDS = {
    "device_2": {
        **COMMON,
        "spo2": (98, 0.35, 92, 100),
        "perfusion_index": (2.3, 0.13, 0.2, 7),
        "temperature_c": (33, 0.16, 22, 39.5),
        "humidity_sweat": (51, 1.6, 20, 95),
        "muscle_spasm_jerk": (0.8, 0.31, 0, 40),
    },
    "device_1": {
        **{("hrv_ms" if key == "hrv_rmssd" else key): value for key, value in COMMON.items()},
        "breath_depth": (0.62, 0.065, 0, 1),
        "emg_tone": (22, 6, 0, 320),
        "accel_x": (0, 0.06, -4, 4),
        "accel_y": (0, 0.06, -4, 4),
        "accel_z": (1, 0.06, -4, 4),
        "gyro_x": (0, 0.9, -140, 140),
        "gyro_y": (0, 0.9, -140, 140),
        "gyro_z": (0, 0.9, -140, 140),
    },
}
SCENARIOS = (
    "quiet", "exercise", "stress", "socket_heat", "contact_artifact",
    "marked_pattern", "muted_pattern", "pattern_during_activity",
)
PATTERN_CASES = {"marked_pattern", "muted_pattern", "pattern_during_activity"}
OPTICAL = {"heart_rate", "hrv_ms", "hrv_rmssd", "respiration_rate", "spo2", "perfusion_index", "breath_depth"}
EPOCH = datetime(2030, 1, 1, tzinfo=timezone.utc)


def correlated_noise(rng, length, magnitude):
    noise = rng.normal(0, magnitude, length)
    for index in range(1, length):
        noise[index] += 0.48 * noise[index - 1]
    return noise


def simulate_session(device, rng, wearer, split, scenario):
    fields = DEVICE_FIELDS[device]
    challenge = split == "challenge"
    count = int(rng.integers(105, 145))
    on = int(rng.integers(47, count - 40))
    duration = int(rng.integers(24, 42))
    offset = np.arange(count) - on
    envelope = np.clip(offset / rng.uniform(4, 13), 0, 1)
    envelope *= np.clip((duration - offset) / rng.uniform(6, 14), 0, 1)
    if challenge:
        envelope *= (1 + 0.28 * np.sin(offset / 4))

    active = (offset >= 3) & (offset < duration - 3) if scenario in PATTERN_CASES else np.zeros(count, bool)
    pain_strength = rng.uniform(0.35, 1.65) if active.any() else 0.0
    if scenario == "muted_pattern":
        pain_strength *= rng.uniform(0.02, 0.40)
    pain_signal = envelope * pain_strength
    movement = envelope * rng.uniform(0.65, 1.55) if scenario in {"exercise", "pattern_during_activity"} else np.zeros(count)
    stress = envelope * rng.uniform(0.55, 1.5) if scenario == "stress" else np.zeros(count)
    heat = envelope * rng.uniform(0.75, 1.55) if scenario == "socket_heat" else np.zeros(count)
    if challenge:
        movement += envelope * rng.uniform(0, 0.65)
        stress += envelope * rng.uniform(0, 0.55)

    measurements = {}
    hrv = "hrv_rmssd" if device == "device_2" else "hrv_ms"
    response = {
        "heart_rate": 11 * pain_signal + 24 * movement + 15 * stress + 5 * heat,
        hrv: -8 * pain_signal - 18 * movement - 11 * stress,
        "respiration_rate": 2.4 * pain_signal + 5.1 * movement + 3.4 * stress,
        "posture_score": 9 * pain_signal + 22 * movement + 4 * stress,
        "spo2": -0.25 * pain_signal - 0.36 * movement,
        "perfusion_index": -0.43 * pain_signal + 0.24 * movement - 0.40 * stress,
        "temperature_c": 0.40 * pain_signal + 0.32 * movement + 1.4 * heat,
        "humidity_sweat": 5.4 * pain_signal + 12 * movement + 16 * heat,
        "muscle_spasm_jerk": 3.3 * pain_signal + 9 * movement + 0.25 * stress,
        "breath_depth": -0.12 * pain_signal + 0.13 * movement - 0.07 * stress,
        "emg_tone": 22 * pain_signal + 34 * movement + 10 * stress,
    }
    for axis in ("x", "y", "z"):
        response[f"accel_{axis}"] = rng.normal(0, 0.50, count) * movement
        response[f"gyro_{axis}"] = rng.normal(0, 14, count) * movement
    for key, (nominal, noise, low, high) in fields.items():
        magnitude = rng.uniform(0.65, 1.4)
        if challenge:
            magnitude *= rng.uniform(0.45, 1.65)
        baseline = nominal + rng.normal(0, 3.0 * noise)
        drift = np.linspace(0, rng.normal(0, noise * (2 if challenge else 0.8)), count)
        measurements[key] = np.clip(
            baseline + drift + response[key] * magnitude + correlated_noise(rng, count, noise * (1.4 if challenge else 1)),
            low, high,
        ).round(4)

    # Availability comes from independent dropout draws, movement and artifact cases.
    contact = rng.random(count) > (0.045 if device == "device_2" else 0.055)
    if scenario == "contact_artifact" or rng.random() < (0.40 if challenge else 0.22):
        beginning = on if scenario == "contact_artifact" else int(rng.integers(10, count - 10))
        contact[beginning:beginning + int(rng.integers(3, 11))] = False
    ticks = np.cumsum(rng.uniform(1.8, 2.2, count))
    if rng.random() < (0.37 if challenge else 0.16):
        ticks[int(rng.integers(12, count - 12)):] += rng.uniform(8, 25)
    haptic = np.zeros(count, bool)
    if device == "device_2" and rng.random() < 0.11:
        beginning = int(rng.integers(15, count - 10))
        haptic[beginning:beginning + int(rng.integers(3, 9))] = True

    absent_fields = set()
    if device == "device_1" and rng.random() < 0.46:
        # The Supabase mirror often lacks the richer Firebase fields.
        absent_fields = {key for key in fields if key.startswith(("accel_", "gyro_"))}
        absent_fields.add("breath_depth")
    rate_missing = 0.22 if challenge else 0.13
    mark = None
    if device == "device_2" and scenario in PATTERN_CASES and rng.random() < 0.62:
        mark = min(count - 1, on + int(rng.integers(5, duration)))
    elif device == "device_2" and rng.random() < 0.13:
        mark = int(rng.integers(15, count - 5))

    for index in range(count):
        values = {}
        for key in fields:
            missing = key in absent_fields or (key in OPTICAL and not contact[index])
            if key != "heart_rate":
                missing |= rng.random() < rate_missing
            values[key] = None if missing else float(measurements[key][index])
        yield {
            "simulated": True, "device": device, "sim_wearer": wearer, "split": split, "scenario": scenario,
            "ts": (EPOCH + timedelta(seconds=float(ticks[index]))).isoformat(),
            "finger_detected": bool(contact[index]), "haptic_active": bool(haptic[index]),
            "button_pressed": None if device == "device_1" else mark is not None and mark <= index < mark + 4,
            "synthetic_episode_active": int(active[index]),
            **values,
        }
