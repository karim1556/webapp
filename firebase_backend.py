"""Read the single legacy wearable's latest Firebase packet."""

from math import isfinite
from firebase_archive import readings

DEVICE_1 = "Device 1"
DIRECT_FIELDS = ("breath_depth", "posture_score", "accel_x", "accel_y", "accel_z",
                 "gyro_x", "gyro_y", "gyro_z")


class FirebaseError(Exception):
    pass


def normalize_record(row):
    packet = row["packet"]
    if not isinstance(packet, dict):
        return None
    reading = {name: packet.get(name) for name in DIRECT_FIELDS}
    reading.update(
        heart_rate=packet.get("heart_rate_bpm"),
        hrv_ms=packet.get("hrv_ms", packet.get("hrv")),
        respiration_rate=packet.get("breath_rate"),
        emg_tone=packet.get("emg_rms"),
        pain_probability=packet.get("pain_probability"),
    )
    for name, value in reading.items():
        if type(value) not in (int, float) or abs(value) > 1e308 or not isfinite(value):
            reading[name] = None
    if all(value is None for value in reading.values()):
        return None

    reading["ts"] = row["observed_at"].isoformat()
    reading["id"] = row["id"]
    leads = packet.get("leads_on")
    reading["leads_on"] = bool(leads) if leads in (0, 1, True, False) else None
    return reading


def latest_snapshot():
    rows = readings(limit=1)
    return normalize_record(rows[0]) if rows else None
