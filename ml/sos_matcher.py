"""Optional Device 2 research matcher. Only sensor data enters the classifier."""
from datetime import datetime
from functools import lru_cache
from math import isfinite
from pathlib import Path
import logging

from ml.signal_threshold import usable_mark_window, REFERENCE_SAMPLES

ARTIFACT = Path(__file__).with_name('models') / 'sos_matcher.joblib'
FIELDS = ('heart_rate', 'respiration_rate', 'muscle_spasm_jerk', 'posture_score',
          'hrv_rmssd', 'perfusion_index', 'spo2', 'temperature_c', 'humidity_sweat')
VERSION = 1


def features(rows):
    """Measure sustained and short changes relative to the first 15 packets."""
    if len(rows) != REFERENCE_SAMPLES or not usable_mark_window(
            rows, datetime.fromisoformat(rows[-1]['ts'].replace('Z', '+00:00'))):
        return None
    vector = []
    for key in FIELDS:
        values = []
        for row in rows:
            v = row.get(key)
            valid = (row.get('finger_detected') is True and type(v) in (float, int)
                     and isfinite(v) and v >= 0)
            if key == 'respiration_rate' and v in (0, 16):
                valid = False
            if key == 'heart_rate' and valid and not 35 <= v <= 200:
                valid = False
            values.append(v if valid else None)
        def average(group):
            clean = [v for v in group if v is not None]
            return sum(clean)/len(clean) if len(clean)*2 >= len(group) else float('nan')
        start = average(values[:15])
        last = average(values[-6:])
        if key in FIELDS[:3] and not (isfinite(start) and isfinite(last)):
            return None
        vector.extend([average(values[-25:])-start, average(values[-12:])-start,
                       last-start, last-average(values[-18:-6])])
    return vector


@lru_cache(maxsize=1)
def load_matcher():
    import joblib
    import sklearn
    try:
        bundle = joblib.load(ARTIFACT)
        if (bundle['version'] == VERSION and bundle['fields'] == FIELDS
                and bundle['sklearn'] == sklearn.__version__
                and 0 < bundle['cutoff'] < 1 and bundle['model'].n_features_in_ == 4*len(FIELDS)):
            return bundle
    except (OSError, ValueError, ImportError, KeyError, AttributeError, EOFError):
        logging.getLogger(__name__).exception('SOS research model unavailable')
    return None


def apply_matcher(rows, assessments, bundle):
    """Score each causal window in one batch. Retain existing personal flags."""
    if bundle is None:
        return
    batch = []
    for end in range(REFERENCE_SAMPLES, len(rows)+1):
        item = assessments[end-1]
        if item['status'] not in ('above','below') or item.get('flag_source') == 'adaptive':
            continue
        vector = features(rows[end-REFERENCE_SAMPLES:end])
        if vector is not None:
            batch.append((item,vector))
    if not batch:
        return
    probabilities = bundle['model'].predict_proba([x for _,x in batch])[:,1]
    for (item,_),score in zip(batch, probabilities):
        passed = score >= bundle['cutoff']
        item.update(status='above' if passed else 'below',
                    score=round(float(score), 4), threshold=bundle['cutoff'],
                    flag_source='multisensor')


@lru_cache(maxsize=1)
def deployment_check():
    """Run once per worker using fixed synthetic packets, without reading any accounts."""
    from datetime import timedelta, timezone
    from ml.signal_threshold import load_model, score_windows

    bundle = load_matcher()
    if bundle is None:
        return {'synthetic_check': 'failed'}
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    initial = (72, 15, 1, 10, 45, 2, 98, 33, 50)
    for latest, expected in [
        ((84, 15, 1, 10, 45, 2, 98, 33, 50), 'below'),
        ((84, 19, 4, 20, 36, 1.5, 97, 33.5, 55), 'above'),
    ]:
        rows = [
            dict(zip(FIELDS, initial if i < 25 else latest),
                 ts=(start + timedelta(seconds=i * 2)).isoformat(), finger_detected=True)
            for i in range(REFERENCE_SAMPLES)
        ]
        results = score_windows(rows, load_model('device_2'))
        apply_matcher(rows, results, bundle)
        if results[-1].get('flag_source') != 'multisensor' or results[-1]['status'] != expected:
            return {'synthetic_check': 'failed'}
    return {'synthetic_check': 'passed', 'cutoff': bundle['cutoff']}
