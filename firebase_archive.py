"""Mirror Firebase wearable records into Supabase Postgres."""

import hashlib
import json
import threading
from contextlib import closing
from urllib.parse import urlsplit

import requests

import config
import database as db


def _root_url():
    parsed = urlsplit(config.FIREBASE_LIVE_URL)
    root = parsed.path.strip('/').split('/')[0]
    return f'{parsed.scheme}://{parsed.netloc}/{root}.json'


def _root_path():
    return urlsplit(config.FIREBASE_LIVE_URL).path.strip('/').split('/')[0]


def live_path():
    return urlsplit(config.FIREBASE_LIVE_URL).path.removesuffix('.json').strip('/')


def _records(value, path):
    if not isinstance(value, dict):
        if value is not None:
            yield path, value
    elif any(not isinstance(item, dict) for item in value.values()):
        yield path, value
    else:
        for key, item in value.items():
            yield from _records(item, f'{path}/{key}')


def sync():
    response = requests.get(_root_url(), timeout=(3, 8), allow_redirects=False)
    response.raise_for_status()
    root = response.json()
    if not isinstance(root, dict):
        return 0
    count = 0
    with closing(db.get_db()) as conn, conn:
        for path, packet in _records(root, _root_path()):
            encoded = json.dumps(packet, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
            fingerprint = hashlib.sha256(encoded.encode()).hexdigest()
            result = conn.execute(
                """INSERT INTO firebase_records (firebase_path, fingerprint, packet)
                   VALUES (%s, %s, %s::jsonb) ON CONFLICT DO NOTHING""",
                (path, fingerprint, encoded),
            )
            count += result.rowcount
    return count


def readings(limit=1, since=None):
    with closing(db.get_db()) as conn:
        rows = conn.execute(
            """SELECT id, packet, observed_at FROM firebase_records
               WHERE firebase_path=%s AND (%s::timestamptz IS NULL OR observed_at >= %s::timestamptz)
               ORDER BY observed_at DESC, id DESC LIMIT %s""",
            (live_path(), since, since, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def start_worker(app):
    def poll():
        import time
        lock_conn = None
        try:
            with app.app_context():
                lock_conn = db.get_db()
                acquired = lock_conn.execute(
                    "SELECT pg_try_advisory_lock(%s) AS acquired", (4900490049,)
                ).fetchone()["acquired"]
                lock_conn.commit()
                if not acquired:
                    lock_conn.close()
                    return
            while True:
                with app.app_context():
                    try:
                        sync()
                    except Exception:
                        app.logger.exception('Firebase archive sync failed')
                time.sleep(config.TELEMETRY_POLL_SECONDS)
        finally:
            if lock_conn is not None and not lock_conn.closed:
                try:
                    lock_conn.execute("SELECT pg_advisory_unlock(%s)", (4900490049,))
                    lock_conn.commit()
                finally:
                    lock_conn.close()

    threading.Thread(target=poll, name='firebase-archive', daemon=True).start()
