(() => {
  const monitor = document.querySelector('#monitor');
  const fields = [...monitor.querySelectorAll('[data-field]')];
  const status = document.querySelector('#statusText');
  const dot = document.querySelector('#statusDot');
  const updated = document.querySelector('#lastReceived');
  const research = SignalResearch.setup();
  const contract = document.querySelector('#readingContract');
  const charts = monitor.querySelector('[data-signal-grid]') ? TelemetryChart.setup(monitor) : null;
  const empty = document.querySelector('#monitorState');
  const emptyTitle = document.querySelector('#monitorStateTitle');
  const emptyMessage = document.querySelector('#monitorStateMessage');
  const hasLiveSource = monitor.dataset.liveSource === 'true';
  const sampleLimit = Number(monitor.dataset.sampleLimit);
  const liveUrl = new URL(monitor.dataset.liveUrl, window.location.origin);
  let lastId;
  let busy = false;
  let expiryTimer;
  let holdTimer;
  const HOLD_MS = 8000;
  const holdable = new Set(['heart_rate', 'spo2', 'hrv_rmssd', 'hrv_sdnn',
    'respiration_rate', 'perfusion_index', 'temperature_c', 'humidity_sweat',
    'muscle_spasm_jerk', 'posture_score']);

  function setStatus(label, mode) {
    if (status.textContent !== label) status.textContent = label;
    dot.className = 'status-dot ' + mode;
  }

  function paint(reading, held = new Set()) {
    fields.forEach(element => {
      const value = reading?.[element.dataset.field];
      const unit = element.dataset.unit;
      element.toggleAttribute('data-last-valid', held.has(element.dataset.field));
      if (held.has(element.dataset.field)) element.title = 'Last valid reading';
      else element.removeAttribute('title');
      if (typeof value === 'boolean') {
        element.textContent = element.dataset.field === 'button_pressed'
          ? (value ? 'Pressed' : 'Released')
          : (value ? 'Detected' : 'Absent');
      } else if (Number.isFinite(value) && unit) {
        element.textContent = TelemetryChart.format(value) + (unit === '%' ? '%' : ' ' + unit);
      } else {
        element.textContent = typeof value === 'string' ? value :
          element.dataset.field === 'posture_status' && value == null ? '' : TelemetryChart.format(value);
      }
    });
    updated.textContent = reading?.ts ? PhantomTime.formatISTDateTime(reading.ts, { withSeconds: true }) : '—';
  }

  function paintLive(reading, samples, latestAgeMs, receivedAt) {
    window.clearTimeout(holdTimer);
    const display = { ...reading };
    const held = new Set();
    const latestStamp = Date.parse(reading.ts);
    const latestAge = latestAgeMs + performance.now() - receivedAt;
    let nextExpiry = Infinity;
    for (const key of holdable) {
      if (Number.isFinite(reading[key])) continue;
      for (let index = samples.length - 1; index >= 0; index--) {
        const sample = samples[index];
        const age = latestAge + latestStamp - Date.parse(sample.ts);
        if (!Number.isFinite(age) || age >= HOLD_MS) break;
        if (age < 0 || !Number.isFinite(sample[key])) continue;
        display[key] = sample[key];
        held.add(key);
        nextExpiry = Math.min(nextExpiry, HOLD_MS - age);
        break;
      }
    }
    paint(display, held);
    const opticalNotice = reading.finger_detected === false
      ? 'No usable optical signal in the latest packet.'
      : reading.finger_detected === true && !Number.isFinite(reading.hrv_rmssd)
        ? 'HRV is waiting for usable beat intervals.' : '';
    contract.textContent = [opticalNotice, held.size ? 'Last valid values stay visible briefly.' : '']
      .filter(Boolean).join(' ');
    if (Number.isFinite(nextExpiry)) {
      holdTimer = window.setTimeout(() => paintLive(reading, samples, latestAgeMs, receivedAt),
                                   Math.ceil(nextExpiry));
    }
  }

  const offlineMessage = 'No recent readings from your wearable. Recorded readings are available in Signal History.';

  function showUnavailable(label, message) {
    window.clearTimeout(expiryTimer);
    window.clearTimeout(holdTimer);
    setStatus(label, 'stale');
    if (emptyTitle.textContent !== label) emptyTitle.textContent = label;
    if (emptyMessage.textContent !== message) emptyMessage.textContent = message;
    if (lastId !== undefined) {
      paint(null);
      charts?.update([], 'No live readings');
      research.update([], null);
    }
    contract.textContent = '';
    empty.hidden = false;
    lastId = undefined;
  }

  async function fetchLive(limit) {
    const startedAt = performance.now();
    liveUrl.searchParams.set('limit', limit);
    const response = await fetch(liveUrl, { cache: 'no-store' });
    if (response.status === 401) {
      showUnavailable('Sign-in required', 'Sign in again to see live readings.');
      window.location.assign('/login?next=/dashboard');
      return null;
    }
    if (!response.ok) throw new Error('Live telemetry unavailable');
    const data = await response.json();
    return { data, deadline: startedAt + data.fresh_for_ms };
  }

  async function refresh() {
    if (busy || document.hidden || !navigator.onLine) return;
    busy = true;
    try {
      let result = await fetchLive(1);
      if (!result) return;
      if (result.data.status === 'ok' && result.data.reading.id !== lastId) {
        result = await fetchLive(sampleLimit);
        if (!result) return;
      }
      const { data, deadline } = result;
      if (data.status === 'no_data') {
        showUnavailable(data.device_id ? 'Awaiting readings' : 'No device selected',
          data.device_id ? 'No readings have arrived from this wearable.' : 'Select a wearable in Settings.');
        return;
      }
      if (data.status === 'no_live_source') {
        showUnavailable('No live device', 'This patient’s recordings are available in Signal History.');
        return;
      }
      if (data.status === 'offline' || !navigator.onLine || deadline <= performance.now()) {
        showUnavailable('Device offline', offlineMessage);
        return;
      }
      if (data.status !== 'ok' || !data.fresh || !Number.isFinite(deadline)) {
        throw new Error('Live telemetry unavailable');
      }

      empty.hidden = true;
      setStatus('Live', 'active');
      if (data.reading.id !== lastId) {
        paintLive(data.reading, data.samples, (data.age_seconds ?? 0) * 1000, performance.now());
        charts?.update(data.samples);
        research.update(data.samples, data.signal_assessment);
        lastId = data.reading.id;
      }
      window.clearTimeout(expiryTimer);
      expiryTimer = window.setTimeout(() => showUnavailable('Device offline', offlineMessage),
                                      Math.max(0, deadline - performance.now()));
    } catch {
      showUnavailable('Connection unavailable', 'Live readings are unavailable. Reconnecting…');
    } finally {
      busy = false;
    }
  }

  paint(null);
  charts?.update([], 'No live readings');
  if (!hasLiveSource) return;

  refresh();
  document.addEventListener('visibilitychange', refresh);
  window.addEventListener('offline', () => showUnavailable('Connection unavailable', 'Reconnect to see live readings.'));
  window.addEventListener('online', refresh);
  window.setInterval(refresh, Number(monitor.dataset.pollSeconds) * 1000);
})();
