const SignalResearch = (() => {
  const states = {
    waiting: ['Waiting for readings', 'The check starts when your wearable sends enough steady readings.'],
    collecting: ['Collecting readings', 'Keep wearing the device while it gathers enough readings to compare.'],
    insufficient_signal: ['Couldn’t check the readings', 'The wearable signal was interrupted or unclear. Check the sensor contact.'],
    model_unavailable: ['Signal check unavailable', 'You can still see your wearable readings below.'],
    above: ['Pattern flagged', 'The recent readings matched a pattern the model learned.'],
    below: ['No pattern flagged', 'The latest readings stayed below the level that triggers a flag.'],
  };
  const timelineLabels = {0: 'No model flag', 1: 'Model flagged', 2: 'SOS pressed', 3: 'BPM threshold reached'};
  const number = value => Number.isFinite(value) ? value.toFixed(4).replace(/0+$/, '').replace(/\.$/, '') : '—';

  const readingFields = [
    ['heart_rate', 'Heart rate', 'bpm'],
    ['respiration_rate', 'Breathing rate', 'breaths/min'],
    ['spo2', 'Oxygen saturation', '%'],
    ['hrv_rmssd', 'HRV · RMSSD', 'ms'],
    ['hrv_ms', 'HRV', 'ms'],
    ['perfusion_index', 'Perfusion index', '%'],
    ['temperature_c', 'Temperature', '°C'],
    ['humidity_sweat', 'Humidity', '%'],
    ['muscle_spasm_jerk', 'Muscle motion', 'm/s²'],
    ['emg_tone', 'EMG RMS', 'device units'],
    ['posture_score', 'Posture score', ''],
  ];

  function setup() {
    const value = document.querySelector('#signalResearchValue');
    const cutoff = document.querySelector('#signalResearchCutoff');
    const results = document.querySelector('#deviceTwoResults');
    const source = document.querySelector('#signalModelSource');
    const status = document.querySelector('#signalResearchStatus');
    const headline = document.querySelector('#signalResearchHeadline');
    const message = document.querySelector('#signalResearchMessage');
    const flagValues = document.querySelector('#signalFlagValues');
    const caption = document.querySelector('#signalResearchCaption');
    const plot = document.querySelector('#signalResearchPlot');
    const canvas = document.querySelector('#signalResearchChart');
    const readiness = document.querySelector('#learningReadiness');
    const learnedValue = document.querySelector('#learnedPulseThreshold');
    const learnedReached = document.querySelector('#learnedPulseReached');
    const learnedCard = document.querySelector('#learnedPulseCard');
    const pulseSource = document.querySelector('#pulseThresholdSource');
    let pulseThreshold;
    let recentPulse;
    let sensorThresholds = {};
    let sensorWindows = {};
    const sensorCards = document.querySelectorAll('[data-sensor-threshold]');
    function crossed(threshold, value) {
      return Boolean(threshold && Number.isFinite(value) &&
        (threshold.direction === 'above' ? value >= threshold.bpm : value <= threshold.bpm));
    }
    function applyThreshold(card, valueNode, sourceNode, statusNode, learned, pulse, starting, units) {
      const shown = learned || {bpm: Number(starting), direction: 'above'};
      const reached = crossed(shown, pulse);
      valueNode.textContent = `${shown.bpm} ${units} or ${shown.direction}`;
      sourceNode.textContent = learned ? 'Learned from your SOS marks' : 'Simulation-based reference';
      card.dataset.state = reached ? 'above' : 'waiting';
      statusNode.textContent = !Number.isFinite(pulse) ? 'Waiting for clean readings.'
        : learned ? (reached ? 'Threshold reached' : 'Threshold not reached')
          : (reached ? 'Reference reached' : 'Reference not reached');
    }
    function showSensorThresholds() {
      for (const card of sensorCards) {
        const field = card.dataset.sensorThreshold;
        applyThreshold(card, card.querySelector('strong'), card.querySelector('[data-threshold-source]'),
          card.querySelector('[data-threshold-status]'), sensorThresholds[field], sensorWindows[field],
          card.dataset.startingValue, card.dataset.unit);
      }
    }
    function thresholdReached(pulse) {
      return crossed(pulseThreshold, pulse);
    }
    function showThreshold() {
      if (!learnedValue) return;
      applyThreshold(learnedCard, learnedValue, pulseSource, learnedReached, pulseThreshold, recentPulse,
        learnedValue.dataset.startingValue, 'bpm');
    }
    let checking = false;
    let refreshPending = false;
    let lastMark;
    async function refreshReadiness() {
      if (!readiness || document.hidden) return;
      if (checking) {
        refreshPending = true;
        return;
      }
      checking = true;
        try {
          const response = await fetch(readiness.dataset.url, {cache: 'no-store'});
          if (!response.ok) throw new Error('Readiness unavailable');
          const data = await response.json();
          pulseThreshold = data.pulse_threshold;
          sensorThresholds = data.sensor_thresholds || {};
          showSensorThresholds();
          showThreshold();
          const text = `${data.marks} SOS marks in the last 90 days. ${data.usable} of ${data.checked} checked had enough clean readings, across ${data.usable_days} recording days.`;
          const adaptive = data.adaptive;
          const update = adaptive
            ? (adaptive.enabled ? ' The adaptive check passed and can add live flags.' :
              ' The adaptive check is still being tested. The standard checks remain active.') +
              ` Validation checked ${adaptive.held_out_marks} SOS marks and ${adaptive.comparison_windows} unmarked windows.`
            : ' The adaptive check is waiting for usable marks on at least four recording days.';
          if (readiness.textContent.trim() !== text + update) readiness.textContent = text + update;
        } catch {
          readiness.textContent = 'Couldn’t check saved SOS marks.';
        } finally {
          checking = false;
          if (refreshPending) {
            refreshPending = false;
            refreshReadiness();
          }
        }
    }
    if (readiness) {
      refreshReadiness();
      window.setInterval(refreshReadiness, 60000);
      document.addEventListener('visibilitychange', refreshReadiness);
    }
    let chart;

    function update(samples, assessment) {
      recentPulse = assessment?.pulse_comparison?.recent;
      sensorWindows = assessment?.sensor_windows || {};
      showSensorThresholds();
      showThreshold();
      if (results) {
        results.hidden = !Number.isFinite(assessment?.score);
        source.textContent = assessment?.flag_source === 'multisensor' ? 'Multi-sensor model'
          : assessment?.flag_source === 'adaptive' ? 'Personal SOS match' : 'Pulse model';
      }
      value.textContent = number(assessment?.score);
      cutoff.textContent = number(assessment?.threshold);
      const state = Object.hasOwn(states, assessment?.status) ? assessment.status : 'waiting';
      if (status.dataset.state !== state) {
        status.dataset.state = state;
        [headline.textContent, message.textContent] = states[state];
      }

      if (assessment?.flag_source === 'multisensor') {
        message.textContent = state === 'above'
          ? 'Multiple signals matched a pattern learned from simulated SOS events. Research only.'
          : 'No match to the simulated SOS patterns in these readings. Research only.';
      } else if (state !== 'above') {
        message.textContent = states[state][1];
      } else {
        message.textContent = assessment?.flag_source === 'adaptive'
          ? 'The readings matched a pattern learned from earlier SOS marks on this device.'
          : states.above[1];
      }
      const comparison = state === 'above' ? assessment.pulse_comparison : null;
      flagValues.hidden = !comparison;
      flagValues.textContent = comparison
        ? `Typical heart rate at this flag: ${TelemetryChart.format(comparison.recent)} bpm. Earlier comparison: ${TelemetryChart.format(comparison.earlier)} bpm.`
        : '';
      const points = samples.map(sample => ({
        x: Date.parse(sample.ts), sample,
        y: sample.research_signal_status === 'above' ? 1 :
          sample.research_signal_status === 'below' ? 0 : null,
      }));
      const marks = samples.filter(sample => sample.pain_mark);
      const newestMark = marks.at(-1);
      if (newestMark && newestMark.id !== lastMark) {
        lastMark = newestMark.id;
        refreshReadiness();
      }
      plot.hidden = typeof Chart === 'undefined' || (!points.some(point => point.y !== null) && !marks.length);
      caption.hidden = plot.hidden;
      if (plot.hidden) {
        chart?.destroy();
        chart = undefined;
        return;
      }

      const datasets = [{
        label: 'Signal check', data: points, borderColor: '#0f827c', backgroundColor: '#0f827c',
        borderWidth: 2.5, stepped: 'after', pointRadius: 2, pointHitRadius: 6, spanGaps: false,
      }];
      if (marks.length) {
        datasets.push({
          label: 'SOS pressed', data: marks.map(sample => ({x: Date.parse(sample.ts), y: 2, sample})),
          showLine: false, pointStyle: 'rectRot', pointRadius: 6, backgroundColor: '#a76a24',
        });
      }
      const thresholdPoints = samples.filter(sample => thresholdReached(sample.window_pulse));
      if (pulseThreshold) {
        datasets.push({
          label: 'BPM threshold reached',
          data: thresholdPoints.map(sample => ({x: Date.parse(sample.ts), y: 3, sample})),
          showLine: false, pointStyle: 'triangle', pointRadius: 4, backgroundColor: '#7453a8',
        });
      }
      const yScale = {
        min: -0.25, max: pulseThreshold ? 3.25 : 2.25,
        afterBuildTicks: axis => { axis.ticks = (pulseThreshold ? [0, 1, 2, 3] : [0, 1, 2]).map(value => ({value})); },
        ticks: {callback: tick => timelineLabels[tick]},
      };
      if (chart) {
        chart.data.datasets = datasets;
        chart.options.scales.y = yScale;
        chart.update('none');
        return;
      }
      const options = chartDefaults();
      options.parsing = false;
      options.animation = false;
      options.maintainAspectRatio = false;
      options.interaction = {mode: 'nearest', intersect: false};
      options.plugins.tooltip.callbacks = {
        title: ([point]) => PhantomTime.formatISTDateTime(point.parsed.x, { withSeconds: true }) + ' IST',
        label: point => timelineLabels[point.parsed.y],
        afterLabel: ({raw: {sample}}) => {
          const available = readingFields.filter(([key]) => Number.isFinite(sample?.[key]));
          const values = available.map(([key, label, unit]) =>
            `${label} · ${TelemetryChart.format(sample[key])}${unit ? ' ' + unit : ''}`);
          const comparison = sample?.flag_pulse_comparison;
          if (comparison) values.unshift(
            `Typical pulse in flagged window · ${TelemetryChart.format(comparison.recent)} bpm`,
            `Typical pulse in earlier window · ${TelemetryChart.format(comparison.earlier)} bpm`,
          );
          return values.length ? values : ['No readings available'];
        },
      };
      options.scales.x = {type: 'linear', ticks: {
        maxTicksLimit: 5, callback: time => PhantomTime.formatISTTime(time, { withSeconds: true }),
      }};
      options.scales.y = yScale;
      chart = new Chart(canvas, {type: 'line', data: {datasets}, options});
    }

    return {update};
  }

  return {setup};
})();
