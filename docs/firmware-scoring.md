# Neurosync AI firmware scoring

The supplied `CODE.ino` implements a weighted heuristic in `evaluatePainModel()`. Its 0–100 output is a device index. The displayed 0–10 device VAS is the same number rescaled. Neither measurement establishes a probability of pain or a patient's self-rated VAS.

Each valid input contributes a clamped value from 0 to 1, except for the two-part motion contribution. An absent or invalid reading contributes zero in the firmware. Temperature and humidity also require a valid DHT reading.

| Signal | Weight | Firmware contribution before weighting |
| --- | ---: | --- |
| Heart rate | 18% | Clamp `(bpm − 78) / 32` to 0–1 |
| HRV RMSSD | 15% | Clamp `(28 − RMSSD ms) / 20` to 0–1 |
| Perfusion index | 15% | Clamp `(1.10 − PI %) / 0.70` to 0–1 |
| Respiration rate | 12% | Clamp `(breaths/min − 18) / 10` to 0–1 |
| Humidity | 13% | Clamp `(humidity % − 55) / 25` to 0–1 |
| Temperature | 12% | Clamp `(temperature °C − 35.5) / 2.5` to 0–1 |
| Motion | 10% | Clamp `(posture score − 20) / 45` to 0–0.6, then add 0.4 if the jerk detector fires |
| Oxygen saturation | 5% | Clamp `(96 − SpO₂ %) / 6` to 0–1 |

With finger contact, the firmware sums the weighted contributions. It adds 0.15 if the heart-rate, temperature, and humidity contributions each exceed 0.50. This corresponds to readings above 94 bpm, 36.75 °C, and 67.5% humidity. The final score is clamped to 0–1, multiplied by 100 for the index and by 10 for the device VAS.

Without finger contact, the firmware instead uses `0.35 × motion + 0.30 × temperature + 0.35 × humidity` and uploads the classification `STANDBY`. With contact, the labels are `NORMAL` below 25, `MILD` from 25 to below 45, `MODERATE` from 45 to below 70, and `SEVERE` from 70. The default device alert uses a strict comparison against 45. The motor can also activate from other firmware triggers, including the physical BOOT override. The firmware uploads its state and classifications to Supabase. The supplied code does not dispatch a separate clinician notification at 70.

The physical BOOT button toggles a latched override. Turning it on saves current nonzero readings to the firmware's configured limits and activates vibration. Supabase receives the override flag in `battery_voltage`. The web app counts one pain stamp when it observes the transition to 1 and waits for 0 before counting another.

## Synthetic dataset and training

The demo files supply one heart rate and one interbeat interval per recorded minute, socket temperature and humidity, motion summaries, steps, SOS flags, and scenario labels. The separate 50 Hz IMU windows describe motion activities. There is no patient-rated pain score or matched beat-to-beat RMSSD, perfusion, SpO₂, or respiration data. A synthetic SOS press may represent an accidental press, dizziness, or a fall.

The demo dashboards use the live sensor fields and the same rule-based score. The importer generates reproducible quiet and elevated segments for each patient, preserving the original CSV columns separately from the generated telemetry.

From the webapp directory, train two Random Forest models using the same telemetry transformations as the Supabase archive importer.

```sh
python -m ml.train_patient_forest "/path/to/patient files"
```

The classifier predicts `pain_status` across the four device bands. The evaluation also reports F1 for detecting any band above `NORMAL`. The regressor predicts `pain_index` on its 0–100 scale. Both models take nine sensor readings as inputs. Patient IDs are used for grouping, and score-derived fields such as `vas_score` stay out of the inputs.

Each evaluation fold holds out one entire patient. The trainer then fits the saved models on all three patients and writes them with the feature names and fold metrics to `ml/models/patient_pain_forest.joblib`. The metrics measure agreement with the firmware scoring rule on generated recordings. Evaluating prediction of actual pain requires independent patient-reported labels.

Signal History and legacy clinician views retain the older experimental Random Forest estimate. The Live Monitor uses the research model below. Patient-entered diary ratings use their own 0–10 scale.

## Live Monitor research models

The Live Monitor compares 25 recent heart-rate packets against the most recent usable, non-overlapping 25-packet reference window from the same continuous session. The reference can be up to three minutes old. A valid window needs usable contact and heart rate in at least 20 packets, including the newest packet. Scoring stops through consecutive invalid readings, gaps, and known periods of haptic activity. Signal History and diary records do not supply model inputs. The Device 2 button transition appears as an independent mark on the chart.

The rankers learn from within-person comparisons of higher and lower reported pain windows. Device 2 uses the clinical study's finger PPG. Device 1 uses ECG from the experimental study. Training derives heart-rate packets from recorded waveforms using only data available at each packet time. It holds out entire participants and calibrates the research cutoff on development participants. The score and cutoff are research outputs for relative pulse patterns. Study results do not establish a phantom limb pain threshold or validate transfer to either wearable.

| Device | Held-out participants | Within-person pairs | Ranking accuracy | Median heart rate baseline |
| --- | ---: | ---: | ---: | ---: |
| Device 2 · clinical finger PPG | 34 | 460 | 38.6% | 45.8% |
| Device 1 · experimental ECG | 49 | 2,952 | 47.1% | 50.3% |

Accuracy is averaged across participants. The rankers underperformed the single-feature baselines, and the held-out cutoffs crossed less often for higher-rated windows than for lower-rated windows. The app presents comparisons and a research cutoff without issuing a pain alert or using the score to control the wearable.

For reproducibility, use the original PainMonit v3 archives subject to their data-use agreement. Keep study recordings outside the repository. The generated JSON includes weights, the cutoff, coverage counts, and held-out metrics. [Study and methods](https://doi.org/10.1038/s41597-024-03878-w) · [Dataset and terms](https://doi.org/10.6084/m9.figshare.26965159.v3)

```sh
python -m ml.train_signal_ranker /path/to/PMCD.zip
python -m ml.train_signal_ranker /path/to/PMED.zip --channel Ecg
```


[Grouped cross-validation guidance from scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

### Follow-up training with shorter summaries

The follow-up analysis compares short pulse summaries from the final five and ten packets inside the same 25-packet window with the full-window summaries. It also tests 16-interval RMSSD and pulse-derived breathing on complete-quality subsets. It fits the heart-rate-only comparison on the same people and pairs in each experiment.

Each outer fold holds out entire participants. The inner folds select the feature set, regularization, and whether to use clipped feature responses. The follow-up uses pairs whose label times are at least 20 seconds apart so their final five packets and the underlying pulse extraction intervals do not overlap. Earlier context can overlap within a participant. Its sample eligibility differs from the original rankers. Treat the follow-up as exploratory because it uses the same published cohorts.

| Input and eligible subset | Participants | Pairs | Ranking accuracy, 95% participant interval | Fitted heart-rate baseline |
| --- | ---: | ---: | ---: | ---: |
| Device 2 clinical finger PPG | 46 | 1,488 | 54.4%, 46.4–62.3% | 49.0% |
| Device 2 clinical finger PPG, usable RMSSD subset | 45 | 1,214 | 62.3%, 54.1–70.3% | 60.7% |
| Device 2 clinical finger PPG, usable optical respiration subset | 36 | 625 | 53.3%, 42.2–64.5% | 57.7% |
| Device 1 experimental ECG | 49 | 3,958 | 52.3%, 49.5–55.1% | 50.6% |

None of the winning models in the Device 2 RMSSD subset selected RMSSD. The stronger performance on that subset cannot be attributed to RMSSD as an input. At the exploratory Device 2 pulse cutoff, 11.6% of higher-rated comparisons and 8.0% of lower-rated comparisons crossed. Replacing the live model required a 95% participant interval above chance, a paired improvement interval above the fitted pulse baseline, and preferential crossings for higher-rated comparisons. Neither source met all three criteria.

```sh
python -m ml.compare_signal_rankers /path/to/PMCD.zip
python -m ml.compare_signal_rankers /path/to/PMED.zip --channel Ecg
```

## Device-specific synthetic benchmarks

```sh
python -m ml.train_synthetic_wearables
```

This command generates 140,000 timestamped synthetic packets and fits two separate offline gradient-boosted classifiers, starting with Device 2. Each device has 560 simulated wearers assigned to non-overlapping training, calibration, test, and challenge splits. The input is a 25-packet window relative to the prior 25 packets. Device 2 uses its optical, respiration, motion, and environmental fields. Device 1 uses its cardiac, breathing, EMG, posture, and inertial fields and includes sessions where the Supabase mirror omits some fields.

The target is an explicitly synthetic episode label. The training features exclude the scenario, simulated wearer ID, SOS button, and label. The challenge split increases signal overlap, dropout, measurement noise, and mixed activity. The cutoff is fitted on calibration only. Balanced accuracy applies to windows the quality checks accepted. Detection including abstentions counts rejected active windows as misses.

| Model | Held-out balanced accuracy | Challenge balanced accuracy | Challenge detection including abstentions |
| --- | ---: | ---: | ---: |
| Device 2 | 84.8% | 83.5% | 48.5% |
| Device 1 | 79.9% | 75.6% | 37.7% |

The two compressed datasets and `results.json` are in `ml/data/synthetic_benchmark/`. The fitted model files are `ml/models/device_2_benchmark.joblib` and `ml/models/device_1_benchmark.joblib`. The result demonstrates agreement with the simulation assumptions. The live monitor still uses the study-trained research rankers.

### Learned heart-rate threshold

An administrator can assign a dedicated Device 2 wearable in trusted Supabase Auth app metadata. The value is `neurosync_dedicated_wearable` with `device_id` and an ISO-8601 `since` timestamp marking the start of exclusive use. Only update that assignment when the device is confirmed to be dedicated to that wearer. Reset the assignment start when reassigning a wearable. The threshold uses the median heart rate of a full usable window and reports an experimental crossing separately from the model flags.
