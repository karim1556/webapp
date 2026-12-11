# Device 2 SOS research results

This experiment uses simulated button presses. It does not establish pain detection, clinical accuracy or real-world safety. No patient records were used. The research switch defaults to off.

| Evaluation | Scored cases | Accuracy | SOS caught among scored presses | False alarms among scored unmarked cases | SOS caught including skipped presses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original replay, old app | 772 | 70.08% | 7/237 | 1/535 | 7/398 |
| Original replay, updated | 772 | 81.22% | 132/237 | 40/535 | 132/398 |
| Fresh sessions, midpoint | 1,028 | 83.37% | 197/323 | 45/705 | 197/540 |
| Fresh sessions, time-matched | 898 | 78.73% | 197/323 | 65/575 | 197/540 |
| Continuous scan | 735 | 55.78% | 139/200 | 264/535 | 139/265 |

**The main limitation is false alarms during continuous use.** A session has many chances to trigger a false flag. In marked sessions, only flags in the 30 seconds before the first press count as hits. In unmarked sessions, any flag counts as a false alarm. These are session-level results. A flag by itself cannot confirm pain or issue an emergency notification.

## What changed

A gradient-boosted classifier compares short and sustained changes in nine sensor channels. The model uses the last 50 packets and excludes the button, battery field, simulated episode labels, time since session start and future packets. It keeps validated personal SOS flags and uses the previous pulse assessment if required channels are missing. The dashboard labels simulated matches. It is separate from the personal learning step.

The training run used 3,364 usable examples from 6,000 sessions and 907 usable calibration examples from 1,600 different sessions. The calibration rule maximises sensitivity minus false-positive rate subject to a 15% limit on unmarked calibration windows. The resulting cutoff was 0.49. All final evaluations used the same saved classifier. A three-consecutive-match variant reduced sensitivity on development data and was dropped before the fresh evaluation.

## How to read the comparisons

- The replay recreates the earlier 50 simulated wearer groups and day-five comparison using seed 490. The first three days supply personal examples, day four checks them and day five is scored. As in the original script, days and independent sessions are grouped artificially. The simulator does not enforce a consistent physiology per person.
- Seed 4203 generates 1,600 independent sessions without personal history. Both snapshot methods use the same pre-press packets. The earlier method samples unmarked sessions halfway through. The fairer time-matched method draws unmarked endpoints from the distribution of press positions, without giving the model those positions. Different endpoints change which windows pass quality checks. These two rows share data.
- Seed 4204 generates 800 additional sessions for continuous scanning. Fresh comparisons use the original pulse model as baseline because no personal history is available. Sessions with no valid comparison are skipped in accuracy and counted as misses in the last column.
- The simulated button is partly random. A press can happen without a sensor change, and a pattern can occur without a press. More realistic verification requires independent, consented recordings with timestamped events.

## Run locally

From the webapp directory, use the project Python environment with the pinned scikit-learn version.

~~~sh
python -m unittest discover -s tests
python -m ml.replay_sos
python -m ml.evaluate_sos_matcher
~~~

The trained model is included. To retrain it, run `python -m ml.train_sos_matcher` before evaluation. To try the optional monitor locally, start Flask with `NEUROSYNC_SOS_MULTISENSOR=1 python app.py` and select Device 2. Restart without that variable to return to the original matcher.
