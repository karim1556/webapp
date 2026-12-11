# Device 2 SOS pattern matching

Compare pulse, breathing, movement and other available wearable changes across short and long intervals before the first SOS press. Train a shared research classifier on simulated marked and unmarked sessions. Keep the existing pulse checks, including the personal SOS check, when additional channels are unavailable. Keep the quality checks for contact, gaps and vibration. Never use the button, scenario, simulator labels, session position or future readings as features.

Use a separate calibration set to choose a threshold that balances missed presses and false flags. Compare the new logic with the old on the same held-out sessions. Report accuracy, presses caught, false alarms, skipped cases and performance when scanning continuously. Include a fresh seed and a check with time-matched unmarked windows to expose midpoint bias. Aim for 80% accuracy while catching more events. Report the observed results even if below target.

Keep the new model opt-in for research in the local app. No production deployment, patient data changes, automatic notifications or diagnosis. Test fallback, feature isolation, quality checks and live integration. Keep the offline evaluation reproducible.
