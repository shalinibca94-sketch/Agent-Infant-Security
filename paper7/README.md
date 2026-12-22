# Paper 7 — Bradycardia early warning on the infant band

Data: PhysioNet Preterm Infant Cardio-Respiratory Signals (PICS) database, Open Data Commons Attribution v1.0
(cite Gee et al., IEEE TBME 2017, and PhysioNet). Run the Colab cells in order; results are saved to
Google Drive (paper7_data).

| Cell | Purpose |
|---|---|
| 01 | Download PICS annotations and respiration signals; check every infant's record |
| 02 | Heart-rate and breathing series at 4 Hz; onsets verified against the slow-beat rule |
| 03 | 60-s windows, warning labels per horizon, 17 hand-crafted features, band-model input |
| 04 | Four models (monitor rule, logistic regression, gradient boosting, tiny CNN), leave-one-infant-out, horizons 5-60 s |
| 05 | Alarm rule on full recordings: warning time vs false alarms per hour, thresholds from training infants |
| 06 | Self-calibrated thresholds (first 6 h, no labels) and a 5/10-min watch tier; per-second scores saved |
| 07 | Watch-tier check (score 0-300 s before onset), breathing ablation, band-quality noise for detection and warning |
| 08 | Noise-robust learned detector (trained with band noise) and 8-bit conversion of the band CNN |
