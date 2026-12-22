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
| 05 | Alarm rule on full recordings (resumable) |
| 06 | Self-calibrated thresholds and 5/10-min watch tier |
| 07 | Watch-tier check, breathing ablation, band-quality noise |
| 08 | Noise-trained bradycardia detector and 8-bit network |
| 09 | (version 2) MAX30102 (PPG) band sensor: simulated pulse signal from each infant's real beats, on-band beat detector, detection and warning at three activity levels |
| 09b | Check of the PPG simulation (breathing wobble found to hide pulses; capped in version 2) |

Results: `results/` (Cells 2, 5, 7, 8). Main findings: warning AUC 0.758 (boosting) / 0.749 (18.5-kB network) at 10 s
on unseen infants; at ~1 false alarm/h only 15-19% of events warned, median 4.6-5.6 s; minute-ahead forecasts at chance;
noise-trained detector 91.0% at 0.20 false/h (clean) and 69.8% at 0.27 false/h (moderate band noise) vs the
two-slow-beats rule 42.4% at 9.24 false/h.
