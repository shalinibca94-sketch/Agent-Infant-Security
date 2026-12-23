# Paper 8 — results summary (Colab outputs, Cells 3–8)

Dataset: UJI long-term Wi-Fi fingerprinting dataset (Mendoza-Silva et al., Data 2018; Zenodo 3748719; data CC BY 4.0).
104,160 scans, 25 months, floors 3 and 5, 212 positions (48 training, 164 test-only), 87 access points kept.

| Cell | Key result |
|---|---|
| 3 | Month 1: zone accuracy kNN 79.2%, random forest 84.7%, gradient boosting 84.8%, neural network 83.1%; new positions 74.9–80.1%; floor 100%; 94–97% of errors are the neighbouring zone |
| 4 | Trained once: accuracy falls after ~month 11 (55% of month-1 access points still heard at month 12); mean months 2–25: RF 73.7%, kNN 61.1%, GB 60.5%, NN 61.7%; monthly re-training 72.9–75.0% |
| 5 | Relative signal: mean 74.8%, exit recall 85.6%; self-updating + relative: 75.7% (month 25: 77.6%); ward-owned access points only: 55.8% |
| 6 | Band conditions (6 dB + 20% missed + 10 strongest): RF band-aware 72.3%, NN band-aware 68.8%, 8-bit 68.5% (13.0 kB, 7,976 parameters) |
| 7–8 | Attack detection (k=3, q=0.999): jamming and shielding 100% in 6 s; fake access points 68% (15 s); perfect replay 20% (39 s); 0.78 false attack alarms/h |
| 8 | Exit alerts (w=3, θ=0.8): 97.9% of 480 carry paths, median 6 s after entering the exit zone; false alerts 0.88/h (cot, nursery), 13.2/h (corridor) |
