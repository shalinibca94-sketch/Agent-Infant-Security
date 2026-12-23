# Paper 8 — Attack-aware zone-level infant tracking from Wi-Fi signals

Data: UJI Long-Term Wi-Fi Fingerprinting Dataset (Mendoza-Silva et al., *Data* 2018; https://zenodo.org/records/3748719), data licensed CC BY 4.0.
Run the Colab cells in order on a CPU runtime with Google Drive mounted; results are saved to `MyDrive/paper8_data`.

| Cell | Purpose |
|---|---|
| 01 | Download and check the dataset |
| 02 | Load all scans once; positions and layout |
| 03 | Virtual ward zones; month-1 zone models (RQ1) |
| 04 | Train once, test on months 1–25; monthly re-training reference (RQ2) |
| 05 | Long-term fixes: ward-owned access points, relative signal, self-updating (RQ2) |
| 06 | Band conditions, band-aware training, 8-bit network (RQ3) |
| 07 | Attack simulation and detection: jamming, shielding, fake access points, replay (RQ4) |
| 08 | Exit alerts on carry paths; attack-alarm trade-off (RQ5, RQ4) |

Results: `results/` (summary and outputs).
