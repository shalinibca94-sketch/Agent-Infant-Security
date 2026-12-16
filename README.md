# Cooperative Server-Free Detection of Infant Abduction in Hospitals

Simulation code and results for the paper:

> Shalini N, S. Iwin Thanakumar Joseph, SateeshKumar Palanisamy.
> *Cooperative Server-Free Detection of Infant Abduction in Hospitals: An Agent-Based Edge IoT Framework with Automatic Transfer Authorisation.* (Under review.)

The framework uses low-cost microcontroller agents on the infant band, at the cradle, in every room and corridor and at every exit. The agents share evidence over ESP-NOW and decide locally whether an infant is being removed. No server, gateway or cloud is involved. Its components are:

- **Band-cut trigger**: an immediate alarm when the band's strap loop opens.
- **Fault-tolerant fingerprint localiser**: estimates the infant's position using only live agents (Eqs. 1–3).
- **Weighted risk score**: combines camera, motion and location evidence (Eq. 4), with an exit-proximity rule (Eq. 5).
- **Transfer token**: issued when a staff badge is next to the band, so that authorised moves to the NICU, laboratory or incubator room raise no alarm (Eq. 6).

## Repository contents

| Path | Content |
|---|---|
| `paper4_simulation.ipynb` | Colab/Jupyter notebook: Cells 1–13 reproduce Sections 6.1–6.7; Cell 7b adds the two patent-based baselines (tag + tamper, RTLS geofence); Cells 14–16 add the ICVD camera evidence (Section 6.8) |
| `paper4_simulation.py` | The same code as a plain Python script |
| `results/paper4_results.json` | Thresholds, main results (Table 7), Kaplan–Meier medians, robustness (Table 8) |
| `results/paper4_patent_baselines.json` | Tag-and-tamper and RTLS-geofence baselines: main results with 95% CIs and robustness to device failure (IEEE IoT-J version, Tables IV–V) |
| `results/paper4_extra_results.json` | Weight sensitivity (Table 9) and McNemar test |
| `icvd/icvd_detector.py` | ICVD crib-take detector: feature extraction, training, validation and unseen-camera scores (Tables 10–11) |
| `rssi/real_rssi_localisation.py` | Real-signal test of the localiser on the public UCI BLE RSSI dataset (Section 6.9, Table 14) |
| `results/paper4_real_rssi_localisation*.csv` | Table 14 values (copied from the notebook output, 3 decimals as printed) |
| `results/paper4_results_icvd.json`, `results/paper4_icvd_seeds.csv` | Simulated vs ICVD camera (Table 12) and five-seed results (Table 13) |
| `figures/` | Figures 1–7 of the paper (600 dpi PNG; Figure 1 also as vector PDF) |
| `requirements.txt` | Python packages |

## How to reproduce

**Google Colab (recommended):** open `paper4_simulation.ipynb` in Colab and choose **Runtime → Run all**. Cells 1–13 take about 5–6 minutes; Cells 14–16 need the ICVD scores (see below) and take about 10 minutes more.

**Local:**

```bash
pip install -r requirements.txt
python paper4_simulation.py
```

All randomness uses a fixed seed (`SEED = 20261202`), so every number is reproduced exactly.

## Main results (test set, 1,200 episodes, 1 false alarm per 8-hour shift)

| Method | Walk-out detected (median s) | Band cut detected (median s) | Route deviation detected (median s) | Transfers with alarm |
|---|---|---|---|---|
| **Agent-based (proposed)** | **100% (17)** | **100% (5)** | 99.5% (17) | 0.3% |
| Central server, same sensors | 100% (17) | 100% (5) | 99.5% (17) | 0.3% |
| Cradle-only | 1.0% | 0% | 0.5% | 2.3% |
| Exit-only RFID | 100% (50) | 0% | 100% (20) | 0% |

With 40% of devices failed, the agent-based design still detected **92.3%** of abductions, against **57.3%** for a central server (exact McNemar p < 10⁻³¹).

## Validation with real camera evidence (ICVD)

The camera evidence of the simulation can be replaced by the scores of a crib-take detector trained on the
[Infant Care Video Dataset (ICVD)](https://doi.org/10.1109/COMPSAC65507.2025.00299) (4,144 clips, 12 care actions).

1. Request access to ICVD and accept its data-use agreement. **No ICVD clips, frames or features are included here.**
2. Run `icvd/icvd_detector.py` in Colab with a T4 GPU (feature extraction takes about 40 minutes).
   It writes `icvd_scores_unseen_camera.csv`: every clip scored by a model that never saw that camera.
3. Run Cells 14–16 of `paper4_simulation.ipynb`.

| Result | Value |
|---|---|
| Detector, held-out test split | AUC 1.000, F1 0.990 |
| Detector, unseen cameras (all 4,144 clips) | AUC 0.996 |
| Detector, clip length controlled | AUC 0.998 (duration alone 0.499) |
| Framework with ICVD camera, 5 seeds | Walk-out and band cut 100%, route deviation 98.6%; 0.83 false alarms per shift (95% CI 0.56–1.18) |
| Cradle-only with the same detector | No threshold meets the false-alarm budget |

## Simulation model

- **Floor**: ward, NICU, laboratory, incubator room, 3 corridor junctions and 2 exits.
- **Agents**: 10 listening agents (7 room/corridor, 2 exit-gate, 1 cradle camera).
- **Radio**: log-distance path loss with P₀ = −45 dBm, n = 2.7, σ = 5 dB shadowing and 10% packet loss.
- **Scenarios**: routine care, authorised transfer, walk-out, band cut and route deviation.
- **Calibration**: every method is calibrated to the same false-alarm budget on a separate calibration set.

## License

Code: MIT License (see `LICENSE`).

## Contact

Shalini N, Department of Computer Science and Engineering, Alliance School of Advanced Computing, Alliance University, Bengaluru, India. Email: shaliniPHD724@ced.alliance.edu.in

## Paper 5: enrolment-free staff role verification

The follow-up work, which adds a camera-based role check to the transfer token, is in [`paper5/`](paper5/README.md).
