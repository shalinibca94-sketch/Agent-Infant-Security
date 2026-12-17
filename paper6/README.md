# Paper 6 — On-band infant cry detection and cry-reason hints

Code for Paper 6 (work in progress). All audio is processed at 8 kHz in 1-s windows.
Datasets are **not** included: CryCeleb2023 (CC BY-NC-ND 4.0, gated), Donate-a-Cry, ESC-50 and
LibriSpeech dev-clean are downloaded by `colab_cells/01_download_datasets.py`; no audio, features or
trained weights derived from CryCeleb2023 are redistributed.

| Cell | What it does |
| --- | --- |
| 01 | Download datasets to Google Drive (Hugging Face login by the user) |
| 03 | Resample to 8 kHz; split every source before mixing (CryCeleb by infant, ESC-50 by fold, LibriSpeech by speaker) |
| 04 | 1-s mixtures at controlled SNR (quiet, speech, alarm, environment, mixed) and log-mel features |
| 05 | Hand-crafted baseline and band-sized DS-CNN (about 29k parameters); recall by noise type and SNR; cross-dataset clip tests |
| 06 | Full-integer 8-bit model for the band (size, accuracy vs float); which non-cry sounds trigger the detector; consecutive-window alert rule |
| 07 | 20 h of continuous ward audio (test infants and test sounds only) with own and neighbour cry bouts; alert rule sweep (threshold, k consecutive windows, loudness gate); false alerts per hour, bout recall, time to alert |
| 08 | Two neighbouring bands (shared ward background, 10-30 dB attenuation between cots): cooperative cry attribution measured directly |
| 09 | Large pretrained reference: YAMNet zero-shot and frozen-embedding probe on the same clips |
| 10 | Cry reason (RQ4) on Donate-a-Cry: device-grouped 5-fold CV, three feature sets, chance level and permutation test |
| 11 | Leakage check: the same reason task under leaky protocols (window split with oversampling; random recording split) vs device-grouped |
| 12 | Cot spacing: cooperative attribution vs inter-band attenuation 0-30 dB (`p6_results_cell12.json`) |

Results: `results/paper6_results_summary.json` (Cells 5, 6, 9-11) and `results/p6_results_cell8.json` (two-band alerting, per-bout times).

`p6lib.py` holds the mixing, synthetic alarm and feature code used by every cell.
