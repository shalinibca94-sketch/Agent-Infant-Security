# Paper 5 — Who is holding the badge? Enrolment-free clinical role verification for infant security

Code for the experiments in *"Who Is Holding the Badge? Enrolment-Free Clinical Role Verification Against
Stolen Badges and Staff Impersonation in Infant Security"* (Shalini N, S. Iwin Thanakumar Joseph,
SateeshKumar Palanisamy, Alliance University).

The work extends the server-free agent framework in the root of this repository (Paper 4). A camera at the
cradle checks whether the person holding a staff badge acts in the clinical role the badge claims, using
**behaviour** (body pose, position and 5-s movement) and **attire** (head-blurred person crop, MobileNetV3-Small),
combined by a **minimum rule**. No face is recognised and no one is enrolled. A failed check withdraws the
transfer token of the Paper 4 agents.

## Data (not included)

| Dataset | Use | Access |
| --- | --- | --- |
| 4D-OR (Özsoy et al., MICCAI 2022) | 6 labelled surgeries, 4 roles, 3D poses, colour images | Request form from the dataset authors (CC BY-NC) |
| MM-OR (Özsoy et al., CVPR 2025) | 12 surgeries, 6 roles, 2D poses, panoptic masks, staff who change roles | Request form from the dataset authors |

Download links are personal; paste your own link where a cell says `PASTE_YOUR_..._HERE`. No dataset images,
crops or features are redistributed here.

## Running (Google Colab, CPU or GPU)

Files in `colab_cells/` are Colab cells; run them in file-number order in one session.

| Cell | What it does | Output (saved to Google Drive) |
| --- | --- | --- |
| 00 R0 | Loads the Paper 4 simulator from this repository | – |
| 01 Cell 11c | Head-blurred, visibility-filtered person crops from 4D-OR | `paper5_crops_v2.zip` |
| 02 Cell 12c | RQ1/RQ2: attire, behaviour, fusion, impostor tests | `paper5_attire_fusion_v2.npz` |
| 03 Cell 14 | Bootstrap 95% confidence intervals | `paper5_confidence_intervals.json` |
| 04 Cell R1 | RQ3: role check inside the Paper 4 agents (stolen-badge abductions) | `paper5_rq3_results.json` |
| 05–08 Cells M1, M2, M6, M7 | MM-OR: inspect, build role table from masks and poses, leave-one-surgery-out and person-change tests | `paper5_mmor_roles.npz`, `paper5_mmor_results.npz` |
| 09 Cell F1 | Data for the 3D-surface and dual-axis trade-off figures | `paper5_fig_data.json` |
| 10 Cell F2 | Time from pick-up to first alert for every stolen-badge abduction (competing-risk survival curves) | `paper5_time_to_alert.json` |

Cells 02–03 need `paper5_4DOR_roles.npz` and `paper5_behaviour_features.npz`, produced by the 4D-OR
preparation cells (download of the small label/pose files, role labels, 3D poses and behaviour features);
those cells are being added to this folder. Cells 04 and 09 need Cell 00 first.

## Main results (`results/paper5_results_summary.json`)

* Behaviour cue, 4D-OR leave-one-surgery-out: macro F1 0.859 (95% CI 0.850–0.866); attire 0.748, 0.696 with the background masked; shuffled-label control 0.247.
* MM-OR, six roles: macro F1 0.772; staff in a new role were given their old role in 0.5% of detections.
* Impostors caught at 5% genuine rejection, minimum rule: 92.6% stolen badge, 91.9% costume (average rule: 23.2% of costumes).
* Ward simulation: 71% of stolen-badge abductions flagged before leaving the ward, median 4 s after pick-up, 1.07 false alarms per 8-h shift (none in the ward without the check).

## Licence

Code: MIT (see `LICENSE` in the repository root). Dataset terms of 4D-OR and MM-OR apply to their data.
