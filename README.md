# SEQUEL — SErial QUantification of Electrocardiographic change across Leads

SEQUEL is an ECG foundation model for serial electrocardiogram comparison across clinical and wearable leads. It is pretrained **exclusively on openly licensed data** (MIMIC-IV-ECG: 640,757 ECGs, 129,081 patients) with objectives that mirror clinical ECG reading:

- **serial comparison** — a Δt-conditioned change module learns which report findings appear or resolve between consecutive ECGs of the same patient;
- **trait / state separation** — patient-stable and current-state embeddings;
- **any lead subset** — lead-wise tokens with factorised attention; a current reduced-lead (e.g. lead I) ECG can be compared with a prior 12-lead ECG;
- **report grounding** — alignment with machine statements (46-concept ontology) for zero-shot diagnosis; measurement grounding (PR, QRS, QT/QTc, axes).

This repository accompanies the manuscript *"An open-data foundation model for serial electrocardiogram comparison across clinical and wearable leads"* (under review).

> Naming note: the model was developed under the codename *TRACE*. Internal identifiers keep that codename (Python class `Trace`, alias `Sequel`; module `trace_model.py`; run tag `trace_main`; result keys `trace_*` / `TRACE`). They refer to SEQUEL.

## Contents
| Path | Content |
|---|---|
| `weights/sequel_v1.pt` | pretrained SEQUEL weights (6.8 M-parameter encoder + heads), `sequel_v1_args.json` hyperparameters |
| `example.py` | minimal usage: embedding with any lead subset, zero-shot scoring, new-finding (serial change) scoring |
| `sequel/` | all code: preprocessing, pretraining, evaluation, statistics, revision analyses (`rev_*.py`), tables and figures |
| `scripts/` | download helpers |
| `derived/` | patient-level split and record order for MIMIC-IV-ECG, 46-concept labels and statement ids per ECG, statement vocabulary, all evaluation cohorts (`tasks/*.parquet`) |
| `results/` | every result file underlying the tables and figures (JSON) |
| `paper/` | generated tables (Markdown/CSV) and figures (PDF) |

## Quick start
```bash
pip install -r requirements.txt
python example.py
```
Input ECGs: `(N, 12, 1000)` arrays in mV, 100 Hz, 10 s, lead order I, II, III, aVR, aVL, aVF, V1–V6. Convert raw recordings with `sequel/ecgprep.standardize(x, fs, lead_names)` (polyphase resampling, 0.5 Hz high-pass, centre crop). Leads that are absent are simply omitted (`embed(x, leads=[0])` for lead I).

## Reproducing the study
1. Set a working directory: `export SEQUEL_ROOT=/path/to/work` (default `~/sequel_work`), with `data/raw`, `data/proc`, `runs`, `baselines` sub-folders.
2. Download the open datasets into `$SEQUEL_ROOT/data/raw/`:
   - MIMIC-IV-ECG v1.0 (ODbL) — https://physionet.org/content/mimic-iv-ecg/1.0/ (zip, 33.8 GB) → `mimic_ecg/mimic-iv-ecg-1.0.zip`
   - PTB-XL v1.0.3 — https://physionet.org/content/ptb-xl/1.0.3/ → `ptbxl/`
   - Chapman–Shaoxing–Ningbo v1.0.0 — https://physionet.org/content/ecg-arrhythmia/1.0.0/ → `ecgarr/`
   - CPSC2018 and Georgia (PhysioNet/CinC Challenge 2021 v1.0.3, `training/cpsc_2018`, `training/georgia`) → `cinc2021/`
   - CODE-15% v1.0.0 — https://doi.org/10.5281/zenodo.4916206 (we used a byte-verified parquet mirror) → `code15/`
   - PhysioNet/CinC Challenge 2017 → `cinc2017/`
3. Preprocess: `python sequel/prep_mimic.py`, `python sequel/prep_external.py {ptbxl,cinc2017,ecgarr,cinc21,code15}`, `python sequel/build_text.py`, `python sequel/tasks_mimic.py`.
   The split used in the paper is reproduced by `mimic_data.py` (seed 2026) and is also provided in `derived/mimic_split_and_order.csv.gz`.
4. Pretrain: `python sequel/pretrain.py --tag trace_main --steps 20000` (≈18.6 h on one Apple M5 Max GPU). Ablations: `--no_serial`, `--no_trait`, `--hard_clip`, `--no_distill` (4 000 steps).
5. Comparators (place under `$SEQUEL_ROOT/baselines`): ECGFounder (https://huggingface.co/PKUDigitalHealth/ECGFounder + GitHub code), MERL (https://github.com/cheliu-computation/MERL-ICML2024, released checkpoints), HuBERT-ECG base (https://huggingface.co/Edoardo-BS/hubert-ecg-base).
6. Evaluate: `eval_benchmark.py`, `eval_internal.py`, `eval_external.py`, `eval_harmonized.py`, `merl_zeroshot.py`, `stats_tests.py`, `abl_internal.py`; additional analyses: `rev_internal.py` (decision curves, operating points, outcome-definition sensitivity, conventional measurements), `rev_native500.py`, `rev_chagas.py` (CODE-15% Chagas labels from the PhysioNet Challenge 2025 and SaMi-Trop), `rev_explain.py` (integrated gradients), `rev_efficiency.py`, `rev_richfeat.py`, `rev_fusion.py` and `rev_fusion_inc.py` (complementarity with ECGFounder); then `make_tables.py`, `make_tables_rev.py`, `make_tables_seeds.py` (two-seed ablations; pretrain with `--seed 1` and tags `abl_*_s1`), `make_figs.py`.
   Additional data for these analyses: SaMi-Trop (https://doi.org/10.5281/zenodo.4905618) and the CODE-15% Chagas labels (https://moody-challenge.physionet.org/2025/).

## Data licences
Code: MIT. Weights: released under CC BY 4.0. Files in `derived/` are derived from MIMIC-IV-ECG and are distributed under the Open Data Commons Open Database License (ODbL v1.0), as required by the source database; please also cite the original datasets (see `paper/` and the article). No raw waveforms are redistributed.

## Intended use
Research only. SEQUEL is not a medical device and must not be used for clinical decisions. Local recalibration (see the article) is recommended before any evaluation in a new population.

## Citation
See `CITATION.cff`.
