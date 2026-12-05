# DCG-NILM Experimental Package

Reproducibility package for the manuscript **“Duty-Cycle-Governed Representation Adaptation for Cross-Period Non-Intrusive Load Monitoring”** submitted to *Applied Intelligence*.

This public GitHub repository contains the complete production-level experimental code, derived data, and result files that directly support the reported tables, figures, and supplementary results of the manuscript. All directory and file names in the archive are ASCII-only. The shipped scripts are identical to the originals except that path constants were rewritten for the ASCII layout; no algorithm, seed, split, threshold, or other experimental parameter was changed.

Figure-generation scripts are **not** included: they are manuscript visualization utilities (`手稿1/figures/`), not experimental code. All six figures can be regenerated from the result files in `results/`.

---

## Data availability

All derived data tables are included in this repository under `data/`: the UK-DALE derived CSV, the four REDD derived CSVs, and the AMPds2 parquet. The original source datasets are public and external to this repository: UK-DALE and REDD, plus AMPds2 (Harvard Dataverse, doi:10.7910/DVN/FIE0S4). The construction of every derived table is fully specified in Supplementary Material S1 and in the source scripts. All reported numeric results are included under `results/` and can be verified without retraining.

---

## 1. Package layout

```text
DCG_NILM_Experimental_Package_2026-12-05/
├── README.md
├── requirements.txt
├── MANIFEST.sha256
├── code/                                  # production scripts
├── results/                               # result files used by the manuscript
└── data/
    ├── ukdale_house1_agg+appliances_6s.csv
    ├── redd/
    │   ├── REDD_house2_train.csv
    │   ├── REDD_house2_test.csv
    │   ├── REDD_house3_train.csv
    │   └── REDD_house3_test.csv
    └── ampds2/
        └── ampds2_15min.parquet
```

The `code/` and `results/` directories are siblings under the package root. All scripts resolve data paths relative to the package root (`ROOT = code/..`). Do not flatten the archive when extracting.

---

## 2. Software environment

The experiments were run with:

| Component | Tested version |
|---|---|
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.1 |
| PyTorch | 2.15.0+cpu |
| pyarrow | 26.0.1 |

Install with:

```bash
python -m pip install -r requirements.txt
```

The implementation is CPU-only; no GPU is required. All random seeds, splits, and constants are fixed in the scripts: seeds `0–14`, `θ = 10 W`, `π* = 0.1`, `π_sparse = 0.01`, `Q* = 0.99`.

---

## 3. Included production scripts

All scripts are in `code/`.

| Script | Role in the manuscript |
|---|---|
| `v1_ablation_sensitivity.py` | Fig. 1, Tables 4–5, Fig. 5; also writes `v1_predictions.npz` |
| `v9_unified_all.py` | Tables 1–2, Table 7 (CNN row), Fig. 4, paired tests in Tables 2–3 |
| `v8_unified_oracle_baselines.py` | RevIN column of Table 2 |
| `v4_metrics_completeness.py` | Table 6 |
| `v2_cross_house.py` | Section 4.4 and Fig. 6(a), UK-DALE → REDD |
| `v7b_unseen_device_fixed.py` | Section 4.4 and Fig. 6(a), unseen-device check |
| `v5_q_energy_tradeoff.py` | Fig. 6(b), main-house Q scan |
| `v6_q_energy_independent.py` | Fig. 6(b), independent REDD Q scan |
| `v11_backbone_robustness.py` | Table 7 and Supplementary S1.7 (TCN / 1-D U-Net) |
| `v12_online_threshold.py` | Section 4.7, causal online threshold |
| `v13_online_vs_otsu.py` | Section 4.7, online threshold vs. Otsu closure |
| `v14_review_audit.py` | Supplementary S1.2: events, block bootstrap, θ sensitivity, oracle, energy error |
| `v15_ampds2_external.py` | Section 4.8, Table 8, Supplementary S1.3 (AMPds2 external validation) |

`v10_otsu_significance.json` has no separate script: the Otsu arrays are produced by `v9_unified_all.py` and summarized in that result file. The exact sign-flip p-values used in Tables 2–3 and Fig. 4 are likewise computed inside `v9_unified_all.py`; the earlier standalone `v3_permutation_exact.py` was a prototype based on a superseded result file and is not included.

---

## 4. Included result files

All files are in `results/`.

```text
v1_ablation_sensitivity.json
v1_predictions.npz
v2_cross_house.json
v4_metrics_completeness.json
v5_q_energy_tradeoff.json
v6_q_energy_independent.json
v7b_unseen_device_fixed.json
v8_unified_oracle_baselines.json
v9_unified_all.json
v10_otsu_significance.json
v11_backbone_robustness_full.json
v12_online_threshold.json
v13_online_vs_otsu.json
v14_review_audit.json
v15_ampds2_external.json
```

`v1_predictions.npz` stores the 15-seed per-window prediction scores. The re-analysis scripts (`v4`, `v5`, `v8`, `v12`, `v13`, `v14`) reuse it so that all post-hoc analyses use exactly the same predictions as the main experiment. It is included, so those scripts can be run directly without retraining. If it is deleted, run `v1_ablation_sensitivity.py` first to regenerate it.

Re-running a script overwrites its corresponding JSON file in `results/`.

---

## 5. Included data

### 5.1 UK-DALE derived table

`data/ukdale_house1_agg+appliances_6s.csv`

Derived from UK-DALE house 1 at 6-s cadence. It contains the aggregate and the three appliance channels used in the study (refrigerator, washing machine, microwave). Source: UK-DALE, cited as [42] in the manuscript.

### 5.2 REDD cross-house tables

`data/redd/REDD_house{2,3}_{train,test}.csv`

Source: REDD, cited as [43]. The aggregate columns are **constructed as the linear sum of appliance channels** and are used only for relative comparisons, as explicitly stated in the manuscript. They are not treated as a second real upstream meter.

### 5.3 AMPds2 external-validation table

`data/ampds2/ampds2_15min.parquet`

Source: AMPds2, cited as [46] and also available from Harvard Dataverse (doi: 10.7910/DVN/FIE0S4). The aggregate is `mains = MHE + WHE`, a real upstream meter at 15-min cadence.

---

## 6. Reproduction order

From the package root:

```bash
cd code

# Core training / ablation
python v1_ablation_sensitivity.py
python v9_unified_all.py
python v8_unified_oracle_baselines.py

# Metrics and cross-house checks
python v4_metrics_completeness.py
python v2_cross_house.py
python v7b_unseen_device_fixed.py
python v5_q_energy_tradeoff.py
python v6_q_energy_independent.py

# Robustness, causal-threshold audit, external validation
python v11_backbone_robustness.py
python v12_online_threshold.py
python v13_online_vs_otsu.py
python v14_review_audit.py
python v15_ampds2_external.py
```

The scripts write their outputs to `results/`. The included JSON files are the exact files used for the submitted manuscript.

---

## 7. What is not included

The following are intentionally excluded because they are auxiliary, historical, superseded, or not experimental code:

- Figure-generation scripts under `手稿1/figures/`
- `_make_springer_refs.py`, `_manuscript_data.py`, `v1_read_summary.py`
- `p0_adaptive_norm_probe.py`, `s1_decision_diag.py`–`s5_integrity_check.py`
- `nstep_decisive.py`, `v0_redd_extra_audit.py`, `v7_unseen_device.py`
- `v3_permutation_exact.py` and its archived JSON (superseded by the exact tests in `v9_unified_all.py`)
- backup directories, `成果包_N方向_2026-12-04/`, `results/_archive_superseded/`
- `v11_backbone_robustness_probe.json` (superseded by `v11_backbone_robustness_full.json`)
- internal review/decision notes and manuscript-building utilities

Protocol decisions and reproduction commands are summarized in Supplementary Material S1 of the manuscript.

---

## 8. Integrity

`MANIFEST.sha256` lists SHA-256 checksums for every included file except itself. Verify with:

```bash
sha256sum -c MANIFEST.sha256
```
