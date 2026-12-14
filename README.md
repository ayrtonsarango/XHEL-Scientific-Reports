# XHEL: Supplementary Data and Code

This repository contains the supplementary tables, verification scripts, figure generators, and reference model code for the manuscript submitted to *Scientific Reports* (Nature Portfolio):

- **Title:** XHEL: An Explainable Hybrid Model for Emotion Analysis in Spanish: Application to Doctor-Patient Co-Decision
- **Authors:** Ayrton Sarango (1,*), Antonio Jiménez-Martín (1), José María Moreno-Jiménez (2)
- **Affiliations:**
  1. Department of Artificial Intelligence, Universidad Politécnica de Madrid, Madrid, Spain
  2. Department of Statistical Methods and Operations Research, Universidad de Zaragoza, Zaragoza, Spain
- **Corresponding author:** ayrton.sarango@alumnos.upm.es

## Privacy and Data Scope

No clinical transcripts, consultation audio, or personally identifiable patient information are stored in this repository. Access to the primary-care consultation transcripts is restricted under patient privacy rules and approval from the Ethics Committee of Aragón (CEICA). For the clinical case study, this repository includes only de-identified aggregate summaries, role and phase valence curves, and lexical audit metrics without source texts.

## Repository Contents

- `source_data/`: Aggregate CSV and JSON files backing all manuscript tables and figures, including the 20-seed SemEval-2018 paired comparisons, Holm-Bonferroni per-label tests, shared calibration audits (`original_full_audit/`), EmoEvent transfer metrics, GPU timing benchmarks, and de-identified clinical summaries.
- `scripts/`:
  - `verify_supplementary_tables.py`: Checks the 22 required CSV files, verifies that no raw text columns exist, and recomputes the 20-seed paired tests, bootstrap confidence intervals, Holm corrections, and Table 3 timing checks.
  - `generate_scientific_reports_figures.py`: Generates Figures 2, 3, and 4 in PDF and 300 DPI PNG formats from `source_data/`.
  - Reference training and evaluation scripts (`xhel_core.py`, `train_and_verify_xhel.py`, `run_20seeds_and_xai_bench.py`, `run_clinical_inference_and_benchmark.py`, `evaluate_emoevent_transfer.py`, `evaluate_gate_ablation.py`, `bootstrap_clinical_trajectory.py`, `verify_original_20_seed_audit.py`, `audit_original_xhel_exact_groups.py`, `rerun_original_seed.py`).
- `EMOEVENT_TRANSFER_PROTOCOL.md`: Frozen protocol and execution record for EmoEvent external transfer.
- `PARTIAL_ANNOTATION_PROTOCOL.md`: Protocol and execution records for the 20-seed audit, calibration checks, and auxiliary transfer experiments.
- `requirements.txt`: Python packages required to run verification and figure generation.

## Quick Start

Install Python 3.10 or newer and the verification dependencies:

```bash
pip install -r requirements.txt
```

Verify the supplementary tables and statistical tests:

```bash
python scripts/verify_supplementary_tables.py
```

Regenerate Figures 2, 3, and 4 into `figures/`:

```bash
python scripts/generate_scientific_reports_figures.py
```

## Full Model Training and External Datasets

The verification and figure scripts above run directly from the files in this repository. Re-running full model training, checkpoint audits, or clinical inference from scratch also requires PyTorch, Hugging Face `transformers`, `scikit-learn`, `joblib`, the internal `emoclin` package, trained model checkpoints, and the external or restricted source datasets:

- **SemEval-2018 Task 1 (Spanish):** Public Affect in Tweets benchmark (Mohammad et al., 2018).
- **EmoEvent (Spanish):** https://github.com/fmplaza/EmoEvent
- **Spanish-MEACorpus-2023 v1:** https://doi.org/10.5281/zenodo.18246241
- **EMOVOME v2:** https://doi.org/10.5281/zenodo.10694370
- **Clinical consultations:** Restricted under CEICA ethics terms; de-identified aggregate tables are provided in `source_data/`.

## Acknowledgements

This work was supported by the Agencia Estatal de Investigación (AEI), Ministerio de Ciencia, Innovación y Universidades (Spain), under Projects PID2022-139863OB-I00 and PID2024-155179NB-C22, and by the Government of Aragon and the European Regional Development Fund (ERDF) under Project LMP35-21.
