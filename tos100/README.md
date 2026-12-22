# ClauseGuard: ToS-100 guideline-aware benchmark

This is a standalone, additional experiment in the same legal NLP research project, by Dilnaz Umarova and Jalil Kurbanov. It does not replace or alter the existing UNFAIR-ToS code/results.

## Result on the released original ten-fold protocol

| Category | Best reported in Ruggeri et al. 2022 Table 7 | ClauseGuard guideline hybrid |
|---|---:|---:|
| Arbitration | 52.60 | 54.01 |
| Unilateral change | 67.30 | 70.34 |
| Content removal | 60.60 | 67.26 |
| Limitation of liability | 65.90 | 68.09 |
| Unilateral termination | 66.60 | 70.73 |
| Mean | 62.60 | **66.09** |

Positive-class F1 (%), averaged over the ten original document-held-out folds. The published mean is an upper envelope across the five published methods, not the result of a single model. Publication: https://doi.org/10.1007/s10506-021-09288-2 (Table 7). The release CSV contains 20,417 clauses; the paper reports 21,063. The 2026 TACL paper https://doi.org/10.1162/TACL.a.804 uses a different split/metric and is not a directly comparable result. We report a scoped improvement over the 2022 table, not universal SOTA.

## Run from this directory
Python 3.12, CPU (AVX2 recommended).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python fetch_assets.py
python verify.py
python embed.py
python benchmark.py
python audit.py
python build_report.py
pdflatex report.tex
pdflatex report.tex
```

The verification step recalculates all 250 results from the committed compact predictions and the downloaded official labels with the published folds. For a fresh experiment, remove/move the generated metrics_by_fold.csv and predictions.csv to a separate folder before running benchmark.py; the script resumes completed folds if both files exist. The published baseline scores and code hashes are in audit.json. We do not redistribute raw contracts or encoder weights. Dataset and knowledge base: https://github.com/federicoruggeri/Memnet_ToS pinned to commit 21dce3c609067e32a89f71d6a99fb6d69ae7670c. Encoder: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2, file hashes pinned in audit.json.

## Files
- report.tex: article-style report source; comparison.png: figure.
- benchmark.py: all five models, inner group split, validation-only thresholds, original outer test folds.
- embed.py: frozen quantized ONNX MiniLM encoder and guideline similarities.
- metrics_by_fold.csv, summary.csv: measured results and configuration per fold/category/model.
- oof_predictions.npz: row-aligned ground truth and predictions; 20,417 rows, 5 models, 5 categories.
- audit.json, audit.py, verify.py: independent metric and integrity checks.
- build_report.py: creates the TeX report and plot after a fresh benchmark run.

The document splits are strictly disjoint; repeated contract language can still appear across providers, and exact duplicates are counted in the audit. There is no tuning on outer test labels. The public benchmark is not a blind test; no universal SOTA or legal advice is claimed.
