# ClauseGuard · ToS-100
**Dilnaz Umarova and Jalil Kurbanov | ODS NLP & LLMs, Autumn 2026**

[Report](report.pdf) · [Executed notebook](ClauseGuard.ipynb) · [Results](results.json) · [Frozen protocol](https://github.com/40871-cpu/clauseguard-nlp/commit/770bc9c808e8cafb33f0c975c1834644672b6174)

## Team

**Dilnaz Umarova (50%)** reviewed the literature and prior approaches, prepared and preprocessed the dataset, developed and implemented the baselines, analyzed errors and prepared the report.

**Jalil Kurbanov (50%)** designed and implemented the proposed model, engineered features and computed semantic embeddings, evaluated the models, tuned hyperparameters, verified reproducibility and prepared the repository.

**AI assistance.** AI tools were used to assist with project development and report preparation.

## Scope of the SOTA claim

**To the best of our knowledge, ClauseGuard achieves the highest reported performance under the original released ToS-100 ten-fold evaluation protocol.**

This assessment covers publications we identified through 22 December 2026. We compare positive-class F1 averaged over the [ten released document folds](https://github.com/federicoruggeri/Memnet_ToS/blob/21dce3c609067e32a89f71d6a99fb6d69ae7670c/prebuilt_folds/tos_100_splits_10_kfold.json) and then over five categories, using the [original 80/20 split function](https://github.com/federicoruggeri/Memnet_ToS/blob/21dce3c609067e32a89f71d6a99fb6d69ae7670c/data_loader.py#L131-L148) without refitting.

* [ClauseGuard results](released_results.json) show **65.93% for Fusion** and **65.92% for Guided**. Guided was the prespecified primary model. The 0.013-point difference gives no clear advantage to either system. The separate 67.72% refit experiment is excluded from this claim.
* [Ruggeri et al. (2022), Table 7](https://doi.org/10.1007/s10506-021-09288-2) yields 62.44% for strong MANN and 62.60% when averaging the best score in each column across models. Guided exceeds every published column maximum. Its mean is 3.48 percentage points above strong MANN.
* [Ruggeri et al. (2026), Table 2 and Section 6.2](https://aclanthology.org/2026.tacl-1.107/) use repeated 80/10/10 partitions and binary macro-F1. Those scores cannot establish a ranking under this protocol.

The [2026 corpus description](https://zenodo.org/records/22691656) confirms the released count of 20,417 clauses. The 2022 paper describes 21,063. We cannot verify row identity or rule out unlocated results. The folds had been evaluated previously, so the ranking is provisional.

## Replication update · use page 4 for the paper comparison
**65.92% Guided vs 62.44% strong MANN** (mean of the five positive F1 columns in [Table 7](https://doi.org/10.1007/s10506-021-09288-2)). Fusion scores 65.93%. The [locked follow-up](https://github.com/40871-cpu/clauseguard-nlp/commit/d254470222c671cbbb64731e66570171aaf85dfa) calls the original DataHandle.get_split from the pinned Python source, preserving CSV order. The final 20% of remaining rows are used for threshold selection only. One document crosses the train/validation boundary per fold as in the released code. Test contracts never overlap. The release contains 20,417 rows vs 21,063 in the paper.

From tos100/final after installation and python fetch.py, run:

    python released_eval.py

For a fresh run, use python encode.py once, then:

    python released.py
    python released_eval.py --rebuild
    python released_eval.py

To skip fitting, copy evidence/released_fold_*.npz from the submission archive here before --rebuild. Rebuilding checks validation optima and regenerates predictions and tables. released_results.json is in percent. released_scores.csv uses fractions. The original grouped experiment below is separate. Both experiments used the same frozen vectors.

## Grouped calibration and refit

Can similarities to expert descriptions improve unfair-clause detection? Five independent linear SVMs flag arbitration, unilateral changes, content removal, liability limitations and unilateral termination. The target is the released annotation, not legal validity.

| Same 10 document folds, mean positive F1 | % |
|---|---:|
| Hashed word TF-IDF | 66.19 |
| Frozen MiniLM | 57.35 |
| Word + MiniLM | 66.96 |
| Word + MiniLM + 78 standardized rationale similarities | **67.72** |

The last contrast gains 0.77 percentage points before rounding. The paired fold bootstrap interval includes zero. Guided wins 7/10 folds. After excluding exact train-text matches at evaluation it scores 67.86%. Prior project results were known. This is an exploratory extension with fixed choices before new outer scoring.

## Run
From a repository checkout or extracted submission, enter **tos100/final**. Use Python 3.10 (tested 3.10.13), Git and a clean virtual environment. No authentication or paid API required for public assets.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python fetch.py
    python evaluate.py

This downloads the authors' pinned release, checks hashes against ../audit.json and protocol.sha256, checks group separation, and verifies all 200 F1 scores against raw labels and compact predictions using counts and sklearn. The notebook runs the same verification. To train from scratch in a fresh checkout:

    export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
    python encode.py
    python experiment.py
    python evaluate.py --rebuild
    python evaluate.py
    python plot.py
    tectonic report.tex

Tectonic is a separate LaTeX compiler. The PDF source contains the recorded numbers. If running a modified experiment, refresh the tables manually. Run from a clean folder to avoid reusing fold caches. The submitted ZIP additionally includes raw fold margins in **evidence/** outside the code folder. Copy its fold_*.npz files to tos100/final to audit all 200 inner threshold choices with evaluate.py --rebuild without retraining. Use a disposable copy because rebuilding replaces scores and predictions. The GitHub checkout intentionally omits these large intermediate caches.

## Protocol and files
* encode.py reads only clause text and five shared KB files. Frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) ran on Apple MPS. CPU and CUDA fallbacks are included. Hardware differences can shift margins. No ToS-100 labels are listed in the encoder training sources. Raw text overlap cannot be excluded.
* experiment.py uses the [released splits and corpus](https://github.com/federicoruggeri/Memnet_ToS/tree/21dce3c609067e32a89f71d6a99fb6d69ae7670c). Inner GroupKFold uses five deterministic splits. All IDF and similarity statistics are learned inside each fit. SVM seed 42. Thresholds maximize pooled inner F1 before refitting on 90 contracts. No test threshold selection. parallel.py optionally dispatches named folds. fit.log and worker logs cover folds 0–3, 4/7/9 and 5/6/8. Local protobuf warnings in encode.log did not stop encoding.
* predictions.npz contains pred[row,method,category], fold, methods and categories in original CSV order. scores.csv contains per-fold counts and the exact-match exclusion check. results.json includes percentile intervals (10,000 bootstrap draws, seed 42). Inspect zero-based rows 2275, 5148, 2297, 16952 and 7945 in the notebook.
* [Ruggeri et al., Table 7](https://doi.org/10.1007/s10506-021-09288-2) gives a strong MANN mean of 62.44% calculated across five columns. Its paper describes 21,063 sentences vs 20,417 released, and holds back validation data. [TACL 2026, Table 2](https://aclanthology.org/2026.tacl-1.107/) uses repeated 80/10/10 splits and binary macro-F1.
* The parent directory contains the earlier 66.09% benchmark on GitHub. The original UNFAIR-ToS project is untouched. Use this directory's requirements and commands for the report. Data and model weights remain upstream.
