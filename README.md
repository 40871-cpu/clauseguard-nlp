# ClauseGuard — detecting potentially unfair clauses in online terms of service

NLP & LLMs final project. English, sentence-level multi-label classification of eight types of potentially unfair consumer-contract clauses. This is a research prototype; it does not determine legality, enforceability, or provide legal advice.

## Research question
Can lexical word/character features and compact transformer sentence embeddings, combined with validation-selected per-label thresholds, improve recognition of infrequent risk categories compared with a basic TF-IDF model?

## Data
The project uses the published [LexGLUE UNFAIR-ToS](https://huggingface.co/datasets/coastalcph/lex_glue) subset: 5,532 training, 2,275 validation, and 1,607 held-out test sentences. The published split is retained. Original corpus: Lippi et al. (2019), [CLAUDETTE](https://doi.org/10.1007/s10506-019-09243-2); benchmark: Chalkidis et al. (2022), [LexGLUE](https://aclanthology.org/2022.acl-long.297/). The benchmark dataset card indicates CC-BY-4.0. Download script pins repository revisions and verifies SHA-256; neither source documents nor labels were collected or independently annotated by the student.
 
## Run
Python 3.12 recommended. Tested in a CPU-only environment. The saved classifier and metrics are included; rerunning training is optional for the presentation.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
python -m pip install -r requirements-legal.txt
python download_assets.py
python run_experiment.py
python analyze_results.py
python finetune_legal.py
python ensemble.py
python finalize_results.py
python evaluate_external.py
python predict.py --text "We may change these terms at any time without notice."
```

Use `python predict.py --file agreement.txt` for multiline English text. The splitter is intentionally simple; the evaluation dataset already has sentence boundaries. The demo flags possible categories, not legal conclusions.
 
The compact transformer, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), is a frozen pretrained encoder (not trained from scratch, not fine-tuned here). Its model weights are downloaded separately; no external API key is required. Run `python run_experiment.py --sparse-only` for a shorter lexical-only experiment (overwrites results). The full experiment is required for the comparison. The follow-up experiment uses pretrained LEGAL-BERT-small (6 transformer layers, 35M parameters), freezes the first four layers and embeddings, and trains the upper two layers and a classification head for four epochs with weighted binary cross-entropy. The adapted parameter delta is stored separately, with source attribution and CC BY-SA 4.0 terms for the underlying model.

## What is included
- `download_assets.py`: version-pinned data and pretrained encoder download.
- `run_experiment.py`: vectorization, model training, validation-only tuning, held-out evaluation, charts and model artifact.
- `predict.py`: interactive command-line inference.
- `results/metrics.json`: all actual metrics and validation search results.
- `results/classifier.joblib`: fitted vectorizers, classifier, thresholds and labels. Only load from a trusted source.
- `results/comparison.png`, `results/per_class.png`: figures.
- The final report is submitted separately through the course platform.
- `ClauseGuard.ipynb`: demonstration with saved outputs.
 
## Evaluation
Each sentence can have zero or more of eight risk categories. For benchmark micro/macro F1, an extra "no category" indicator is appended only when all eight labels are absent, as described in Appendix B of LexGLUE. Risk-only macro F1 is also reported to expose minority class behavior. Train sets fit models; validation sets select hyperparameters and thresholds; the official test split is used for evaluation. The initial five test results were available before LegalBERT-small and ensembling were added, so the extension is exploratory; thresholds and weights use validation only. No SOTA claim is made. The GitHub terms pilot is an AI-assisted draft annotation, not expert ground truth. It is solely an external exploratory evaluation, not a train or validation set. Synthetic demo examples are not training or test evidence.

## Authorship and AI assistance
Prepared for the course project of Dilnaz Umarova and Jalil Kurbanov with AI assistance in research, coding, experiment organization and drafting. Review the methods and results before submission and follow the course's disclosure rules. The experiments are actual executed code, not invented metrics. The published dataset and pretrained encoder are attributed above.

Additional scripts: finetune_legal.py (LegalBERT training), analyze_results.py (ablations), finalize_results.py (combined metrics and figures), evaluate_external.py (pilot). See MODEL_LICENSE.md for attributions.

The calibrated ensemble combines development-standardized margins/logits from word SVM, hybrid SVM and LegalBERT-small. Ensemble weights and per-label thresholds use only validation predictions.

## Measured results on the official test split

| Approach | Validation Macro-F1 | Test Micro-F1 | Test Macro-F1 |
|---|---:|---:|---:|
| Word TF-IDF + LR | 22.77% | 90.03% | 23.91% |
| Word TF-IDF + SVM | 74.74% | 95.26% | 78.51% |
| Word+char SVM tuned | 78.73% | 94.89% | 77.69% |
| MiniLM + LR tuned | 74.63% | 92.41% | 68.50% |
| Hybrid SVM tuned | 78.81% | 94.55% | 77.38% |
| LegalBERT-small partial fine-tune | 79.83% | 95.67% | 81.83% |
| Calibrated score ensemble | 81.73% | 95.81% | 83.64% |

The exploratory ensemble reaches 83.64% macro-F1 and 95.81% micro-F1. Published Legal-BERT (83.0 / 96.0 macro / micro) is close on macro but higher on micro; significance was not established (sentence bootstrap 95% interval 79.09–87.12% for our macro-F1). Corrected LexGLUE v4 Table 3 reports TF-IDF+SVM 75.0 / 94.7 (macro / micro, https://arxiv.org/abs/2110.00976v4). Siddig and Georges (2026 preprint, Table 5, https://arxiv.org/abs/2610.13722) report 86.0 / 96.8. We do not claim SOTA. The hybrid SVM did not outperform the word SVM on test (77.38 vs. 78.51 macro-F1). See results/final_metrics.json for the exact values and validation search.


## Additional ToS-100 benchmark (22 December 2026)

See [the independent five-category benchmark](tos100/README.md) with the released ten document folds, 66.09% mean positive-class F1 compared with the 62.60% per-category best envelope from Ruggeri et al. (2022), Table 7. This is a scoped comparison, not a universal SOTA claim. The report is submitted separately; sources and reproducibility material are in `tos100/`. Original UNFAIR-ToS results remain unchanged.
