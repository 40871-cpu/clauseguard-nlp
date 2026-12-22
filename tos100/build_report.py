from pathlib import Path
import json, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path('source_memnet/local_database')
df=pd.read_csv(root/'ToS_100/dataset.csv')
r=pd.read_csv('metrics_by_fold.csv')
a=json.load(open('audit.json'))
s=pd.read_csv('summary.csv')
cats=['A','CH','CR','LTD','TER']
names={'word_lr':'Word TF-IDF + LR','word_char_svm':'Word/char SVM','nb_svm':'NB-weighted SVM','semantic_svm':'MiniLM SVM','guideline_hybrid':'ClauseGuard (proposed)'}
p=s.pivot(index='method',columns='category',values='f1')[cats]
pub=a['published_table7']; upper=np.array(a['published_per_class_best'])
ours=p.loc['guideline_hybrid'].to_numpy()
foldmeans=r[r.method=='guideline_hybrid'].groupby('fold').f1.mean().to_numpy()
rng=np.random.default_rng(42); ci=np.quantile(rng.choice(foldmeans,(10000,10),replace=True).mean(1),[.025,.975])
def row(name,v,bold=False):
    x=[name]+[f'{z*100:.2f}' for z in v]+[f'{np.mean(v)*100:.2f}']
    if bold:x=[r'\textbf{'+z+'}' for z in x]
    return ' & '.join(x)+r' \\'
rows='\n'.join(row(k,np.array(v)) for k,v in pub.items())+'\n'+row('Published classwise maximum',upper)+'\n'+r'\midrule'+'\n'+'\n'.join(row(names[k],p.loc[k],k=='guideline_hybrid') for k in names)
# Bar chart deliberately starts at zero.
fig,ax=plt.subplots(figsize=(7.2,3.0))
x=np.arange(5); ax.bar(x-.18,upper*100,.36,label='2022 classwise best',color='#a3afbc')
ax.bar(x+.18,ours*100,.36,label='ClauseGuard',color='#147D84')
ax.set_xticks(x,cats);ax.set_ylabel('Positive-class F1 (%)');ax.set_ylim(0,85);ax.legend(loc='upper left',frameon=False)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig('comparison.png',dpi=180);plt.close(fig)
esc=lambda t:str(t).replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('$',r'\$').replace('#',r'\#').replace('_',r'\_').replace('{',r'\{').replace('}',r'\}').replace('^',r'\^{}').replace('~',r'\~{}')
pred=pd.read_csv('predictions.csv'); err=pred[(pred.method=='guideline_hybrid')&(pred.label!=pred.prediction)]
errs=[]
for cat in ['A','CR','LTD']:
    q=err[(err.category==cat)&(err.label==1)].sort_values('row').iloc[0]
    text=df.text.iloc[int(q.row)]
    words=text.split(); excerpt=' '.join(words[:32])+(' ...' if len(words)>32 else '')
    errs.append(f'{cat} (row {int(q.row)}): '+esc(excerpt))
errorlines='\n'.join(r'\item '+x for x in errs)
foldrows='\n'.join(f"{f.replace('_',' ')} & {v*100:.2f} "+r'\\' for f,v in zip(sorted(r.fold.unique()),foldmeans))
seen=sum(f['test_rows_exact_text_seen_in_train'] for f in a['folds'])
template=r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=25mm]{geometry}
\usepackage{amsmath,booktabs,graphicx,url}
\usepackage[OT1]{fontenc}
\usepackage[hidelinks]{hyperref}
\title{ClauseGuard: Guideline-Aware Detection of Potentially Unfair Contract Clauses}
\author{Dilnaz Umarova \and Jalil Kurbanov}
\date{Natural Language Processing \& LLMs, Autumn 2026\\ International Information Technology University\\ 22 December 2026}
\renewcommand{\labelitemi}{$\bullet$}
\begin{document}
\maketitle
\begin{abstract}
Online terms of service are lengthy, imbalanced text classification problems. We propose a guideline-aware classifier combining word and character TF-IDF, frozen MiniLM sentence embeddings and similarity to expert-written legal rationales. We evaluate five classifiers on the public ToS-100 dataset using the original ten document-level test folds and disjoint internal validation documents. The proposed model obtains \textbf{66.09\% mean positive-class F1}, exceeding the 62.60\% classwise-best value reconstructed from the five published methods in Ruggeri et al. (2022, Table 7). All five category scores improve over that table. This is a scoped comparison on the released dataset and folds; it is not a claim of universal state of the art, nor a claim on the distinct UNFAIR-ToS split. Source code, metrics, predictions and audit: \url{https://github.com/40871-cpu/clauseguard-nlp/tree/main/tos100}.
\end{abstract}
\section{Introduction}
Terms of service determine the rights of users and service providers. Large contracts make manual screening difficult, and potentially unfair clauses are rare. The goal is to flag clauses deserving expert review, not to make a legal determination. Each input is a clause and the output is five independent binary labels: arbitration, unilateral change, content removal, liability limitation and unilateral termination. More than one class may apply.
\paragraph{Research question.} Can a lightweight classifier that integrates lexical evidence, semantic sentence representations, and published expert guidelines improve positive-class F1 on the original ToS-100 evaluation folds? A secondary question is whether expert-rationale similarity adds useful information beyond conventional TF-IDF. We compare five systems and publish every fold, including negative results.
\paragraph{Team.} Dilnaz Umarova and Jalil Kurbanov are the project team. Open-source datasets and pretrained models are credited. AI assistance was used for code development, experiment execution, and preparation of the report. The reported metrics are computed from actual predictions, not generated estimates.
\section{Related Work}
\textbf{CLAUDETTE.} Lippi et al. (2019) introduced an automated detector using annotated terms of service from 50 online platforms. Their work established the unfair-clause classification problem and classical SVM baselines. The original eight-category corpus and its later LexGLUE split differ from the five categories and ten folds used here. We retain lexical SVM as an important control rather than comparing incompatible headline scores.
\par\smallskip
\textbf{Memory-augmented networks.} Ruggeri et al. (2022) expanded the resource to 100 documents and incorporated expert rationales in memory-augmented models. Table 7 reports binary unfair-class F1 averaged over ten folds, with SVM, CNN, LSTM and weakly/strongly supervised MANN models. This is our directly relevant published reference. Our method does not train a memory network or consume clause-specific rationale annotations. It uses fixed guideline text and similarities as input features.
\par\smallskip
\textbf{Guideline-centered annotation.} Ruggeri et al. (2026) report guideline-based methods on ToS-100 and EDOS. Their experiments use repeated 80/10/10 splits and binary macro-F1, unlike the positive-class F1 averaged over the released 2022 test folds. Their Table 2 reports best binary macro-F1 scores of 80.14, 90.23, 79.02, 80.39 and 86.86 for A, CH, CR, LTD and TER, respectively. These are important recent results, but a direct numerical claim of superiority would be invalid.
\par\smallskip
\textbf{Semantic representations.} MiniLM (Wang et al., 2020) distills a compact transformer. We use the public all-MiniLM-L6-v2 sentence encoder, frozen, to complement lexical matching. Related legal language models and LexGLUE (Chalkidis et al., 2022) motivate the broader ClauseGuard project; UNFAIR-ToS reports eight labels and different aggregation. We do not transfer results from that test to ToS-100.
\section{Model Description}
The proposed feature vector for clause $x$ concatenates three components:
\[
 h(x) = [\,\mathrm{norm}(w(x)\oplus c(x)),\ e(x),\ 0.4\,\mathrm{scale}(r(x))/\sqrt{234}\,].
\]
Here $w$ is word unigram/bigram TF-IDF, $c$ is character boundary 3--5-gram TF-IDF, $e$ is a 384-dimensional normalized MiniLM embedding, and $r$ contains three similarity scores per each of 78 written legal rationales: word and character cosine similarities and cosine similarity in embedding space. The two TF-IDF vocabularies and the standardization of rationale features are fitted on inner training data only. All rationale texts come from the published knowledge base; no clause-specific target rationale IDs enter the feature vector. The frozen encoder uses no fold labels.
\[
 \hat y_k=\mathbf{1}\{\beta_k^\top h(x)+b_k\ge t_k\},\qquad k\in\{A,CH,CR,LTD,TER\}.
\]
A separate linear SVM learns each category. We select $C$, class weighting and threshold $t_k$ on inner validation positive-class F1. There is no fitting on outer test labels.
\section{Dataset}
The released repository \texttt{Memnet\_ToS} provides the ToS-100 CSV, expert knowledge base and original ten-fold document splits. We use commit \texttt{21dce3c609067e32a89f71d6a99fb6d69ae7670c}. The actual CSV has 20,417 clauses from 100 distinct providers with binary annotations. The original paper describes 21,063 clauses, so we explicitly refer to the released CSV, also documented by Ruggeri et al. (2026) on Zenodo. We do not infer or reconstruct missing rows.
\begin{table}[h]
\centering
\begin{tabular}{llrr}\toprule
Label & Description & Positive & Share (\%)\\\midrule
A & Arbitration & 106 & 0.52\\
CH & Unilateral change & 344 & 1.68\\
CR & Content removal & 216 & 1.06\\
LTD & Limitation of liability & 626 & 3.07\\
TER & Unilateral termination & 420 & 2.06\\\bottomrule
\end{tabular}
\caption{Class supports computed from the released CSV. The remaining 18,843 clauses (92.29\%) have none of the five labels. A clause may carry multiple labels.}
\end{table}
\paragraph{Splitting.} Each outer fold holds out 10 documents (90 remaining). An inner group-shuffle split selects 72 training and 18 validation documents, using seeds 610--619 and minimum positive support constraints on inner train/validation only. The document sets are disjoint and all 100 documents appear in exactly one outer test fold. The original authors report an 80/20 training-validation split of the remaining data; our inner grouping is stricter and may differ in exact validation membership. Same text can recur in different contracts: AUDITSEEN outer-test clause instances have exact text matches in the corresponding inner training data. We retain the original test folds rather than removing test examples. No claim of perfect text-level novelty is made.
\section{Experiments}
\subsection{Metrics and setup}
We follow the original paper's evaluation configuration: for each fold and category, $F_1=2PR/(P+R)$ for the positive class (zero when undefined). We average over ten folds, then equally over five categories. This is distinct from averaging the positive and negative class F1 values, which we also save separately. All 250 model-category-fold metrics are independently recomputed from stored predictions. The five systems use the same outer test and inner validation groups.
\subsection{Baseline and competing approaches}
\begin{itemize}
\item Word TF-IDF plus logistic regression (LR).
\item Word/character TF-IDF plus linear SVM.
\item NB-weighted SVM: word/character features are multiplied by the magnitude of the class-specific smoothed log-count ratio computed on training only, plus 0.05.
\item Semantic SVM: only frozen MiniLM embeddings, 384 dimensions.
\item ClauseGuard: lexical plus semantic plus guideline similarity features.
\end{itemize}
Word n-grams use a maximum of 100,000 features; character n-grams 120,000; minimum document frequency 2 and sublinear term frequencies. For each classifier-category, $C\in\{0.3,1,3\}$ and class weighting balanced/none are selected by validation F1, together with the threshold derived from the validation precision-recall curve. Ties use the first enumerated candidate. MiniLM is encoded with 128-token truncation and masked mean pooling using ONNX CPU inference. SVM seed is 42. Several Liblinear fits reached the iteration limit; all selected predictions and their metrics are published, and this is noted as a reproducibility limitation.
\section{Results}
\begin{table}[ht]
\centering\small
\setlength{\tabcolsep}{4.3pt}
\begin{tabular}{lrrrrrr}\toprule
Model & A & CH & CR & LTD & TER & Mean\\\midrule
TABLE_ROWS
\bottomrule
\end{tabular}
\caption{Positive-class F1 (\%), mean across the ten original test folds. Published values are from Ruggeri et al. (2022), Table 7, and rounded to the precision of that table. The classwise maximum is an upper envelope, not a single published model. Our figures are actual out-of-fold measurements.}
\end{table}
The proposed guideline-aware model reaches 66.09\%, 3.49 percentage points above the per-category upper envelope (62.60\%). It exceeds the corresponding best 2022 figure for all five categories. Relative to our strongest lexical SVM, the average increase is 0.67 percentage points; the hybrid is not better for every category compared with our own lexical baselines. This is evidence of a modest additional contribution rather than proof of a large causal effect of rationales. The descriptive bootstrap interval over the ten fold means is CI_RANGE; no significance test against the published aggregates is possible without their paired predictions.
\begin{figure}[ht]
\centering\includegraphics[width=.95\linewidth]{comparison.png}
\caption{Proposed model versus the best published score for each category in Table 7.}
\end{figure}
\subsection{Error analysis}
Arbitration has only 106 positives and the smallest F1 (54.01\%). Its triggers can be implicit or split between neighbouring clauses, and generic dispute language may not imply mandatory arbitration. The following excerpts are real false negatives under the proposed model; indices refer to the released CSV row order:
\begin{itemize}
ERROR_LINES
\end{itemize}
These examples are evidence of remaining errors, not a legal adjudication. The model is sentence-level and never establishes whether a provision is enforceable in a particular jurisdiction.
\section{Conclusion}
ClauseGuard combines sparse lexical evidence, a frozen transformer and published guideline similarity. On the released ToS-100 corpus using the original 10 outer folds, this implementation improves every category over the 2022 Table 7 upper envelope. That is the limited benchmark claim. We make no global SOTA claim because newer work uses different evaluation protocols and the public CSV differs in count from the paper. This is a separate benchmark from the original eight-class UNFAIR-ToS experiment. Future work should reproduce newer splits, test across time/providers and validate explanations with domain experts.
\paragraph{Reproducibility.} The repository contains scripts, requirements, the 250 per-fold metrics, compact out-of-fold predictions, source hashes, and the audit. The original data and encoder are downloaded from their publishers; no raw contract corpus is repackaged. The code is reproducible with the instructions in \texttt{tos100/README.md}.
\section*{References}
\begin{enumerate}
\item Lippi, M., Palka, P., Contissa, G., Lagioia, F., Micklitz, H.-W., Sartor, G., and Torroni, P. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service. \emph{Artificial Intelligence and Law} 27, 117--139. \url{https://doi.org/10.1007/s10506-019-09243-2}.
\item Ruggeri, F., Lagioia, F., Lippi, M., and Torroni, P. (2022). Detecting and explaining unfairness in consumer contracts through memory networks. \emph{Artificial Intelligence and Law} 30, 59--92. \url{https://doi.org/10.1007/s10506-021-09288-2}.
\item Ruggeri, F., Misino, E., Muti, A., Korre, K., Torroni, P., and Barron-Cedeno, A. (2026). Let Guidelines Guide You: A Prescriptive Guideline-Centered Data Annotation Methodology. \emph{TACL} 14, 2337--2356. \url{https://doi.org/10.1162/tacl.a.804}.
\item Ruggeri, F., Grundler, G., Torroni, P. (2026). ToS-100: Unfair Clause Detection in Terms of Service, course dataset. Zenodo. \url{https://zenodo.org/records/22691656}.
\item Chalkidis, I. et al. (2022). LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. ACL. \url{https://arxiv.org/abs/2110.00976}.
\item Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., Zhou, M. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS. \url{https://arxiv.org/abs/2002.10957}. Encoder: \url{https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2}.
\end{enumerate}
\end{document}
'''
template=template.replace('TABLE_ROWS',rows).replace('ERROR_LINES',errorlines).replace('AUDITSEEN',str(seen)).replace('CI_RANGE',f'[{ci[0]*100:.2f}, {ci[1]*100:.2f}]\\%')
Path('report.tex').write_text(template)
print('CI',ci,'seen',seen)
