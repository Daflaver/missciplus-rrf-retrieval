# Parameter-Free Hybrid Retrieval for MissciPlus (Subtask 1, Open Setting)

Final project for the ODS.ai NLP Course (Autumn 2026).

This repository implements a zero-training **Reciprocal Rank Fusion (RRF)** pipeline for **Subtask 1 (*Finding the Kernel of Truth*, open setting)** of the [MissciPlus](https://github.com/UKPLab/naacl2025-missciplus) benchmark (Glockner et al., NAACL 2025): retrieving the exact passage(s) from a full scientific publication that are misrepresented by a real-world fallacious health claim.

## Method Overview

Instead of tuning continuous fusion weights on a tiny development split ($n = 26$), we combine five complementary ranking signals using parameter-free **Reciprocal Rank Fusion ($k = 20$)**:

1. **BM25Okapi** — lexical matching (regex `[A-Za-z0-9\-]+`, preserving numbers and hyphenated biomedical terms).
2. **BioBERT-ST** — biomedical dense bi-encoder (`pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb`).
3. **BGE-large-en-v1.5** — general-purpose dense retriever (`BAAI/bge-large-en-v1.5`).
4. **BGE-reranker-large (MaxP)** — cross-encoder (`BAAI/bge-reranker-large`) scored over overlapping 2-sentence windows (stride 1, max 10 windows per passage) with max pooling.
5. **Bimodal U-shaped position prior** — captures both the Abstract/Introduction peak ($r \in [0, 0.1]$) and the Results/Discussion peak ($r \in [0.7, 0.9]$) observed on `dev`:
   $$u(d) = \exp(-8\,r(d)) + 0.5 \cdot \exp(-12\,(r(d) - 0.8)^2)$$

No fusion weights are tuned on `test`.

## Results (Official `test`, Open Setting, $n = 75$ / 3,415 Passages)

| Method | P@1 | MRR | HasPos@3 | R@5 |
|---|---:|---:|---:|---:|
| INSTRUCTOR *(best fair published SotA, NAACL 2025 Table 1)* | 0.4800 | 0.6310 | 0.7330 | — |
| Random *(5 seeds mean)* | 0.0827 | 0.2104 | — | 0.2016 |
| Ordered *(publication order)* | 0.3200 | 0.4431 | 0.5067 | 0.4004 |
| BM25Okapi | 0.3333 | 0.4994 | 0.5867 | 0.5796 |
| PubMedBERT-ST | 0.2400 | 0.4421 | 0.5733 | 0.5418 |
| BioBERT-ST | 0.3867 | 0.5349 | 0.6000 | 0.5340 |
| BGE-large-en-v1.5 | 0.3467 | 0.5287 | 0.6133 | 0.6800 |
| BGE-reranker-large *(full passage)* | 0.3867 | 0.5227 | 0.5333 | 0.5644 |
| BGE-reranker-large *(MaxP)* | 0.4133 | 0.5494 | 0.5600 | 0.5978 |
| RRF (BM25 + BioBERT + BGE) | 0.4800 | 0.6180 | 0.6800 | 0.6940 |
| RRF (+ CE\_MaxP) | 0.5067 | 0.6329 | 0.7200 | 0.6873 |
| **RRF (+ CE\_MaxP + U-prior, ours)** | **0.5067** | **0.6482** | **0.7333** | **0.7222** |

*Paired bootstrap (10,000 resamples on `test`):* statistically significant gains over every reproduced single-signal baseline in both **MRR** ($p \le 0.0144$) and **HasPos@3** ($p \le 0.0198$).

> **Note:** The original paper also lists `SPICED-IMS` (0.533 / 0.664 / 0.760) but explicitly warns that it pre-selected passages during annotation; therefore, `INSTRUCTOR` is used as the fair published baseline.

![Baselines, Ablations, and Final RRF](figures/ablation_bar.png)

## Repository Structure

```text
missciplus-rrf-retrieval/
├── README.md
├── requirements.txt
├── notebooks/
│   └── missciplus_retrieval.ipynb   # Full reproducible experiment notebook
├── figures/
│   ├── position_bias.png            # Gold passage position distribution (dev & test)
│   ├── ablation_bar.png             # Baselines, ablations & INSTRUCTOR reference lines
│   └── rank_distribution.png        # Rank shift: BioBERT-ST vs Final RRF
└── results/
    ├── metrics_summary.csv          # Final test metrics table
    └── error_examples.csv           # Qualitative wins and failure cases