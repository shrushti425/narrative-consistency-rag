# ClaimTrace: Claim-Level Narrative Consistency Verification Against Source Texts

A retrieval-based system that checks whether a narrative is consistent with an original source text by decomposing it into individual claims and testing each claim against retrieved evidence.

---

## Table of Contents

1. [Overview](#overview)
2. [Motivation](#motivation)
3. [Problem Statement](#problem-statement)
4. [Key Features](#key-features)
5. [Method](#method)
6. [Tech Stack](#tech-stack)
7. [Repository Structure](#repository-structure)
8. [Installation and Usage](#installation-and-usage)
9. [Configuration](#configuration)
10. [Evaluation](#evaluation)
11. [Limitations](#limitations)
12. [Future Work](#future-work)

---

## Overview

ClaimTrace takes a long source text (for example, a book) and a narrative about it, and returns a binary verdict: consistent or inconsistent. Instead of scoring the narrative as a whole, the system splits it into sentence-level claims, retrieves the most relevant passages from the source for each claim, and scores how well each claim is supported. A narrative is labelled consistent only if every claim is supported.

The repository provides two pipelines: a FAISS-based batch inference pipeline for running over a dataset, and a demonstration pipeline that prints the evidence behind each decision.

## Motivation

Generated and user-written narratives about long texts tend to drift from the source: characters acquire details they never had, events are reordered, and facts are added that the text does not support. Checking this by reading is slow, and scoring a whole narrative with a single similarity value hides which part is wrong.

This project explores whether claim-level retrieval can make that check both automatic and interpretable, so that a verdict can be traced to a specific claim and a specific passage of the source.

<!-- Add one or two sentences here on your personal reason for choosing this problem, for example the course, competition, or research question that led to it. -->

## Problem Statement

Given a source text and a narrative, decide whether the narrative is consistent with the source, and explain the decision.

The difficulty is that a narrative can be mostly accurate and still contain one unsupported statement. A whole-document similarity score averages this away. ClaimTrace instead applies a strict rule: the verdict is determined by the weakest claim.

## Key Features

- **Claim-level verification:** each sentence of the narrative is evaluated independently
- **Evidence retrieval:** top-K source passages are retrieved per claim using a FAISS index
- **Strict decision rule:** one claim below the similarity threshold marks the whole narrative inconsistent
- **Traceable output:** each verdict includes a rationale with the similarity score
- **Batch inference:** processes an entire test file and writes structured results to CSV
- **Index caching:** each source text is embedded and indexed once and reused across samples
- **Evidence-printing demo:** a second pipeline prints the retrieved evidence for each claim

## Method

```
Narrative -> claims -> embeddings -> retrieval -> similarity scoring -> verdict
```

1. **Data loading.** Source texts are read from `data/books/<book_name>.txt` and test samples from `data/test.csv`.
2. **Chunking.** Each source text is split into overlapping chunks (default: 500 characters, 100 overlap).
3. **Embedding and indexing.** Chunks are encoded with `all-MiniLM-L6-v2` and stored in a FAISS index using cosine similarity.
4. **Claim extraction.** The narrative is split into sentences; each sentence is treated as one claim.
5. **Retrieval and scoring.** For each claim, the top-K chunks are retrieved and the highest similarity score is kept as that claim's support score.
6. **Decision rule.** If any claim's support score is below the threshold (default 0.55), the narrative is labelled 0 (inconsistent); otherwise it is labelled 1 (consistent).
7. **Output.** Results are written to `results.csv` with a `label` column (0 or 1) and a `rationale` column containing the explanation and similarity score.

### Inference Pipelines

| Pipeline | File | Purpose |
|---|---|---|
| FAISS-based (primary) | `src/run_inference.py` | Batch inference over a dataset using similarity scoring only |
| Pathway-based (demo) | `src/main.py` | Retrieval with a claim classification step (`classify_claim`) and printed evidence for interpretability |

## Tech Stack

| Component | Tool |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector search | FAISS |
| Retrieval index (demo pipeline) | Pathway |
| Data handling | CSV input and output |

## Repository Structure

```
.
├── data/
│   ├── books/<book_name>.txt   # Source texts
│   └── test.csv                # Narratives to evaluate
├── src/
│   ├── main.py                 # Demo pipeline with claim reasoning and evidence output
│   ├── run_inference.py        # Batch inference pipeline (FAISS)
│   ├── pathway_store.py        # Retrieval index builder (Pathway variant)
│   └── config.py               # Configuration
└── results.csv                 # Output, generated by run_inference.py
```

## Installation and Usage

```bash
git clone https://github.com/shrushti425/<repo-name>.git
cd <repo-name>

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place source texts in `data/books/` and the evaluation file at `data/test.csv`, then run:

```bash
# Batch inference; writes results.csv
python src/run_inference.py

# Demo with evidence for each claim
python src/main.py
```

## Configuration

Retrieval and decision parameters are set at the top of `src/run_inference.py`:

```python
TOP_K = 5            # passages retrieved per claim
SIM_THRESHOLD = 0.55 # minimum support score for a claim to count as supported
```

Chunk size (500) and overlap (100) are also defined in the same pipeline.

## Evaluation

### Methodology

| Item | Description |
|---|---|
| Dataset | `<number>` labelled narratives over `<number>` source texts |
| Metrics | Accuracy, precision, recall, and F1 for the inconsistent class |
| Baseline | Whole-narrative similarity score with the same embedding model and threshold |
| Sensitivity | Effect of `SIM_THRESHOLD`, `TOP_K`, and chunk size on F1 |

### Results

| Method | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Whole-narrative similarity (baseline) | `<measured>` | `<measured>` | `<measured>` | `<measured>` |
| ClaimTrace (claim-level, min-score rule) | `<measured>` | `<measured>` | `<measured>` | `<measured>` |

| SIM_THRESHOLD | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 |
|---|---|---|---|---|---|
| F1 | `<measured>` | `<measured>` | `<measured>` | `<measured>` | `<measured>` |

## Limitations

- **Similarity is not entailment.** A claim can be semantically close to a passage and still contradict it. The primary pipeline has no contradiction detection, so negated or altered facts may pass.
- **Sentence-level claims.** Splitting on sentences can separate a claim from the context it depends on, such as pronouns, and can bundle several facts into one claim.
- **Top score only.** Only the highest-scoring retrieved passage is used; supporting evidence spread across several passages is not combined.
- **Fixed threshold.** One global threshold is used and has not been calibrated per source text.
- **Limited reasoning in batch mode.** The reasoning step (`classify_claim`) is available only in the demo pipeline.

## Future Work

- Add a natural language inference model to detect contradiction as well as support
- Extract claims with a resolver that handles pronouns and compound sentences
- Aggregate evidence across several retrieved passages
- Calibrate the threshold on a validation set
- Report the evaluation above with an error analysis of failure cases

## ✨ Author

Shrushti  
https://github.com/shrushti425
