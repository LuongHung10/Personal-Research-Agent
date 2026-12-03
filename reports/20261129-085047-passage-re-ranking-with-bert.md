# PASSAGE RE-RANKING WITH BERT
_Generated 2026-11-29 08:50 · model claude-haiku-5-5_

## Overview

The evidence describes BERT used as a second-stage passage re-ranker. The first stage retrieves candidates with a cheap method, and BERT then rescores them [1][2].

## Pipeline

A question-answering pipeline has three stages. A large set of possibly relevant documents (for example, a thousand) is first retrieved with a standard method such as BM25 [1]. In the second stage, each candidate is scored and re-ranked by a more computationally intensive method [1]. The top ten or fifty re-ranked passages then feed an answer-generation module [2].

## Method

- **Input format:** The query is fed as sentence A and the passage as sentence B. The query is truncated to at most 64 tokens, and the passage is truncated so that query, passage, and separator tokens total at most 512 tokens [2].
- **Model:** A BERT-Large model is used as a binary classifier. The [CLS] vector feeds a single-layer neural network that outputs the probability that the passage is relevant [2].
- **Ranking:** Each passage is scored independently, and the final list is ordered by these probabilities [2].
- **Training:** Training starts from a pre-trained BERT model and fine-tunes it with cross-entropy loss over relevant passages and non-relevant passages drawn from the BM25 top-1,000 [3].

## Datasets and training setup

- **MS MARCO:** The training set has about 400M query, relevant-passage, and non-relevant-passage tuples. The dev set has about 6,900 queries, each paired with BM25's top 1,000 passages. Some queries have no relevant passage, and some relevant passages may be missed by BM25 [3].
- **TREC-CAR:** To avoid leaking test data, BERT was pre-trained only on the half of Wikipedia used by the TREC-CAR training set. Fine-tuning used 30M pairs (3M queries × 10 BM25 passages), trained for 400k iterations with batches of 32 pairs, about 40% of the training set [4].

## Results

The BERT-based models surpassed the previous state of the art by a large margin on both tasks, despite using a fraction of the training data [4]. Training with only 100k question-passage pairs (less than 0.3% of MS MARCO training data), BERT-Large was already 1.4 MRR@10 points better than IR-NET [5]. The paper states that the approach became state of the art on TREC-CAR and MS MARCO, and the code is publicly available [5].

## Limitations of the evidence

The provided excerpts do not include the full results table, so exact MRR@10 values for the main comparison are not given here. Evidence [6] is a survey on retrieval-augmented generation, not this paper, and it only lists general metrics (Hit Rate, MRR, NDCG) for retrieval evaluation [6].

## Sources

1. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
2. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
3. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
4. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
5. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
6. 2312.10997v5 _(local document: 2312.10997v5.pdf)_
