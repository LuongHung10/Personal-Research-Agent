# PASSAGE RE-RANKING WITH BERT
_Generated 2026-11-28 01:28 · model claude-haiku-5-5_

# Passage Re-ranking with BERT

## Overview

The approach re-purposes BERT as a passage re-ranker in a question-answering pipeline. A standard retriever such as BM25 first pulls a large set of candidate documents, for example a thousand, and a more computationally intensive re-ranker then scores them [1][2]. The paper's authors are Rodrigo Nogueira and Kyunghyun Cho [3]. They report state-of-the-art results on the MS MARCO passage re-ranking task [1].

## Method

- **Input format:** The query is fed as sentence A and the passage text as sentence B. The query is truncated to at most 64 tokens, and the passage is truncated so that query, passage, and separator tokens total at most 512 tokens [2].
- **Model:** A BERT-Large model is used as a binary classifier. The [CLS] vector feeds a single-layer neural network that outputs the probability that the passage is relevant [2].
- **Ranking:** Each passage is scored independently, and the final list is ranked by these probabilities [2][4].
- **Training objective:** The model starts from pre-trained BERT and is fine-tuned with cross-entropy loss over relevant passages and non-relevant passages drawn from the top-1,000 BM25 results [4].

## Datasets and Training

- **MS MARCO:** The training set has about 400M query, relevant-passage, and non-relevant-passage tuples. The development set has about 6,900 queries, each paired with the top 1,000 BM25 passages. Some queries have no relevant passage, and some relevant passages may be missed by BM25 [4].
- **TREC-CAR:** To avoid leaking test data, BERT was pre-trained only on the half of Wikipedia used by the TREC-CAR training set. Fine-tuning pairs came from the top ten BM25 passages per query, giving 30M pairs. Training ran for 400k iterations at batch size 32, which is only 40% of the training set [5][6].

## Results

On MS MARCO, BERT-Large reached 36.5 MRR@10 on the dev set and 35.8 on the eval set, compared with 28.1 for the previous state of the art, IRNet [5]. On TREC-CAR, BERT-Large reached 33.5 MAP [5]. Despite using a fraction of the training data, the BERT models surpassed previous state-of-the-art models by a large margin on both tasks [6].

The paper also found that few training examples are needed. A BERT-Large model trained on 100k question-passage pairs, less than 0.3% of the MS MARCO training data, was already 1.4 MRR@10 points better than IRNet [7]. Training longer gave no further dev-set gains [6].

## Limitations of the Evidence

The provided passages do not describe the full implementation details, hyperparameters for MS MARCO, or error analysis. The evidence also includes unrelated material on retrieval-augmented generation [8][9] and a survey of related BERT-based span and passage selection [10], which I have not used for the core claims above.

## Sources

1. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
2. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
3. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
4. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
5. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
6. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
7. 1901.04085v5 _(local document: 1901.04085v5.pdf)_
8. 2312.10997v5 _(local document: 2312.10997v5.pdf)_
9. 2312.10997v5 _(local document: 2312.10997v5.pdf)_
10. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
