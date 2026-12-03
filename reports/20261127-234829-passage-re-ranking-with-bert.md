# PASSAGE RE-RANKING WITH BERT
_Generated 2026-11-27 23:48 · model claude-haiku-5-5_

# Passage Re-ranking with BERT

## Overview
The paper by Rodrigo Nogueira and Kyunghyun Cho was submitted to arXiv on 13 January 2019 [1]. It describes a simple re-implementation of BERT for query-based passage re-ranking [1], showing how BERT can be re-purposed as a passage re-ranker [2].

## Approach
- **Cross-encoder:** Fine-tuning a pre-trained BERT as a cross-encoder over concatenated query–passage pairs yields significant ranking gains [3].
- **Two-stage setup:** Candidate passages are first retrieved by a baseline ranker, BM25, and the task is then to re-rank them by relevance to the query [4].

## Results
- The system was state of the art on the TREC-CAR dataset and the top entry on the MS MARCO passage retrieval leaderboard, outperforming the previous state of the art by 27% (relative) in MRR@10 [1].
- On MS MARCO, one summary reports MRR rising from 16.7% to 36.5% [3].

## Dataset context
MS MARCO contains only a few relevant passages per query, mostly just one [5]. Later work, including a 2020 Radboud master's thesis, re-evaluated BERT re-ranking on MS MARCO [4][5].

## Limitations of this evidence
The provided evidence does not give details on architecture hyperparameters, training procedure, or full result tables. The MRR figure of 36.5% comes from a secondary summary [3], not the paper itself. The paper's code is publicly available at the link given in the arXiv abstract [1].

## Sources

1. [https://arxiv.org/abs/1901.04085](https://arxiv.org/abs/1901.04085)
2. [Passage Re-ranking with BERT - arXiv.org](https://arxiv.org/html/1901.04085)
3. [BERT Passage Re-ranking - emergentmind.com](https://www.emergentmind.com/topics/passage-re-ranking-with-bert)
4. [Re-Ranking BERT; Revisiting Passage Re-Ranking with BERT](https://www.cs.ru.nl/masters-theses/2020/T_Janssen___Re-ranking_BERT_revisiting_passage_re-ranking_with_BERT_on_MS_MACRO.pdf)
5. [Tomjg14/Master_Thesis_MSMARCO_Passage_Reranking_BERT - GitHub](https://github.com/Tomjg14/Master_Thesis_MSMARCO_Passage_Reranking_BERT)

## Notes

- The evidence may be incomplete: The evidence covers the paper's headline results (MS MARCO and TREC-CAR state of the art, MRR@10 gains) but not the two sub-questions. Nothing describes the training objective (the pairwise softmax cross-entropy loss over positive and negative passages) or reports nDCG. Nothing quantifies the latency or compute cost of running a BERT cross-encoder over top-k candidates, or discusses how k trades off against cost in two-stage retrieval..
