# PASSAGE RE-RANKING WITH BERT
_Generated 2026-11-27 18:20 · model claude-haiku-5-5_

# Passage Re-ranking with BERT

## Overview

BERT is a pretrained language model that has been repurposed as a passage re-ranker. Nogueira and Cho describe a simple re-implementation of BERT for query-based passage re-ranking [1]. The paper reports state-of-the-art results on the MS MARCO passage re-ranking task [2].

## Task setup

In this setting, a first-stage ranker such as BM25 retrieves candidate passages for a query, and BERT re-ranks them by relevance to the query [3]. The approach fine-tunes a pretrained BERT as a cross-encoder over concatenated query–passage pairs [4].

## Reported results

- The system was the state of the art on TREC-CAR and the top entry on the MS MARCO passage retrieval leaderboard at the time, outperforming the previous state of the art by 27% (relative) in MRR@10 [1].
- One summary reports MRR on MS MARCO rising from 16.7% to 36.5% with the fine-tuned BERT cross-encoder [4].

## Follow-up work

- Janssen's thesis re-evaluates BERT's passage re-ranking performance on MS MARCO [5].
- Gao, Dai and Callan argue that a popular reranker cannot fully exploit an improved retrieval stage. They propose Localized Contrastive Estimation (LCE) for training rerankers and report that it significantly improves deep two-stage models [6][7].
- Another line of work injects the BM25 score as text to combine BM25 with cross-encoder re-rankers [8]. The available evidence names this idea but does not give its details.

## Limitations of the evidence

The provided sources do not include training hyperparameters, the exact input formatting, or full experimental tables. Several search snippets are truncated or garbled, so the figures above come only from the sentences that are complete.

## Sources

1. [https://arxiv.org/abs/1901.04085](https://arxiv.org/abs/1901.04085)
2. [Passage Re-ranking with BERT - arXiv.org](https://arxiv.org/html/1901.04085)
3. [Re-Ranking BERT; Revisiting Passage Re-Ranking with BERT](https://www.cs.ru.nl/masters-theses/2020/T_Janssen___Re-ranking_BERT_revisiting_passage_re-ranking_with_BERT_on_MS_MACRO.pdf)
4. [BERT Passage Re-ranking - emergentmind.com](https://www.emergentmind.com/topics/passage-re-ranking-with-bert)
5. [Tomjg14/Master_Thesis_MSMARCO_Passage_Reranking_BERT - GitHub](https://github.com/Tomjg14/Master_Thesis_MSMARCO_Passage_Reranking_BERT)
6. [[2101.08751] Rethink Training of BERT Rerankers in Multi ...Rethink Training of BERT Rerankers in Multi-stage Retrieval ...arXiv:2101.08751v1 [cs.IR] 21 Jan 2021IRAG: A BERT-based list-aware architecture for efficient ...Rethink Training of BERT Rerankers in Multi-stage Retrieval ...Rethink Training of BERT Rerankers in Multi-stage Retrieval ...Rethink Training of BERT Rerankers in Multi-stage Retrieval ...](https://arxiv.org/abs/2101.08751)
7. [https://arxiv.org/abs/2101.08751](https://arxiv.org/abs/2101.08751)
8. [[1901.04085] Passage Re-ranking with BERT - arXiv.orgPassage Re-ranking with BERT - arXiv.orgRe-Ranking BERT; Revisiting Passage Re-Ranking with BERTTomjg14/Master_Thesis_MSMARCO_Passage_Reranking_BERT - GitHubBERT Passage Re-ranking - emergentmind.comInjecting the BM25 Score as Text Improves BERT-Based Re-rankersRe-ranking BERT; Revisiting Passage Re-Ranking with BERT on ...](https://arxiv.org/abs/1901.04085)
