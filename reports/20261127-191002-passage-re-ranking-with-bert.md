# PASSAGE RE-RANKING WITH BERT
_Generated 2026-11-27 19:10 · model claude-haiku-5-5_

## Overview

The request is the title of Nogueira and Cho's paper, "Passage Re-ranking with BERT." The paper was submitted to arXiv on 13 January 2019 and last revised in April 2020 [1].

## What the paper does

The authors describe how they re-purposed BERT as a passage re-ranker and achieved state-of-the-art results on the MS MARCO passage re-ranking task [2]. Their approach is a simple re-implementation of BERT for query-based passage re-ranking [1].

Within a retrieval pipeline, the approach uses a BERT-based cross-encoder that scores query-passage pairs to improve passage ranking after an initial retrieval stage [3].

## Reported results

- The system is state of the art on the TREC-CAR dataset [1].
- It was the top entry on the MS MARCO passage retrieval leaderboard [1].
- It outperformed the previous state of the art by 27% (relative) in MRR@10 [1].

## Code availability

The authors state that code to reproduce their results is available [1]. A community reimplementation of the approach proposed by Nogueira and Cho is also on GitHub [3].

## Limitations of this evidence

The evidence does not describe the training procedure, input formatting, hyperparameters, or the full set of benchmark numbers beyond the 27% relative MRR@10 gain. Some search snippets in the evidence refer to other papers (such as GripRank and IRAG), so I have not used them to describe this work.

## Sources

1. [https://arxiv.org/abs/1901.04085](https://arxiv.org/abs/1901.04085)
2. [PASSAGE RE-RANKING WITH BERT - arXiv.org](https://arxiv.org/pdf/1901.04085)
3. [GitHub - Ahmedbabiker94/passage-reranking-with-BERT ...](https://github.com/Ahmedbabiker94/passage-reranking-with-BERT)
