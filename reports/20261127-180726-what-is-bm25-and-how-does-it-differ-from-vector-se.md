# What is BM25 and how does it differ from vector search
_Generated 2026-11-27 18:07 · model claude-haiku-5-5_

## What BM25 is

BM25 is a relevance-ranking function that scores a document by combining term frequency (TF), inverse document frequency (IDF), and document length normalization [1]. Without its parameters, the formula would either over-reward repeated terms or unfairly penalize longer documents [1].

## Key parameters

- **k1** controls how quickly term frequency saturates [2][3].
- **b** is a free variable that controls the degree of document length normalization, from 0 (no normalization) to 1 (full scaling by average length) [4][5]. It is typically set around 0.75 [5].
- Elasticsearch applies length normalization as a multiplier of the form 1 - b + b * (fieldLength / avgFieldLength) on the term frequency component [2].
- BM25+ adds term frequency saturation and document length normalization to classic BM25 [6].

## How it differs from vector search

The evidence provided does not describe vector search, so I can't give a sourced comparison. The only comparative point the evidence supports is that BM25 scores based on term frequency, IDF, and length normalization [1]. Its details about how vector search represents or ranks documents, and how the two differ in practice, would need additional sources.

## Sources

1. [BM25 formula: k1 and b parameters | Hybrid Search Advanced ...](https://theneuralbase.com/hybrid-search/learn/advanced/bm25-formula-k1-and-b-parameters/)
2. [Practical BM25 - Part 3: Considerations for Picking b and k1 ...BM25 Parameters - Vajra BM25 - aiexplorations.github.ioWhat is BM25 (Best Matching 25) Algorithm - GeeksforGeeksDocument Length Normalization: Definition & Formula](https://www.elastic.co/blog/practical-bm25-part-3-considerations-for-picking-b-and-k1-in-elasticsearch)
3. [BM25 Parameters - Vajra BM25 - aiexplorations.github.io](https://aiexplorations.github.io/vajra_bm25/guide/parameters/)
4. [What is the b Parameter in BM25? | Glossary | Inference Systems](https://inferensys.com/glossary/semantic-search-and-entity-recognition/bm25-algorithm/b-parameter)
5. [https://inferensys.com/glossary/semantic-search-and-entity-recognition/bm25-algorithm/b-parameter](https://inferensys.com/glossary/semantic-search-and-entity-recognition/bm25-algorithm/b-parameter)
6. [Deep Dive into BM25+: Tuning Parameters for Large‑Scale ...](https://martinuke0.github.io/posts/2026-10-01-deep-dive-into-bm25-tuning-parameters-for-largescale-enterprise-search/)

## Notes

- The evidence may be incomplete: The evidence covers only BM25's b and k1 parameters and a general statement that BM25 combines TF, IDF, and length normalization. It does not explain the BM25 formula or IDF itself, BM25's strengths and limitations, or anything about vector search: dense embeddings, similarity metrics such as cosine or dot product, or how semantic matching differs from lexical matching. It also lacks guidance on when to choose each method and on hybrid approaches such as reciprocal rank fusion..
