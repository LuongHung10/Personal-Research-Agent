# what is Retrieval in open-domain QA
_Generated 2026-11-29 09:01 · model claude-haiku-5-5_

Retrieval in open-domain QA is the step that selects a small set of relevant text passages from a very large corpus, so that a reader can then extract the answer from them [1].

## Role in the pipeline

- Open-domain QA answers factoid questions using a large document collection [1].
- It is usually a two-stage framework: (1) a retriever selects a small subset of passages, some of which may contain the answer, and (2) a machine reader examines those passages and identifies the answer [1].
- Corpora can range from millions of documents (e.g., Wikipedia) to billions (e.g., the Web), so an efficient retriever is required [1].

## Formal definition

- A retriever takes a question q and a corpus C and returns a much smaller filtered set of texts CF ⊂ C, where |CF| = k ≪ |C| [1].
- The value k is usually small, such as 20–100 [1].
- Retrievers are typically evaluated by top-k retrieval accuracy: the fraction of questions for which the retrieved set contains a span that answers the question [1].

## Traditional vs. dense retrieval

- **Sparse methods:** TF-IDF or BM25 are the usual approach. They match keywords efficiently with an inverted index and represent texts as high-dimensional sparse vectors [1].
- **Dense methods:** Dense retrieval encodes questions and passages as low-dimensional, continuous vectors. It can match paraphrases, so "bad guy" can match "villain" [1].
- **Efficiency:** Dense vectors can be searched with maximum inner product search (MIPS) algorithms [1].

## Performance example

- In the DPR paper, the dense retriever outperformed a strong Lucene-BM25 system by 9%–19% absolute in top-20 passage retrieval accuracy across a range of open-domain QA datasets [1].

## Sources

1. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
