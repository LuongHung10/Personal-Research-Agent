# what is Retrieval in open-domain QA
_Generated 2026-11-29 08:54 · model claude-haiku-5-5_

## Retrieval in open-domain QA

Open-domain question answering answers factoid questions using a large collection of documents [1]. Retrieval is the first stage of the common two-stage design: a context retriever first selects a small subset of passages that may contain the answer, and then a machine reader examines those passages to identify the answer [1][2].

**Why it is needed:** The corpus can range from millions of documents (e.g., Wikipedia) to billions (e.g., the Web), so an efficient retriever is required to narrow it down before the reader is applied [2]. The evidence also notes that a large performance drop is often observed in practice when reading-comprehension models are applied without good retrieval, which motivates improving the retrieval step [1].

**Formal definition:** A retriever takes a question q and a corpus C and returns a much smaller filtered set of texts C_F ⊂ C, where |C_F| = k ≪ |C| [2].

**Evaluation:** For a fixed k, a retriever is typically measured by top-k retrieval accuracy, the fraction of questions for which the retrieved set contains a span that answers the question [2].

**Methods:** Traditional sparse vector space models such as TF-IDF and BM25 have been the de facto retrieval methods [3]. Dense retrieval instead represents passages as low-dimensional continuous vectors. For example, Dense Passage Retriever (DPR) indexes all passages so that the top-k relevant passages can be retrieved efficiently at run time [4]. The two approaches differ qualitatively: BM25 is sensitive to highly selective keywords and phrases but does not capture lexical variation or semantic relationships well, whereas DPR excels at semantic representation but may lack capacity for rare salient phrases [5].

## Sources

1. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
2. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
3. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
4. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
5. 2004.04906v3 _(local document: 2004.04906v3.pdf)_
