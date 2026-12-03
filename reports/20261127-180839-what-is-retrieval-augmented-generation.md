# What is Retrieval-Augmented Generation
_Generated 2026-11-27 18:08 · model claude-haiku-5-5_

## Definition

Retrieval-augmented generation (RAG) enhances large language models (LLMs) by adding an information-retrieval mechanism that lets the model access and use data beyond its original training set [1]. In Microsoft's description, it is a pattern that combines search with LLMs so that responses are grounded in your data [2].

## Why it is used

RAG addresses limitations of knowledge stored in a model's parameters, such as factual inconsistency and inflexibility across domains [3]. It is also meant to mitigate hallucinations and outdated knowledge in parametric models [4].

## How it works

A typical RAG application has several stages [5]:

- **Data pipeline:** documents, tables, or other data are pre-processed and indexed for fast, accurate retrieval [5].
- **RAG chain (retrieval, augmentation, generation):** the system interprets the user's question, retrieves supporting data, augments the prompt with that data, and then generates the answer [5].

## Challenges

Adding retrieval introduces new challenges in retrieval quality, grounding fidelity, pipeline efficiency, and robustness against noisy or adversarial inputs [3]. Wikipedia's article also lists RAG poisoning as a challenge [6].

## Sources

1. [Retrieval-augmented generation - Wikipedia](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)
2. [Retrieval augmented generation (RAG) and indexes](https://learn.microsoft.com/en-us/azure/foundry/concepts/retrieval-augmented-generation)
3. [Retrieval-Augmented Generation: A Comprehensive Survey of ...](https://arxiv.org/html/2506.00054v1)
4. [A Systematic Review of Key Retrieval-Augmented Generation ...](https://arxiv.org/html/2507.18910v1)
5. [Retrieval-augmented generation for generative artificial ...RAG (Retrieval Augmented Generation) on - DatabricksRetrieval-augmented generation - WikipediaRetrieval-Augmented Generation (RAG) Explained: How AI ...](https://www.nature.com/articles/s44401-024-00004-1)
6. [https://en.wikipedia.org/wiki/Retrieval-augmented_generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)
