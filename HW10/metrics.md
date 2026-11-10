# Improving RAG with Reranking, Chunking, and Conversational Memory

## Dataset and setup

- Dataset: `ccdv/arxiv-summarization`
- Configuration: `document`
- Split: first 100 documents from the training split
- Text field: `article`
- Random seed: `744`
- Runtime: CUDA GPU
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Reranking model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Vector database: ChromaDB with persistent storage

## Chunking strategies

Two chunking approaches were implemented and indexed separately.

| Strategy | Settings | Number of chunks | Average words | Minimum words | Maximum words |
|---|---|---:|---:|---:|---:|
| Fixed-size overlapping | 150 words, 30-word overlap | 5,453 | 148.95 | 32 | 150 |
| Sentence-based overlapping | 5 sentences, 1-sentence overlap | 6,962 | 116.64 | 8 | 1,960 |

The fixed-size approach produced more uniform chunk lengths. The sentence-based approach preserved sentence boundaries, but some chunks were much longer because individual sentences in the source articles were very long.

## Retrieval evaluation

Five topic-specific queries were evaluated. Relevance was manually defined using one relevant original document ID for each query. Retrieval used up to 20 vector-search candidates, returned at most five different original documents, and used one chunk per original document to avoid allowing a long document to occupy every result position.

### Overall results

| System | Precision@5 | Recall@5 | MRR |
|---|---:|---:|---:|
| Fixed-size chunks without reranking | 0.43 | 1.00 | 1.00 |
| Fixed-size chunks with reranking | 0.43 | 1.00 | 1.00 |
| Sentence-based chunks without reranking | 0.42 | 1.00 | 1.00 |
| Sentence-based chunks with reranking | 0.42 | 1.00 | 1.00 |

### Chunking comparison

The fixed-size strategy performed slightly better than the sentence-based strategy in average Precision@5: 0.43 compared with 0.42. Both approaches retrieved every manually relevant document within the top five results, producing Recall@5 of 1.00 and MRR of 1.00. Therefore, for this small evaluation set, both chunking strategies were effective, with a very small advantage for fixed-size chunks.

### Reranking comparison

Reranking did not change the aggregate metrics for either chunking strategy. The relevant document was already ranked first for all five evaluation queries, so both systems had MRR of 1.00. Reranking did change the ordering of some lower-ranked documents, but it did not improve the position of the relevant document. This suggests that the queries were sufficiently clear for embedding retrieval alone.

## Conversational memory evaluation

The first conversational query asked about topological superconductors, Majorana fermions, and fault-tolerant quantum computation. The follow-up query was:

> Why is this important for fault-tolerant quantum computation?

The relevant document was document `70`.

| Method | Retrieved document IDs | Relevant rank | Precision@3 | Recall@3 | MRR |
|---|---|---:|---:|---:|---:|
| Without conversational memory | `[28, 73, 70]` | 3 | 0.33 | 1.00 | 0.33 |
| With conversational memory | `[70, 71, 76, 42]` | 1 | 0.33 | 1.00 | 1.00 |

Without memory, the pronoun “this” was ambiguous, so unrelated quantum-computing documents were ranked before the relevant document. With memory, the previous user question and retrieved context were added to the follow-up query. This clarified that “this” referred to topological superconductors and Majorana fermions, moving document `70` to rank 1 and improving MRR from 0.33 to 1.00.

## Final findings

The experiment shows that chunking, reranking, and conversational memory affect different parts of a RAG pipeline. Fixed-size chunks gave the highest average Precision@5 in this evaluation, while sentence-based chunks produced more sentence-aligned passages but had greater variation in chunk length. Reranking produced little measurable improvement because the initial embedding search already placed the relevant document first. Conversational memory produced the clearest improvement: it resolved the meaning of a dependent follow-up question and moved the relevant result from rank 3 to rank 1.

These conclusions should be interpreted in light of the small evaluation set and manually assigned relevance labels. A larger query set with multiple relevant documents and more difficult ambiguous queries would provide a stronger test of reranking and conversational memory.
