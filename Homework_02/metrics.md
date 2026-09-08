# Assignment Metrics

This file summarizes the measurements and evaluation results from the three assignment notebooks.

## 1. Retrieval-Augmented Generation (RAG)

### Dataset and pipeline configuration

| Metric | Value |
|---|---:|
| Source documents | 10 Wikipedia movie pages |
| Baseline chunk size | 500 characters |
| Baseline chunk overlap | 50 characters |
| Baseline chunks | 1,826 |
| Alternative chunk size | 250 characters |
| Alternative chunk overlap | 25 characters |
| Alternative chunks | 3,244 |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | Chroma |
| Retrieved chunks used for generation | 5 |

### Baseline question results

| Question | Retrieved movie(s) shown | Generated answer | Result |
|---|---|---|---|
| Who directed *The Dark Knight*? | The Dark Knight, The Dark Knight, The Dark Knight | Christopher Nolan | Correct |
| Who is the main character in *Forrest Gump*? | The Shawshank Redemption, Forrest Gump, Forrest Gump | Forrest Gump | Correct |
| Who directed *Inception*? | Inception, Inception, Inception | Christopher Nolan | Correct |
| Who directed *Titanic*? | Titanic, Inception, The Matrix | I cannot answer this from the provided documents. | Failure |
| What is the original language of *Parasite*? | Parasite, Parasite, Parasite | Korean | Correct |

The baseline answer accuracy was 4/5, or 80%.

### Chunk-size comparison

The questions changed for the alternative experiment were the Forrest Gump and Inception questions. Both configurations produced the same answers:

| Question | 500/50 answer | 250/25 answer | Difference |
|---|---|---|---|
| Who is the main character in *Forrest Gump*? | Forrest Gump | Forrest Gump | No change |
| Who directed *Inception*? | Christopher Nolan | Christopher Nolan | No change |

The smaller chunks increased the number of chunks from 1,826 to 3,244. In this comparison, the answer quality did not change, although the retrieved passage rankings changed slightly.

### Manual retrieval evaluation

Retrieval success means that at least one of the top-three chunks contains the information needed to answer the question.

| Question | Correct source passage | Top-3 contains answer? | First relevant rank |
|---|---|---|---:|
| Who directed *The Dark Knight*? | Passage stating that the film was directed by Christopher Nolan. | Yes | 2 |
| Who is the main character in *Forrest Gump*? | Passage stating that the film follows Forrest Gump. | Yes | 2 |
| Who directed *Inception*? | Passage stating that *Inception* was directed by Christopher Nolan. | Yes | 1 |
| Who directed *Titanic*? | No correct film passage was retrieved. The loaded page was primarily about the RMS Titanic passenger liner. | No | — |
| What is the original language of *Parasite*? | Passage identifying *Parasite* as a South Korean film and showing Korean-language information. | Yes | 3 |

Based on the displayed retrieved chunks, the evidence-based Retrieval Success Rate is:

```text
4 successful retrievals / 5 questions = 80%
```

The notebook contains a manually entered table reporting 5/5, or 100%. That value should be corrected to 80% because the displayed results for the Titanic question do not contain the director of the 1997 film. The Titanic URL should be changed to `Titanic (1997 film)` for a cleaner rerun.

### RAG failure analysis

1. Titanic retrieval failure: The query asked about the film *Titanic*, but the Wikipedia title `Titanic` loaded the article about the RMS Titanic passenger liner. The top results included a Titanic-related chunk, but it described the ship rather than James Cameron's film. This is a document-selection or entity-disambiguation failure. Using `Titanic (1997 film)` would correct the source document.

2. Irrelevant chunk ranking: For the Dark Knight question, the first retrieved chunk contained review references mentioning Christopher Nolan, while the clearer introductory passage appeared at rank 2. The answer was still correct, but the ranking was not ideal. This shows that semantic similarity can retrieve a related citation before the most direct source passage. Removing references and improving article cleaning or using metadata-aware retrieval could improve ranking.

## 2. Training Optimization Experiments

### Common experiment settings

| Metric | Value |
|---|---:|
| PyTorch version | 2.11.0+cpu |
| Device detected | CPU |
| Batch size | 128 |
| Training steps | 100 |
| Dataset shape | 8,192 × 128 |
| Number of classes | 10 |
| Peak GPU memory | Not available (`NaN`) |

The runtime did not have CUDA available. Therefore, the experiment labeled “GPU tensor creation” also ran on the CPU and should not be interpreted as a true CPU-versus-GPU comparison.

### Tensor creation and transfer

| Experiment | Final loss | Average loss | Time (seconds) | Device |
|---|---:|---:|---:|---|
| CPU tensor creation and transfer | 0.7623 | 1.6854 | 33.672 | CPU |
| GPU tensor creation | 0.7623 | 1.6854 | 27.003 | CPU |

The second configuration was faster in this run, but CUDA was unavailable, so both configurations actually executed on the CPU.

### Weight initialization

| Experiment | Final loss | Average loss | Time (seconds) |
|---|---:|---:|---:|
| Kaiming initialization | 0.7623 | 1.6854 | 31.932 |
| Xavier initialization | 0.5036 | 1.5922 | 27.591 |

In this controlled run, Xavier initialization produced the lower final and average loss and also completed faster than Kaiming initialization.

### Activation checkpointing

| Experiment | Final loss | Average loss | Time (seconds) |
|---|---:|---:|---:|
| Without activation checkpointing | 0.7623 | 1.6854 | 28.043 |
| With activation checkpointing | 0.7623 | 1.6854 | 38.451 |

Checkpointing increased training time by approximately 10.408 seconds. GPU memory savings could not be measured because the notebook ran on the CPU.

### Gradient accumulation

| Experiment | Final loss | Average loss | Time (seconds) |
|---|---:|---:|---:|
| Normal batch update | 0.7623 | 1.6854 | 31.152 |
| Gradient accumulation, 4 steps | 0.7712 | 1.6862 | 38.735 |

Gradient accumulation increased execution time by approximately 7.583 seconds. The final losses were similar, but the accumulated configuration had a slightly higher final loss.

### Mixed precision training

| Experiment | Final loss | Average loss | Time (seconds) |
|---|---:|---:|---:|
| Full precision training | 0.7623 | 1.6854 | 28.119 |
| Mixed precision training | 0.7623 | 1.6854 | 27.499 |

The mixed-precision setting was slightly faster in the recorded run, but because the device was CPU-only, actual GPU mixed-precision benefits were not measured.

## 3. Embedding Transfer Learning

### Dataset and model settings

| Metric | Value |
|---|---:|
| Dataset | IMDB reviews |
| Number of reviews | 50,000 |
| Pretrained model | Google News Word2Vec |
| Pretrained vector size | 300 |
| Pretrained vocabulary size | 3,000,000 |
| Fine-tuned vocabulary size | 9,649 |
| Transferred vectors | 9,205 |
| Fine-tuning epochs | 5 |
| Word2Vec architecture | Skip-gram (`sg=1`) |

### Original Word2Vec nearest neighbors

| Word | Neighbor 1 | Similarity | Neighbor 2 | Similarity | Neighbor 3 | Similarity |
|---|---|---:|---|---:|---|---:|
| cast | casts | 0.7219 | casting | 0.7188 | Cast | 0.6638 |
| score | scoring | 0.7197 | scores | 0.6596 | scored | 0.6384 |
| plot | plots | 0.7625 | Plot | 0.6524 | plotting | 0.6328 |
| screen | screens | 0.7729 | onscreen | 0.6115 | LCD_screen | 0.5599 |
| review | reviewed | 0.6630 | reviewing | 0.6610 | reviews | 0.6370 |

### Fine-tuned Word2Vec nearest neighbors

| Word | Neighbor 1 | Similarity | Neighbor 2 | Similarity | Neighbor 3 | Similarity |
|---|---|---:|---|---:|---|---:|
| cast | supporting | 0.5888 | actors | 0.5653 | ensemble | 0.5426 |
| score | soundtrack | 0.5968 | music | 0.5927 | composer | 0.5206 |
| plot | storyline | 0.7459 | story | 0.6255 | plots | 0.5378 |
| screen | screens | 0.5433 | stage | 0.4206 | celluloid | 0.3496 |
| review | comment | 0.6358 | reviews | 0.5688 | comments | 0.5408 |

### Embedding shift

| Word | Original vs. fine-tuned cosine similarity | Embedding shift |
|---|---:|---:|
| cast | 0.6545 | 0.3455 |
| score | 0.4228 | 0.5772 |
| plot | 0.6100 | 0.3900 |
| screen | 0.6727 | 0.3273 |
| review | 0.4323 | 0.5677 |

The word `score` shifted the most, with an embedding shift of 0.5772. The word `screen` shifted the least, with an embedding shift of 0.3273. Fine-tuning changed the nearest neighbors from mostly morphological variants to movie-review-related terms such as `actors`, `soundtrack`, `storyline`, and `comments`.

