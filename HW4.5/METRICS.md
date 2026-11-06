# HW4.5 Metrics Summary

## Scope and configuration

- This file records the HW4.5 lab measurements. The HW4.5 summary below is **not an HW5 baseline**.
- Dataset: `cardiffnlp/tweet_eval` sentiment, training rows 744–5743 inclusive.
- Working subset: 5,000 rows, split into 3,500 training, 750 validation, and 750 test examples using `SEED = 744`.
- Fine-tuned model: `bert-base-uncased` with three sentiment classes.
- Maximum sequence length: 128 tokens.
- Training: 3 epochs, learning rate `2e-5`, weight decay `0.01`.
- Part C: **Skipped; no Part C measurements were collected.**

## Part A — Batch scaling

| GPU | Largest successful batch | First OOM batch | Peak throughput batch | Peak throughput (samples/sec) | Peak memory at largest successful batch (GB) |
|---|---:|---:|---:|---:|---:|
| NVIDIA L4 | 256 | 512 | 256 | 188.14 | 12.78 |
| Tesla T4 | 256 | 512 | 32 | 71.70 | 12.80 |

The L4 reached its highest measured throughput at batch 256. The T4 reached its highest measured throughput at batch 32; throughput declined after that point. The maximum successful batch size was the same on both cards in these runs, even though the L4 had substantially higher throughput.

## Part B — Memory techniques

The experiments were run independently. The recorded Part B notebook combined results collected across runtime sessions, so the GPU label should be interpreted together with the experiment notebook and saved output. The clearest completed L4 results were:

| Technique/configuration | Physical batch | Effective batch | Peak memory (GB) | Throughput (samples/sec) | Training time (sec) | Final test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Gradient accumulation | 8 | 256 | 2.07 | 175.47 | 61.28 | 0.6000 |
| 8-bit optimizer | 64 | 64 | 3.90 | 220.77 | 47.56 | 0.7107 |
| 8-bit optimizer | 128 | 128 | 6.83 | 221.91 | 47.32 | 0.6427 |
| 8-bit optimizer | 256 | 256 | 12.68 | 217.95 | 48.18 | 0.6067 |

Gradient checkpointing reduced memory strongly but reduced throughput. Its best recorded L4-style comparison used 5.00 GB and 51.69 samples/sec. Gradient accumulation achieved the lowest peak memory, but it was slower and produced lower final accuracy in the recorded run. The 8-bit optimizer provided the strongest overall speed/memory/accuracy trade-off in the completed results.

## Recommended full fine-tune configuration

For a full fine-tune on the available lab hardware, I would use the **NVIDIA L4 with the 8-bit optimizer, physical batch size 64, and effective batch size 64**. It recorded 3.90 GB peak memory, 220.77 samples/sec throughput, 47.56 seconds of wall-clock training time, and 0.7107 final test accuracy. This configuration was faster and used less memory than the ordinary Part A batch-256 run while retaining the best recorded accuracy among the practical high-throughput configurations.

## HW4.5 summary

The best overall recorded HW4.5 configuration was:

| Metric | Best recorded configuration |
|---|---|
| Hardware | NVIDIA L4 |
| Technique | 8-bit optimizer |
| Physical batch size | 64 |
| Effective batch size | 64 |
| Peak GPU memory | 3.90 GB |
| Throughput | 220.77 samples/sec |
| Wall-clock training time | 47.56 sec |
| Final test accuracy | 0.7107 |

The lowest-memory configuration was gradient accumulation with physical batch 8 and effective batch 256: 2.07 GB peak memory, 175.47 samples/sec, and 61.28 seconds. The fastest recorded configuration was the 8-bit optimizer at physical batch 128: 221.91 samples/sec and 47.32 seconds, but its final accuracy was lower at 0.6427. Therefore, batch 64 is selected as the best balanced full-fine-tune configuration.

## Part E — Analysis and summary

### GPU-hours for one full fine-tune

Using the selected L4 configuration, one complete three-epoch fine-tune took 47.56 seconds. The conversion is:

```text
GPU-hours = wall-clock seconds / 3,600
          = 47.56 / 3,600
          = 0.0132 GPU-hours
```

Therefore, one full fine-tune takes approximately **0.013 GPU-hours on the NVIDIA L4** under the measured configuration. This is the measured runtime for the 3,500-example training subset and three epochs; model-download and setup time are excluded.

### Final configuration choice

I would use the NVIDIA L4 with the 8-bit optimizer and physical batch size 64. It used 3.90 GB of peak memory, achieved 220.77 samples/sec, completed in 47.56 seconds, and reached 0.7107 test accuracy. This provides a better balance than gradient checkpointing, which saved memory but reduced throughput, and it avoids the lower accuracy observed for the larger 8-bit batch sizes.

## Part D — Serving measurements

The HW4.a vLLM benchmark was rerun on both cards using TinyLlama, FP16, `max_model_len = 1024`, `gpu_memory_utilization = 0.80`, and `enforce_eager = True`.

| GPU | Batch | Tokens/sec | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|
| NVIDIA L4 | 1 | 38.49 | 42.79 | 388.47 |
| NVIDIA L4 | 8 | 56.64 | 676.52 | 752.65 |
| NVIDIA L4 | 32 | 230.27 | 674.66 | 688.16 |
| Tesla T4 | 1 | 28.16 | 59.49 | 534.52 |
| Tesla T4 | 8 | 38.80 | 940.06 | 1275.89 |
| Tesla T4 | 32 | 151.75 | 973.85 | 1235.82 |

Compared with HW4.a, the L4 rerun was slower: HW4.a reported 46.44 tokens/sec at batch 1 and 426.05 tokens/sec at batch 32, while the rerun reported 38.49 and 230.27 tokens/sec. The most likely causes are changed runtime/package conditions and measurement configuration, especially the use of `enforce_eager=True`, which disables CUDA graphs and compilation optimizations. The T4 was also slower than the L4, as expected from its lower compute capability and memory bandwidth.

The KV-cache experiment did not produce valid measurements. The notebook stopped at context length 128 because the installed vLLM API rejected the `prompt_token_ids` keyword argument. Therefore, no longest batch-8 context should be reported from the current notebook; this part requires a corrected vLLM prompt API and a fresh rerun.
