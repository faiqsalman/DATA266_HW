# METRICS.md

# METRICS.md

## GPU Information

| Field | Value |
|---|---|
| GPU | Tesla T4 |
| GPU UUID | `GPU-aaf5a3f3-701c-0ebf-bb25-c90cccf6cf58` |
| Driver version | 580.82.07 |
| CUDA version reported by `nvidia-smi` | 13.0 |
| VRAM capacity | 14.56 GB available in Colab |
| Architecture | NVIDIA Turing |
| Memory type | GDDR6 |
| Specified memory bandwidth | 300 GB/s |
| FP32 theoretical peak | 8.1 TFLOPS |
| FP16 theoretical peak | 65 TFLOPS |

Source: [NVIDIA Tesla T4 Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf)

## Part B — Matrix Multiplication

All measurements were performed on GPU UUID `GPU-aaf5a3f3-701c-0ebf-bb25-c90cccf6cf58`.

| Precision | Matrix size | Repetitions | Mean time (ms) | Variation (%) | Achieved TFLOPS | Theoretical peak (TFLOPS) | Percent of peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1024 | 100 | 0.884 | 11.70 | 2.429 | 8.1 | 29.99% |
| FP32 | 4096 | 13 | 40.127 | 0.72 | 3.425 | 8.1 | 42.29% |
| FP32 | 8192 | 5 | 350.621 | 0.79 | 3.136 | 8.1 | 38.71% |
| FP32 | 16384 | 5 | 2667.081 | 2.33 | 3.298 | 8.1 | 40.72% |
| TF32 | 1024 | 100 | 0.494 | 36.25 | 4.346 | N/A | N/A |
| TF32 | 4096 | 10 | 51.062 | 1.15 | 2.692 | N/A | N/A |
| TF32 | 8192 | 5 | 438.173 | 0.60 | 2.509 | N/A | N/A |
| TF32 | 16384 | 5 | 2498.068 | 0.54 | 3.521 | N/A | N/A |
| FP16 | 1024 | 100 | 0.076 | 12.00 | 28.177 | 65.0 | 43.35% |
| FP16 | 4096 | 100 | 8.546 | 32.29 | 16.082 | 65.0 | 24.74% |
| FP16 | 8192 | 9 | 58.858 | 0.72 | 18.681 | 65.0 | 28.74% |
| FP16 | 16384 | 5 | 804.199 | 5.45 | 10.938 | 65.0 | 16.83% |
| BF16 | 1024 | 100 | 1.082 | 2.04 | 1.985 | N/A | N/A |
| BF16 | 4096 | 6 | 92.654 | 1.13 | 1.483 | N/A | N/A |
| BF16 | 8192 | 5 | 775.637 | 1.01 | 1.418 | N/A | N/A |
| BF16 | 16384 | 5 | 6344.723 | 0.40 | 1.386 | N/A | N/A |

The FP16 result was the fastest. TF32 was accepted by PyTorch but the T4 has no native TF32 Tensor Cores, so those measurements used the FP32 execution path. BF16 was exposed by the software stack, but the T4 has no native BF16 Tensor Core peak for comparison.

## Part C — Roofline Measurements

| Operation | Size | Repetitions | Mean time (ms) | Achieved result | Arithmetic intensity | Roofline classification |
|---|---|---:|---:|---:|---:|---|
| FP32 elementwise addition | 268,435,456 elements | 20 | 13.118 | 245.56 GB/s | 0.0833 FLOPs/byte | Memory-bound |
| FP32 square matrix multiplication | 8192 × 8192 | 5 | 422.713 | 2.601 TFLOPS | 1365.33 FLOPs/byte | Compute-bound |

The T4 roofline ridge point was:

```text
8.1 TFLOPS / 300 GB/s = 27 FLOPs/byte
