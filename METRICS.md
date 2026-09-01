# Assignment Metrics

## Personal parameters

| Parameter | Value |
|---|---:|
| SID4 | 744 |
| SEED | 744 |
| SLICE | 744 |
| HP_ID | 0 |
| CLS_A | 4 |
| CLS_B | 7 |

## Part 1: Diabetes neural networks

### Experimental setup

- Data split: 70% training, 15% validation, and 15% testing
- Fixed split seed: `random_state = 744`
- Training seeds: 744, 745, and 746
- Preprocessing: `StandardScaler` fitted only on the training subset
- Evaluation metric: test accuracy
- Batch size: 32
- Baseline configuration: hidden layers `[64, 32]`, learning rate `0.001`, 30 epochs
- Assigned configuration: `HP_ID = 744 mod 6 = 0`
- Modified configuration: hidden layers `[32]`, learning rate `0.001`, 30 epochs

### Test accuracy by training seed

| Framework | Model | Seed 744 | Seed 745 | Seed 746 |
|---|---|---:|---:|---:|
| PyTorch | Baseline | 77.19% | 76.32% | 76.32% |
| PyTorch | HP_ID 0 | 83.33% | 83.33% | 84.21% |
| TensorFlow | Baseline | 77.19% | 74.56% | 75.44% |
| TensorFlow | HP_ID 0 | 79.82% | 80.70% | 78.07% |

### Three-run accuracy summary

The standard deviations below are sample standard deviations across the three training seeds.

| Framework | Model | Mean test accuracy | Standard deviation |
|---|---|---:|---:|
| PyTorch | Baseline | 76.61% | 0.51% |
| PyTorch | HP_ID 0 | 83.63% | 0.51% |
| TensorFlow | Baseline | 75.73% | 1.34% |
| TensorFlow | HP_ID 0 | 79.53% | 1.34% |

### SEED 744 comparison and loss evidence

| Framework | Model | Test accuracy | Final training loss | Final validation loss |
|---|---|---:|---:|---:|
| PyTorch | Baseline | 77.19% | 0.3960 | 0.5750 |
| PyTorch | HP_ID 0 | 83.33% | 0.4486 | 0.5338 |
| TensorFlow | Baseline | 77.19% | 0.3636 | 0.6098 |
| TensorFlow | HP_ID 0 | 79.82% | 0.4420 | 0.5509 |

For the SEED 744 run, the modified model performed better in both frameworks. The baseline training loss continued to decrease while validation loss rose later in training, indicating overfitting. The modified model had a smaller training-validation gap, lower final validation loss, and higher test accuracy, indicating better generalization rather than underfitting.

## Part 2: CUDA matrix multiplication

### Implementation and measurement setup

- CUDA block dimensions: 16 x 16 threads
- Threads per block: 256
- One thread computes one output-matrix element
- Optimization: shared-memory tiling
- Profiler used: NVIDIA Nsight Compute
- GPU kernel time: measured using CUDA events during normal, non-profiled execution
- Transfer time: combined host-to-device time for matrices A and B plus device-to-host time for matrix C
- GPU end-to-end time: GPU kernel time + H2D time + D2H time
- End-to-end speedup: CPU time / GPU end-to-end time

Nsight Compute uses instrumentation and kernel replay, so its instrumented wall-clock time was not used in the measurement table. The profiler output was retained as evidence of profiling, while CUDA events separated kernel and transfer timing during normal execution.

### CUDA performance measurements

| Matrix size | CPU (ms) | GPU kernel (ms) | H2D+D2H (ms) | GPU end-to-end (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 256 | 3.2956 | 0.0601 | 0.2793 | 0.3394 | 9.7089x |
| 1024 | 201.7273 | 3.5531 | 3.0743 | 6.6274 | 30.4385x |
| 4096 | 24651.0153 | 199.6513 | 43.0137 | 242.6650 | 101.5845x |

### CUDA correctness results

| Matrix size | Maximum absolute error | Mismatches | Result |
|---:|---:|---:|---|
| 256 | 0.0000 | 0 | Passed |
| 1024 | 0.0000 | 0 | Passed |
| 4096 | 0.0001 | 0 | Passed |

The GPU passed the correctness test at every matrix size. Speedup increased with matrix size because larger problems provided more parallel work and made data-transfer overhead smaller relative to total computation.
