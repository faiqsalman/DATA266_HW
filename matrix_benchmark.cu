
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#define TILE_SIZE 16

#define CUDA_CHECK(call)                                                \
do {                                                                    \
    cudaError_t error = call;                                           \
    if (error != cudaSuccess) {                                         \
        std::cerr << "CUDA error: "                                     \
                  << cudaGetErrorString(error)                           \
                  << " at line " << __LINE__ << std::endl;               \
        std::exit(EXIT_FAILURE);                                        \
    }                                                                   \
} while (0)

/*
Each block contains 16 × 16 = 256 threads.
Each thread calculates one element of output matrix C.

For an N × N output matrix, the grid contains:
ceil(N/16) × ceil(N/16) blocks.

Threads cooperatively load tiles of A and B into shared memory.
*/
__global__ void matrixMultiplyTiled(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int localColumn = threadIdx.x;
    int localRow = threadIdx.y;

    int globalRow =
        blockIdx.y * TILE_SIZE + localRow;

    int globalColumn =
        blockIdx.x * TILE_SIZE + localColumn;

    float result = 0.0f;

    int numberOfTiles =
        (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int tile = 0; tile < numberOfTiles; ++tile) {
        int aColumn =
            tile * TILE_SIZE + localColumn;

        int bRow =
            tile * TILE_SIZE + localRow;

        if (globalRow < N && aColumn < N) {
            tileA[localRow][localColumn] =
                A[globalRow * N + aColumn];
        } else {
            tileA[localRow][localColumn] = 0.0f;
        }

        if (bRow < N && globalColumn < N) {
            tileB[localRow][localColumn] =
                B[bRow * N + globalColumn];
        } else {
            tileB[localRow][localColumn] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int index = 0; index < TILE_SIZE; ++index) {
            result += tileA[localRow][index]
                    * tileB[index][localColumn];
        }

        __syncthreads();
    }

    if (globalRow < N && globalColumn < N) {
        C[globalRow * N + globalColumn] = result;
    }
}

/*
CPU baseline matrix multiplication.

The i-k-j ordering gives better sequential memory access for matrix B
than a basic i-j-k implementation.
*/
void matrixMultiplyCPU(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int N
) {
    std::fill(C.begin(), C.end(), 0.0f);

    for (int row = 0; row < N; ++row) {
        for (int index = 0; index < N; ++index) {
            float aValue = A[row * N + index];

            for (int column = 0; column < N; ++column) {
                C[row * N + column] +=
                    aValue * B[index * N + column];
            }
        }
    }
}

int main(int argc, char** argv) {
    int N = 256;

    if (argc > 1) {
        N = std::atoi(argv[1]);
    }

    if (N <= 0) {
        std::cerr << "Matrix size must be positive."
                  << std::endl;
        return EXIT_FAILURE;
    }

    int kernelIterations;

    if (N <= 256) {
        kernelIterations = 100;
    } else if (N <= 1024) {
        kernelIterations = 20;
    } else {
        kernelIterations = 3;
    }

    size_t elementCount =
        static_cast<size_t>(N) * N;

    size_t matrixBytes =
        elementCount * sizeof(float);

    std::vector<float> hostA(elementCount);
    std::vector<float> hostB(elementCount);
    std::vector<float> cpuC(elementCount);
    std::vector<float> gpuC(elementCount);

    // Use the assigned student seed.
    std::mt19937 generator(744);

    std::uniform_real_distribution<float>
        distribution(-1.0f, 1.0f);

    for (float& value : hostA) {
        value = distribution(generator);
    }

    for (float& value : hostB) {
        value = distribution(generator);
    }

    std::cout << "========================================\n";
    std::cout << "Matrix size: " << N << " x " << N << "\n";
    std::cout << "========================================\n";

    // ---------------------------------------------------------
    // CPU baseline timing
    // ---------------------------------------------------------

    auto cpuStart =
        std::chrono::high_resolution_clock::now();

    matrixMultiplyCPU(
        hostA,
        hostB,
        cpuC,
        N
    );

    auto cpuStop =
        std::chrono::high_resolution_clock::now();

    double cpuMilliseconds =
        std::chrono::duration<double, std::milli>(
            cpuStop - cpuStart
        ).count();

    // ---------------------------------------------------------
    // Allocate GPU memory
    // ---------------------------------------------------------

    float* deviceA = nullptr;
    float* deviceB = nullptr;
    float* deviceC = nullptr;

    CUDA_CHECK(cudaMalloc(&deviceA, matrixBytes));
    CUDA_CHECK(cudaMalloc(&deviceB, matrixBytes));
    CUDA_CHECK(cudaMalloc(&deviceC, matrixBytes));

    cudaEvent_t startEvent;
    cudaEvent_t stopEvent;

    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    // ---------------------------------------------------------
    // Host-to-device timing: transfer A and B
    // ---------------------------------------------------------

    CUDA_CHECK(cudaEventRecord(startEvent));

    CUDA_CHECK(
        cudaMemcpy(
            deviceA,
            hostA.data(),
            matrixBytes,
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            deviceB,
            hostB.data(),
            matrixBytes,
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float h2dMilliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &h2dMilliseconds,
            startEvent,
            stopEvent
        )
    );

    // ---------------------------------------------------------
    // Configure blocks and threads
    // ---------------------------------------------------------

    dim3 threadsPerBlock(
        TILE_SIZE,
        TILE_SIZE
    );

    dim3 blocksPerGrid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (N + TILE_SIZE - 1) / TILE_SIZE
    );

    std::cout << "Block dimensions: "
              << threadsPerBlock.x << " x "
              << threadsPerBlock.y << "\n";

    std::cout << "Threads per block: "
              << threadsPerBlock.x * threadsPerBlock.y
              << "\n";

    std::cout << "Grid dimensions: "
              << blocksPerGrid.x << " x "
              << blocksPerGrid.y << "\n";

    // ---------------------------------------------------------
    // Warm-up kernel
    // ---------------------------------------------------------

    matrixMultiplyTiled<<<
        blocksPerGrid,
        threadsPerBlock
    >>>(
        deviceA,
        deviceB,
        deviceC,
        N
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------------------------------------------------------
    // Kernel-only timing
    // ---------------------------------------------------------

    CUDA_CHECK(cudaEventRecord(startEvent));

    for (
        int iteration = 0;
        iteration < kernelIterations;
        ++iteration
    ) {
        matrixMultiplyTiled<<<
            blocksPerGrid,
            threadsPerBlock
        >>>(
            deviceA,
            deviceB,
            deviceC,
            N
        );
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float totalKernelMilliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &totalKernelMilliseconds,
            startEvent,
            stopEvent
        )
    );

    float averageKernelMilliseconds =
        totalKernelMilliseconds / kernelIterations;

    // ---------------------------------------------------------
    // Device-to-host timing: transfer C
    // ---------------------------------------------------------

    CUDA_CHECK(cudaEventRecord(startEvent));

    CUDA_CHECK(
        cudaMemcpy(
            gpuC.data(),
            deviceC,
            matrixBytes,
            cudaMemcpyDeviceToHost
        )
    );

    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float d2hMilliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &d2hMilliseconds,
            startEvent,
            stopEvent
        )
    );

    // ---------------------------------------------------------
    // End-to-end calculations
    // ---------------------------------------------------------

    float transferMilliseconds =
        h2dMilliseconds + d2hMilliseconds;

    float gpuEndToEndMilliseconds =
        h2dMilliseconds
        + averageKernelMilliseconds
        + d2hMilliseconds;

    double speedup =
        cpuMilliseconds / gpuEndToEndMilliseconds;

    // ---------------------------------------------------------
    // Correctness comparison
    // ---------------------------------------------------------

    float maximumAbsoluteError = 0.0f;
    int mismatchCount = 0;

    for (
        size_t index = 0;
        index < elementCount;
        ++index
    ) {
        float error =
            std::fabs(cpuC[index] - gpuC[index]);

        maximumAbsoluteError =
            std::max(maximumAbsoluteError, error);

        float tolerance =
            0.01f * std::max(
                1.0f,
                std::fabs(cpuC[index])
            );

        if (error > tolerance) {
            ++mismatchCount;
        }
    }

    bool passed = mismatchCount == 0;

    // ---------------------------------------------------------
    // Print the values needed for the assignment table
    // ---------------------------------------------------------

    std::cout << std::fixed
              << std::setprecision(4);

    std::cout << "\nRESULTS FOR TABLE\n";
    std::cout << "-----------------\n";

    std::cout << "Matrix size: "
              << N << "\n";

    std::cout << "CPU time (ms): "
              << cpuMilliseconds << "\n";

    std::cout << "GPU kernel time (ms): "
              << averageKernelMilliseconds << "\n";

    std::cout << "H2D time (ms): "
              << h2dMilliseconds << "\n";

    std::cout << "D2H time (ms): "
              << d2hMilliseconds << "\n";

    std::cout << "H2D+D2H time (ms): "
              << transferMilliseconds << "\n";

    std::cout << "GPU end-to-end time (ms): "
              << gpuEndToEndMilliseconds << "\n";

    std::cout << "End-to-end speedup: "
              << speedup << "x\n";

    std::cout << "Kernel iterations: "
              << kernelIterations << "\n";

    std::cout << "\nCORRECTNESS\n";
    std::cout << "-----------\n";

    std::cout << "Maximum absolute error: "
              << maximumAbsoluteError << "\n";

    std::cout << "Mismatch count: "
              << mismatchCount << "\n";

    std::cout << "Correctness: "
              << (passed ? "PASSED" : "FAILED")
              << "\n";

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    CUDA_CHECK(cudaFree(deviceA));
    CUDA_CHECK(cudaFree(deviceB));
    CUDA_CHECK(cudaFree(deviceC));

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
