
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

// Each CUDA block contains 16 × 16 = 256 threads.
#define TILE_SIZE 16

// Check CUDA API calls for errors.
#define CUDA_CHECK(call)                                                   \
do {                                                                       \
    cudaError_t error = call;                                              \
    if (error != cudaSuccess) {                                            \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                  << " - " << cudaGetErrorString(error) << std::endl;       \
        std::exit(EXIT_FAILURE);                                           \
    }                                                                      \
} while (0)

/*
CUDA matrix multiplication kernel.

Thread organization:
- Each block contains TILE_SIZE × TILE_SIZE threads.
- With TILE_SIZE = 16, each block contains 256 threads.
- Each thread computes one element of output matrix C.

Block organization:
- blockIdx.x identifies a horizontal output tile.
- blockIdx.y identifies a vertical output tile.
- The grid contains enough blocks to cover the entire output matrix.

Shared-memory tiling:
- Each block loads one tile from A and one tile from B.
- The loaded values are reused by all threads in the block.
- This reduces repeated global-memory accesses.
*/
__global__ void matrixMultiplyTiled(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    // Shared memory is accessible to every thread in this block.
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    // Thread coordinates inside the current block.
    int localColumn = threadIdx.x;
    int localRow = threadIdx.y;

    // Global row and column of the output element computed by this thread.
    int globalRow = blockIdx.y * TILE_SIZE + localRow;
    int globalColumn = blockIdx.x * TILE_SIZE + localColumn;

    float result = 0.0f;

    // Number of tiles needed along the shared dimension K.
    int numberOfTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int tile = 0; tile < numberOfTiles; ++tile) {
        int aColumn = tile * TILE_SIZE + localColumn;
        int bRow = tile * TILE_SIZE + localRow;

        // Each thread loads one value from A into shared memory.
        if (globalRow < M && aColumn < K) {
            tileA[localRow][localColumn] =
                A[globalRow * K + aColumn];
        } else {
            tileA[localRow][localColumn] = 0.0f;
        }

        // Each thread loads one value from B into shared memory.
        if (bRow < K && globalColumn < N) {
            tileB[localRow][localColumn] =
                B[bRow * N + globalColumn];
        } else {
            tileB[localRow][localColumn] = 0.0f;
        }

        // Wait until the complete tiles have been loaded.
        __syncthreads();

        // Compute the partial dot product using the current tiles.
        #pragma unroll
        for (int index = 0; index < TILE_SIZE; ++index) {
            result += tileA[localRow][index]
                    * tileB[index][localColumn];
        }

        // Wait before any thread overwrites shared memory.
        __syncthreads();
    }

    // Write the result only when the thread maps to a valid output element.
    if (globalRow < M && globalColumn < N) {
        C[globalRow * N + globalColumn] = result;
    }
}

// CPU computation for checking selected GPU results.
float calculateCPUElement(
    const std::vector<float>& A,
    const std::vector<float>& B,
    int row,
    int column,
    int K,
    int N
) {
    float result = 0.0f;

    for (int index = 0; index < K; ++index) {
        result += A[row * K + index]
                * B[index * N + column];
    }

    return result;
}

int main(int argc, char* argv[]) {
    // Default matrix dimensions:
    // A is M × K
    // B is K × N
    // C is M × N
    int M = 512;
    int K = 512;
    int N = 512;
    int iterations = 20;

    // Optional command-line arguments:
    // ./matrix_multiplication MATRIX_SIZE ITERATIONS
    if (argc >= 2) {
        M = K = N = std::atoi(argv[1]);
    }

    if (argc >= 3) {
        iterations = std::atoi(argv[2]);
    }

    if (M <= 0 || K <= 0 || N <= 0 || iterations <= 0) {
        std::cerr << "Dimensions and iterations must be positive."
                  << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << "CUDA tiled matrix multiplication" << std::endl;
    std::cout << "A dimensions: " << M << " x " << K << std::endl;
    std::cout << "B dimensions: " << K << " x " << N << std::endl;
    std::cout << "C dimensions: " << M << " x " << N << std::endl;

    // Host matrices
    std::vector<float> hostA(M * K);
    std::vector<float> hostB(K * N);
    std::vector<float> hostC(M * N, 0.0f);

    // Generate reproducible random matrix values.
    std::mt19937 generator(744);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (float& value : hostA) {
        value = distribution(generator);
    }

    for (float& value : hostB) {
        value = distribution(generator);
    }

    size_t bytesA = static_cast<size_t>(M) * K * sizeof(float);
    size_t bytesB = static_cast<size_t>(K) * N * sizeof(float);
    size_t bytesC = static_cast<size_t>(M) * N * sizeof(float);

    float* deviceA = nullptr;
    float* deviceB = nullptr;
    float* deviceC = nullptr;

    CUDA_CHECK(cudaMalloc(&deviceA, bytesA));
    CUDA_CHECK(cudaMalloc(&deviceB, bytesB));
    CUDA_CHECK(cudaMalloc(&deviceC, bytesC));

    CUDA_CHECK(
        cudaMemcpy(
            deviceA,
            hostA.data(),
            bytesA,
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            deviceB,
            hostB.data(),
            bytesB,
            cudaMemcpyHostToDevice
        )
    );

    /*
    Block dimensions:
    - 16 threads in the x direction.
    - 16 threads in the y direction.
    - 256 threads total per block.
    */
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);

    /*
    Grid dimensions:
    - ceil(N / 16) blocks horizontally.
    - ceil(M / 16) blocks vertically.

    For a 512 × 512 output:
    - grid = 32 × 32 blocks
    - block = 16 × 16 threads
    - total launched threads = 512 × 512
    */
    dim3 blocksPerGrid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );

    std::cout << "\nBlock dimensions: "
              << threadsPerBlock.x << " x "
              << threadsPerBlock.y << std::endl;

    std::cout << "Threads per block: "
              << threadsPerBlock.x * threadsPerBlock.y
              << std::endl;

    std::cout << "Grid dimensions: "
              << blocksPerGrid.x << " x "
              << blocksPerGrid.y << std::endl;

    std::cout << "Total blocks: "
              << blocksPerGrid.x * blocksPerGrid.y
              << std::endl;

    // Warm-up execution excludes one-time CUDA initialization from timing.
    matrixMultiplyTiled<<<blocksPerGrid, threadsPerBlock>>>(
        deviceA,
        deviceB,
        deviceC,
        M,
        K,
        N
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // CUDA events accurately measure GPU execution time.
    cudaEvent_t startEvent;
    cudaEvent_t stopEvent;

    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    CUDA_CHECK(cudaEventRecord(startEvent));

    for (int iteration = 0; iteration < iterations; ++iteration) {
        matrixMultiplyTiled<<<blocksPerGrid, threadsPerBlock>>>(
            deviceA,
            deviceB,
            deviceC,
            M,
            K,
            N
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float totalMilliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &totalMilliseconds,
            startEvent,
            stopEvent
        )
    );

    float averageMilliseconds =
        totalMilliseconds / static_cast<float>(iterations);

    // Copy the final output back to the host.
    CUDA_CHECK(
        cudaMemcpy(
            hostC.data(),
            deviceC,
            bytesC,
            cudaMemcpyDeviceToHost
        )
    );

    /*
    Validate 20 deterministic positions against CPU computation.
    This avoids making the CPU reference calculation dominate execution
    time while still checking positions throughout the output matrix.
    */
    const int validationSamples = 20;
    float maximumAbsoluteError = 0.0f;
    bool correct = true;

    for (int sample = 0; sample < validationSamples; ++sample) {
        int row = (sample * 37) % M;
        int column = (sample * 53) % N;

        float cpuValue = calculateCPUElement(
            hostA,
            hostB,
            row,
            column,
            K,
            N
        );

        float gpuValue = hostC[row * N + column];
        float absoluteError = std::fabs(cpuValue - gpuValue);

        maximumAbsoluteError =
            std::max(maximumAbsoluteError, absoluteError);

        // Use a relative tolerance because floating-point results are approximate.
        float tolerance = 1e-3f * std::max(1.0f, std::fabs(cpuValue));

        if (absoluteError > tolerance) {
            correct = false;

            std::cerr << "Mismatch at C[" << row << "]["
                      << column << "]: CPU=" << cpuValue
                      << ", GPU=" << gpuValue << std::endl;
        }
    }

    // 2*M*N*K floating-point operations for matrix multiplication.
    double operations =
        2.0 * static_cast<double>(M)
            * static_cast<double>(N)
            * static_cast<double>(K);

    double gigaFLOPS =
        operations / (averageMilliseconds * 1.0e6);

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\nPerformance results" << std::endl;
    std::cout << "-------------------" << std::endl;
    std::cout << "Timed iterations: " << iterations << std::endl;
    std::cout << "Average kernel time: "
              << averageMilliseconds << " ms" << std::endl;
    std::cout << "Estimated performance: "
              << gigaFLOPS << " GFLOPS" << std::endl;

    std::cout << "\nCorrectness check" << std::endl;
    std::cout << "-----------------" << std::endl;
    std::cout << "Checked output values: "
              << validationSamples << std::endl;
    std::cout << "Maximum absolute error: "
              << maximumAbsoluteError << std::endl;
    std::cout << "Result: "
              << (correct ? "PASSED" : "FAILED")
              << std::endl;

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    CUDA_CHECK(cudaFree(deviceA));
    CUDA_CHECK(cudaFree(deviceB));
    CUDA_CHECK(cudaFree(deviceC));

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
