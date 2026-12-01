## PCA-EXP-6-MATRIX-TRANSPOSITION-USING-SHARED-MEMORY-AY-23-24
<h3>AIM:</h3>
<h3>ENTER YOUR NAME:Abinaya P</h3>
<h3>ENTER YOUR REGISTER NO:212225230003</h3>
<h3>EX. NO:6</h3>
<h3>DATE:1.12.2026</h3>
<h1> <align=center> MATRIX TRANSPOSITION USING SHARED MEMORY </h3>
  Implement Matrix transposition using GPU Shared memory.</h3>

## AIM:
To perform Matrix Multiplication using Transposition using shared memory.

## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler

## PROCEDURE:
 CUDA_SharedMemory_AccessPatterns:

1. Begin Device Setup
    1.1 Select the device to be used for computation
    1.2 Retrieve the properties of the selected device
2. End Device Setup

3. Begin Array Size Setup
    3.1 Set the size of the array to be used in the computation
    3.2 The array size is determined by the block dimensions (BDIMX and BDIMY)
4. End Array Size Setup

5. Begin Execution Configuration
    5.1 Set up the execution configuration with a grid and block dimensions
    5.2 In this case, a single block grid is used
6. End Execution Configuration

7. Begin Memory Allocation
    7.1 Allocate device memory for the output array d_C
    7.2 Allocate a corresponding array gpuRef in the host memory
8. End Memory Allocation

9. Begin Kernel Execution
    9.1 Launch several kernel functions with different shared memory access patterns (Use any two patterns)
        9.1.1 setRowReadRow: Each thread writes to and reads from its row in shared memory
        9.1.2 setColReadCol: Each thread writes to and reads from its column in shared memory
        9.1.3 setColReadCol2: Similar to setColReadCol, but with transposed coordinates
        9.1.4 setRowReadCol: Each thread writes to its row and reads from its column in shared memory
        9.1.5 setRowReadColDyn: Similar to setRowReadCol, but with dynamic shared memory allocation
        9.1.6 setRowReadColPad: Similar to setRowReadCol, but with padding to avoid bank conflicts
        9.1.7 setRowReadColDynPad: Similar to setRowReadColPad, but with dynamic shared memory allocation
10. End Kernel Execution

11. Begin Memory Copy
    11.1 After each kernel execution, copy the output array from device memory to host memory
12. End Memory Copy

13. Begin Memory Free
    13.1 Free the device memory and host memory
14. End Memory Free

15. Reset the device

16. End of Algorithm

## PROGRAM:
```
%%writefile transpose.cu

#include <stdio.h>
#include <cuda.h>

#define N 4
#define BDIM 4

// Kernel 1: Row-wise shared memory
__global__ void transposeRowReadRow(int *input, int *output)
{
    __shared__ int tile[BDIM][BDIM];

    int x = threadIdx.x;
    int y = threadIdx.y;

    tile[y][x] = input[y * N + x];

    __syncthreads();

    output[x * N + y] = tile[y][x];
}

// Kernel 2: Padded shared memory
__global__ void transposeRowReadColPad(int *input, int *output)
{
    __shared__ int tile[BDIM][BDIM + 1];

    int x = threadIdx.x;
    int y = threadIdx.y;

    tile[y][x] = input[y * N + x];

    __syncthreads();

    output[x * N + y] = tile[y][x];
}

int main()
{
    int h_input[N * N];
    int h_output[N * N];

    int *d_input, *d_output;

    printf("Original Matrix:\\n");

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            h_input[i * N + j] = i * N + j + 1;
            printf("%d ", h_input[i * N + j]);
        }
        printf("\\n");
    }

    cudaMalloc(&d_input, N * N * sizeof(int));
    cudaMalloc(&d_output, N * N * sizeof(int));

    cudaMemcpy(d_input, h_input,
               N * N * sizeof(int),
               cudaMemcpyHostToDevice);

    dim3 block(BDIM, BDIM);
    dim3 grid(1, 1);

    transposeRowReadRow<<<grid, block>>>(d_input, d_output);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output,
               N * N * sizeof(int),
               cudaMemcpyDeviceToHost);

    printf("\\nTranspose using Shared Memory:\\n");

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
            printf("%d ", h_output[i * N + j]);

        printf("\\n");
    }

    transposeRowReadColPad<<<grid, block>>>(d_input, d_output);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output,
               N * N * sizeof(int),
               cudaMemcpyDeviceToHost);

    printf("\\nTranspose using Padded Shared Memory:\\n");

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
            printf("%d ", h_output[i * N + j]);

        printf("\\n");
    }

    cudaFree(d_input);
    cudaFree(d_output);

    printf("\\nMatrix Transposition Completed Successfully!\\n");

    return 0;
}
```

## OUTPUT:

<img width="937" height="592" alt="image" src="https://github.com/user-attachments/assets/2af3e72e-d9a1-439a-90c7-c6a1d760b5b5" />


## RESULT:
Thus the program has been executed by using CUDA to transpose a matrix. It is observed that there are variations shared memory and global memory implementation. The elapsed times are recorded as _______________.
