# 1. Title

## CUDA Application Profiling Using NVIDIA Nsight Systems for Parallel Array Search

---

# 2. Aim of Assignment

To implement a CUDA-based parallel linear search algorithm on GPU and analyze its execution performance using NVIDIA Nsight Systems profiling tool.

---

# 3. H/W and S/W Required

## Hardware Requirements

| Component | Specification           |
| --------- | ----------------------- |
| Processor | Intel/AMD CPU           |
| RAM       | Minimum 4 GB            |
| GPU       | NVIDIA CUDA-enabled GPU |

---

## Software Requirements

| Software              | Purpose                     |
| --------------------- | --------------------------- |
| Ubuntu/Linux          | Operating System            |
| CUDA Toolkit          | CUDA Compiler and Libraries |
| NVIDIA Nsight Systems | CUDA Profiling Tool         |
| GCC/G++               | C/C++ Compilation           |

---

# 4. Problem Statement

To search an element inside a large array using CUDA parallel processing where multiple GPU threads simultaneously search different array elements. The application is profiled using NVIDIA Nsight Systems to analyze kernel execution, memory transfer, and GPU utilization.

---

# 5. Sequential Solution Logic with Diagram

## Sequential Linear Search Logic

1. Start from the first element of the array.
2. Compare each element with the search key.
3. If the key matches, return the index.
4. If end of array is reached, element is not found.

---

## Sequential Search Diagram

<img width="1122" height="1402" alt="ChatGPT Image May 9, 2026, 12_29_54 PM" src="https://github.com/user-attachments/assets/43a421b6-0e5b-4dea-8373-85c3d4b537a5" />


---

# 6. Parallel Approach with Diagram

## CUDA Parallel Linear Search Logic

1. Copy array from CPU memory to GPU memory.
2. Launch CUDA kernel with multiple threads.
3. Each GPU thread checks one array element simultaneously.
4. Matching thread stores the index.
5. Copy result back to CPU memory.

---

## Parallel CUDA Diagram

<img width="1198" height="1313" alt="ChatGPT Image May 9, 2026, 12_33_01 PM" src="https://github.com/user-attachments/assets/ddd533b2-58b4-419e-9120-69cd83c1877d" />


---

# 7. Code with Explanation

## CUDA Code

```cpp id="code1"
#include <iostream>
#include <cuda.h>

using namespace std;

__global__ void linearSearch(int *arr, int key, int *result, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        if (arr[idx] == key)
        {
            *result = idx;
        }
    }
}

int main()
{
    int n = 1024;
    int key = 786;

    int *h_arr = new int[n];

    for (int i = 0; i < n; i++)
    {
        h_arr[i] = i;
    }

    int *d_arr, *d_result;

    int result = -1;

    cudaMalloc((void**)&d_arr, n * sizeof(int));
    cudaMalloc((void**)&d_result, sizeof(int));

    cudaMemcpy(d_arr, h_arr, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_result, &result, sizeof(int), cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    linearSearch<<<blocksPerGrid, threadsPerBlock>>>(d_arr, key, d_result, n);

    cudaDeviceSynchronize();

    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    if (result != -1)
        cout << "Element found at index: " << result << endl;
    else
        cout << "Element not found" << endl;

    cudaFree(d_arr);
    cudaFree(d_result);

    delete[] h_arr;

    return 0;
}
```

---

## Code Explanation



| Function                  | Purpose                            |
| ------------------------- | ---------------------------------- |
| `__global__`              | Defines GPU kernel function        |
| `cudaMalloc()`            | Allocates memory on GPU            |
| `cudaMemcpy()`            | Transfers data between CPU and GPU |
| `blockIdx.x`              | Block number                       |
| `threadIdx.x`             | Thread number inside block         |
| `cudaDeviceSynchronize()` | Waits for GPU execution completion |



The following CUDA program performs parallel linear search on an array using GPU threads. The program uses CUDA kernels to execute the search operation in parallel and uses NVIDIA GPU resources for faster execution.

---

## Header Files

```cpp id="codeexp1"
#include <iostream>
#include <cuda.h>
```

### Explanation

| Header File | Purpose                                             |
| ----------- | --------------------------------------------------- |
| `iostream`  | Used for input and output operations                |
| `cuda.h`    | Provides CUDA functions and GPU programming support |

---

## Namespace

```cpp id="codeexp2"
using namespace std;
```

### Explanation

Allows use of standard C++ objects like `cout` without writing `std::`.

---

# CUDA Kernel Function

```cpp id="codeexp3"
__global__ void linearSearch(int *arr, int key, int *result, int n)
```

### Explanation

* `__global__` specifies that the function runs on the GPU.
* This function is called a CUDA kernel.
* Multiple GPU threads execute this function simultaneously.

### Parameters

| Parameter | Purpose                       |
| --------- | ----------------------------- |
| `arr`     | Array stored in GPU memory    |
| `key`     | Element to search             |
| `result`  | Stores index of found element |
| `n`       | Size of array                 |

---

# Thread Index Calculation

```cpp id="codeexp4"
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

### Explanation

This calculates the unique global index of each GPU thread.

### Components

| Variable      | Meaning                            |
| ------------- | ---------------------------------- |
| `blockIdx.x`  | Current block number               |
| `blockDim.x`  | Number of threads in one block     |
| `threadIdx.x` | Thread number inside current block |

### Example

If:

* `blockIdx.x = 1`
* `blockDim.x = 256`
* `threadIdx.x = 10`

Then:

```text id="codeexp5"
idx = 1 × 256 + 10 = 266
```

So thread processes `arr[266]`.

---

# Boundary Check

```cpp id="codeexp6"
if (idx < n)
```

### Explanation

Ensures threads do not access memory outside array bounds.

---

# Search Condition

```cpp id="codeexp7"
if (arr[idx] == key)
{
    *result = idx;
}
```

### Explanation

* Each thread checks one array element.
* If the element matches the search key:

  * thread stores the index in `result`.

---

# Main Function

```cpp id="codeexp8"
int main()
```

### Explanation

Program execution starts from `main()`.

---

# Array Size and Search Key

```cpp id="codeexp9"
int n = 1024;
int key = 786;
```

### Explanation

* `n` represents array size.
* `key` is the element to search.

---

# Host Array Creation

```cpp id="codeexp10"
int *h_arr = new int[n];
```

### Explanation

Allocates memory in CPU RAM (Host Memory).

---

# Array Initialization

```cpp id="codeexp11"
for (int i = 0; i < n; i++)
{
    h_arr[i] = i;
}
```

### Explanation

Stores values from `0` to `1023` in the array.

---

# GPU Memory Declaration

```cpp id="codeexp12"
int *d_arr, *d_result;
```

### Explanation

Pointers for memory stored on GPU (Device Memory).

---

# Result Initialization

```cpp id="codeexp13"
int result = -1;
```

### Explanation

* `-1` indicates element not found initially.

---

# GPU Memory Allocation

```cpp id="codeexp14"
cudaMalloc((void**)&d_arr, n * sizeof(int));
cudaMalloc((void**)&d_result, sizeof(int));
```

### Explanation

Allocates memory on GPU.

### Functions

| Function       | Purpose                        |
| -------------- | ------------------------------ |
| `cudaMalloc()` | Allocates memory on GPU device |

---

# Copy Data from CPU to GPU

```cpp id="codeexp15"
cudaMemcpy(d_arr, h_arr, n * sizeof(int), cudaMemcpyHostToDevice);
```

### Explanation

Transfers array data from CPU memory to GPU memory.

---

# Copy Initial Result to GPU

```cpp id="codeexp16"
cudaMemcpy(d_result, &result, sizeof(int), cudaMemcpyHostToDevice);
```

### Explanation

Copies initial result value (`-1`) to GPU.

---

# Threads Per Block

```cpp id="codeexp17"
int threadsPerBlock = 256;
```

### Explanation

Defines number of threads inside one CUDA block.

---

# Number of Blocks

```cpp id="codeexp18"
int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
```

### Explanation

Calculates required number of blocks.

### Example

```text id="codeexp19"
n = 1024
threadsPerBlock = 256

blocksPerGrid = 4
```

---

# Kernel Launch

```cpp id="codeexp20"
linearSearch<<<blocksPerGrid, threadsPerBlock>>>(d_arr, key, d_result, n);
```

### Explanation

Launches CUDA kernel on GPU.

### Syntax

```text id="codeexp21"
<<<Number of Blocks, Threads Per Block>>>
```

This creates:

* multiple blocks
* each containing multiple GPU threads

---

# GPU Synchronization

```cpp id="codeexp22"
cudaDeviceSynchronize();
```

### Explanation

Waits until all GPU threads complete execution.

---

# Copy Result Back to CPU

```cpp id="codeexp23"
cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
```

### Explanation

Transfers search result from GPU memory back to CPU memory.

---

# Output Display

```cpp id="codeexp24"
if (result != -1)
    cout << "Element found at index: " << result << endl;
else
    cout << "Element not found" << endl;
```

### Explanation

Displays:

* index if element found
* otherwise prints not found message

---

# Free GPU Memory

```cpp id="codeexp25"
cudaFree(d_arr);
cudaFree(d_result);
```

### Explanation

Releases GPU memory after execution.

---

# Delete Host Memory

```cpp id="codeexp26"
delete[] h_arr;
```

### Explanation

Frees CPU memory allocated using `new`.

---

# Program Workflow Summary

```text id="workflow2"
CPU Array Creation
        ↓
GPU Memory Allocation
        ↓
Copy Data CPU → GPU
        ↓
Launch CUDA Kernel
        ↓
Parallel Search on GPU
        ↓
Copy Result GPU → CPU
        ↓
Display Output
```

<img width="1683" height="935" alt="ChatGPT Image May 9, 2026, 02_05_01 AM" src="https://github.com/user-attachments/assets/0732bf96-d1e6-475a-b78e-e4af6ef383ed" />


---





---

# 8. Output 
<img width="559" height="92" alt="image" src="https://github.com/user-attachments/assets/64ad5c62-2e11-4486-a972-7cb8094e526c" />

<img width="1439" height="826" alt="Screenshot from 2026-05-09 01-46-58" src="https://github.com/user-attachments/assets/62649b53-9779-4d92-8336-cab3a7b29986" />




