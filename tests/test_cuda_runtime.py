import time
import torch
from immortal.cuda.runtime import CudaModule

SRC = r"""
extern "C" __global__ void vec_add(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx] * 2.0f;
    }
}
"""

def main():
    t0 = time.perf_counter()
    mod = CudaModule(SRC, name="test_vec_add.cu")
    t1 = time.perf_counter()
    k = mod.kernel("vec_add", "pppi")

    n = 1 << 20
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(a)

    grid = (n + 255) // 256
    k(grid, 256, a, b, out, n)
    torch.cuda.synchronize()
    max_err = (out - (a + 2.0 * b)).abs().max().item()
    assert max_err < 1e-5, f"max_err={max_err}"

    # Measure launch latency with tiny grid
    tiny = torch.zeros(256, device="cuda", dtype=torch.float32)
    for _ in range(100):
        k(1, 256, tiny, tiny, tiny, 256)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    iters = 5000
    for _ in range(iters):
        k(1, 256, tiny, tiny, tiny, 256)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    us = (t3 - t2) * 1e6 / iters
    print(f"PASS! NVRTC compile+load={(t1-t0)*1e3:.1f}ms | max_err={max_err:.2e} | launch_latency={us:.2f} us/call")

if __name__ == "__main__":
    main()
