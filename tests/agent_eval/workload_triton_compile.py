"""Workload exercising BOTH custom @triton.jit AND torch.compile (TorchInductor) kernels."""
import os
import sys
import torch
import triton
import triton.language as tl


@triton.jit
def cprof_fused_silu_mul_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    y = tl.load(y_ptr + offsets, mask=mask).to(tl.float32)
    silu_x = x * tl.sigmoid(x)
    out = silu_x * y
    tl.store(out_ptr + offsets, out.to(tl.float16), mask=mask)


def run_custom_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    cprof_fused_silu_mul_kernel[grid](x, y, out, n, BLOCK_SIZE=1024, num_warps=4, num_stages=2)
    return out


@torch.compile
def compiled_norm_act(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    y = x * scale
    y = torch.nn.functional.gelu(y)
    return y + x


def main():
    torch.cuda.init()
    x = torch.randn(512, 2048, device="cuda", dtype=torch.float16)
    y = torch.randn(512, 2048, device="cuda", dtype=torch.float16)
    scale = torch.randn(2048, device="cuda", dtype=torch.float16)

    # Warmup (compiles both Triton & TorchInductor kernels into cache)
    for _ in range(3):
        _ = run_custom_triton(x, y)
        _ = compiled_norm_act(x, scale)
    torch.cuda.synchronize()

    # Timed steady-state iterations
    for _ in range(30):
        z = run_custom_triton(x, y)
        _ = compiled_norm_act(z, scale)
    torch.cuda.synchronize()
    print(f"triton_compile_done pid={os.getpid()}", file=sys.stderr)


if __name__ == "__main__":
    main()
