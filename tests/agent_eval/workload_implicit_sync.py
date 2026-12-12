"""Workload with a deliberate implicit sync (.item() + pageable HtoD) bug."""
import os
import sys
import torch


def bad_sync_helper(tensor: torch.Tensor) -> float:
    # Deliberate performance bug: .item() forces DtoH + cudaStreamSynchronize!
    val = tensor.sum().item()
    return float(val)


def run_step(x: torch.Tensor, w: torch.Tensor, fix: bool = False) -> torch.Tensor:
    y = torch.matmul(x, w)
    y = torch.relu(y)
    if not fix:
        # Deliberate pageable HtoD transfer + .item() sync stall
        cpu_bias = torch.randn(y.shape[1], dtype=y.dtype)
        y = y + cpu_bias.to(y.device)
        _ = bad_sync_helper(y)
    return y


def main():
    fix = "--fixed" in sys.argv
    torch.cuda.init()
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    w = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    for _ in range(5):
        _ = torch.matmul(x, w)
    torch.cuda.synchronize()

    for _ in range(25):
        _ = run_step(x, w, fix=fix)
    torch.cuda.synchronize()
    print(f"done fix={fix} pid={os.getpid()}", file=sys.stderr)


if __name__ == "__main__":
    main()
