"""Workload exercising CUDA Graph capture + replay for Capture-Time Attribution."""
import os
import sys
import torch


def decode_mlp_block(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    h = torch.matmul(x, w1)
    h = torch.nn.functional.silu(h)
    out = torch.matmul(h, w2)
    return out + x


def main():
    torch.cuda.init()
    x = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = decode_mlp_block(x, w1, w2)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = decode_mlp_block(x, w1, w2)

    for _ in range(40):
        g.replay()
    torch.cuda.synchronize()
    print(f"graph_replays=40 out_sum={static_out.sum().item():.2f} pid={os.getpid()}", file=sys.stderr)


if __name__ == "__main__":
    main()
