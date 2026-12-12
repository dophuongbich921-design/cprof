"""Workload that injects one rare 30ms GPU idle bubble mid-run to test Trigger Ring 2.0."""
import os
import sys
import time
import torch


def trigger_bubble_sleep():
    time.sleep(0.030)


def main():
    torch.cuda.init()
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()

    for i in range(60):
        c = torch.matmul(a, b)
        c = torch.relu(c)
        if i == 30:
            torch.cuda.synchronize()
            trigger_bubble_sleep()
    torch.cuda.synchronize()
    print(f"bubble_done pid={os.getpid()}", file=sys.stderr)


if __name__ == "__main__":
    main()
