"""Long-lived GPU worker started with `cprof run --dormant` for live `cprof attach` + SHM Trigger tests."""
import os
import sys
import time
import torch


def main():
    rank = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    inject_bubble = "--bubble" in sys.argv
    duration_s = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 6.0

    torch.cuda.init()
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    print(f"READY rank={rank} pid={os.getpid()}", flush=True)

    t0 = time.monotonic()
    bubbled = False
    while time.monotonic() - t0 < duration_s:
        c = torch.matmul(a, b)
        c = torch.nn.functional.gelu(c)
        if inject_bubble and not bubbled and (time.monotonic() - t0) > 1.2:
            torch.cuda.synchronize()
            time.sleep(0.035)
            bubbled = True
        else:
            time.sleep(0.002)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
