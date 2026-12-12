"""Async LLM Serving simulator (vLLM/SGLang-style scheduler + GPU worker + async KV fetch)."""
import asyncio
import os
import sys
import torch


async def wait_remote_kv_store(delay_s: float):
    await asyncio.sleep(delay_s)


async def fetch_kv_cache(req_id: int, delay_s: float):
    await wait_remote_kv_store(delay_s)
    return req_id


async def handle_prefill_request(req_id: int):
    await fetch_kv_cache(req_id, 0.25)


async def decode_scheduler_loop(a: torch.Tensor, b: torch.Tensor):
    for step in range(15):
        _ = torch.matmul(a, b)
        _ = torch.nn.functional.silu(_)
        if step == 7:
            torch.cuda.synchronize()
            # Simulates scheduler stalled awaiting an async KV / tokenizer RPC -> GPU idle bubble!
            await fetch_kv_cache(999, 0.040)
        else:
            await asyncio.sleep(0.005)
    torch.cuda.synchronize()


async def main_async():
    torch.cuda.init()
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()

    t1 = asyncio.create_task(handle_prefill_request(101), name="req_prefill_101")
    t2 = asyncio.create_task(decode_scheduler_loop(a, b), name="decode_scheduler_batch7")
    await asyncio.gather(t1, t2)
    print(f"asyncio_serving_done pid={os.getpid()}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main_async())
