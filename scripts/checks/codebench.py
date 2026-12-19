"""Decode speed on code-writing prompts, measured like `sewshi bench` (which uses prose prompts).

Usage: .venv/bin/python -I scripts/checks/codebench.py <model> [runs] [base_url]
Speculative decoding (MTP, DFlash, DSpark) speeds code up more than prose, so compare drafters on both."""
import statistics
import sys
import time

import openai

model = sys.argv[1]
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
base = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:9292/v1"
client = openai.OpenAI(base_url=base, api_key="none", timeout=1500, max_retries=0)
client.chat.completions.create(model=model, max_tokens=3, messages=[{"role": "user", "content": "hi"}])
PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache class with get, put, delete and resize "
            "methods, full type hints and docstrings, followed by unittest tests. Code only.",
    "edit": "Here is a function:\n\ndef total(xs):\n    t = 0\n    for x in xs:\n        t = t + x\n    return t\n\n"
            "Rewrite it to also accept an optional start value and a key function, keep it iterative, add a "
            "docstring and doctests, then show three example calls. Code only.",
}
for label, prompt in PROMPTS.items():
    speeds, ttfts = [], []
    for run in range(runs):
        start, first, usage = time.monotonic(), None, None
        stream = client.chat.completions.create(  # a unique first line defeats the prefix cache
            model=model, max_tokens=512, temperature=0.6, stream=True, stream_options={"include_usage": True},
            messages=[{"role": "user", "content": f"Run {run} at {time.time()}.\n{prompt}"}])
        for chunk in stream:
            usage = chunk.usage or usage
            if chunk.choices and first is None:
                delta = chunk.choices[0].delta
                if delta.content or getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None):
                    first = time.monotonic()
        ttfts.append(first - start)
        speeds.append((usage.completion_tokens - 1) / (time.monotonic() - first))
    print(f"{model} {label}: TTFT {statistics.median(ttfts):.2f}s, decode {statistics.median(speeds):.1f} tok/s "
          f"(median of {runs}, range {min(speeds):.1f}-{max(speeds):.1f})", flush=True)
