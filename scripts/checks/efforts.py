"""Reasoning tokens per thinking level: does each level of a model really think less or more?

Usage: .venv/bin/python -I scripts/checks/efforts.py <model> [samples] [base_url]
Sends every level in the model's `thinking` map (config/models.yaml) on three prompts, 4 requests at a
time at the model's default temperature, each with a unique first line (no shared cached prefix)."""
import concurrent.futures as cf
import statistics
import sys
import uuid

import openai

from sewshi.registry import LEVELS, load

model = sys.argv[1]
samples = int(sys.argv[2]) if len(sys.argv) > 2 else 4
base = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:9292/v1"
client = openai.OpenAI(base_url=base, api_key="none", timeout=1500, max_retries=0)
PROMPTS = {"puzzle": ("How many pairs of positive integers 1<=x<=y<=50 satisfy 1/x+1/y=1/12? Reply with the count only.", "5"),
           "simple": ("What is the capital of France? Answer in one word.", "paris"),
           "code": ("Write a Python function that returns the n-th Fibonacci number iteratively. Code only.", "def ")}


def one(fields, prompt, want):
    r = client.chat.completions.create(model=model, max_tokens=16384, extra_body=fields,
                                       messages=[{"role": "user", "content": f"(request {uuid.uuid4().hex[:12]})\n{prompt}"}])
    details = getattr(r.usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details else None
    return reasoning if reasoning is not None else -1, want in (r.choices[0].message.content or "").lower()


levels = load().models[model].thinking or {"high": {}}
with cf.ThreadPoolExecutor(4) as pool:
    for name, (prompt, want) in PROMPTS.items():
        for level, fields in levels.items():
            results = list(pool.map(lambda _: one(fields, prompt, want), range(samples)))
            tokens = [t for t, _ in results]
            print(f"{name:6} {LEVELS[level]:6}: reasoning tokens median {statistics.median(tokens):6.0f} "
                  f"[{min(tokens)}-{max(tokens)}], none {sum(t == 0 for t in tokens)}/{samples}, "
                  f"correct {sum(ok for _, ok in results)}/{samples}", flush=True)
