"""Does a streamed tool call with a large argument stall the server? (vllm#69297 re-parsed streamed
arguments quadratically on some builds: 8 KB +17 s, 16 KB +72 s, blocking every other request.)

Usage: .venv/bin/python -I scripts/checks/toolstream.py <model> [kb] [base_url]
Compares a streamed and a non-streamed run of one write_file call with a <kb> KB argument, and probes
the model's /health every 0.5 s while streaming. A steady argument rate and fast probes mean no stall."""
import json
import sys
import threading
import time
import urllib.request

import openai

model = sys.argv[1]
kb = int(sys.argv[2]) if len(sys.argv) > 2 else 8
base = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:9292/v1"
client = openai.OpenAI(base_url=base, api_key="none", timeout=1500, max_retries=0)
WRITE = {"type": "function", "function": {"name": "write_file", "description": "Write text to a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
lines, i = [], 0
while sum(len(l) + 1 for l in lines) < kb * 1024:
    lines.append(f"{i:04d} the quick brown fox jumps over the lazy dog, entry {i * 7919 % 10007}")
    i += 1
text = "\n".join(lines)
messages = [{"role": "user", "content": f"Save the following text, exactly as given, to notes.txt with the write_file tool. Change nothing.\n\n{text}"}]
low_effort = {"chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False}}


def check(arguments):
    try:
        content = json.loads(arguments).get("content", "")
    except ValueError as e:
        return f"arguments are not JSON ({e})"
    return "content exact" if content.strip() == text.strip() else f"content differs ({len(content)} vs {len(text)} chars)"


t = time.monotonic()
r = client.chat.completions.create(model=model, tools=[WRITE], messages=messages, max_tokens=12000, extra_body=low_effort)
plain = time.monotonic() - t
call = (r.choices[0].message.tool_calls or [None])[0]
print(f"non-streamed: {plain:.1f}s, {r.usage.completion_tokens} tokens, {check(call.function.arguments) if call else 'no tool call'}")

probes, stop = [], threading.Event()


def probe():
    while not stop.wait(0.5):
        t0 = time.monotonic()
        try:
            urllib.request.urlopen(base.removesuffix("/v1") + f"/upstream/{model}/health", timeout=300).read()
        except OSError:
            pass
        probes.append(time.monotonic() - t0)


threading.Thread(target=probe, daemon=True).start()
start, arrivals, arguments = time.monotonic(), [], ""
for chunk in client.chat.completions.create(model=model, tools=[WRITE], messages=messages, max_tokens=12000, stream=True,
                                            extra_body=low_effort):
    for tc in (chunk.choices[0].delta.tool_calls or []) if chunk.choices else []:
        if tc.function and tc.function.arguments:
            arguments += tc.function.arguments
            arrivals.append((time.monotonic() - start, len(arguments)))
streamed = time.monotonic() - start
stop.set()
q = max(1, len(arrivals) // 4)
rate = lambda a, b: (b[1] - a[1]) / max(b[0] - a[0], 1e-6)
print(f"streamed: {streamed:.1f}s ({streamed - plain:+.1f}s vs non-streamed), {check(arguments) if arguments else 'no tool call'}")
if len(arrivals) > q:
    print(f"argument rate: first quarter {rate(arrivals[0], arrivals[q]):.0f} chars/s, last quarter {rate(arrivals[-q - 1], arrivals[-1]):.0f}")
print(f"/health while streaming: {len(probes)} probes, slowest {max(probes, default=0):.2f}s")
