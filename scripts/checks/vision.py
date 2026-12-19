"""Which image sizes does a vision model take? Sends generated images of 1024, 2048 and 4032 px (a
12 MP phone photo) showing a number, at the model's fastest thinking level, and prints each answer or
error. Standard library only.

Usage: .venv/bin/python -I scripts/checks/vision.py <model> [base_url]"""
import base64
import struct
import sys
import time
import zlib

import openai

from sewshi.registry import load

model = sys.argv[1]
entry = load().models[model]
fastest = next(iter(entry.thinking.values()), {})  # thinking at length would only slow the check down
base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:9292/v1"
client = openai.OpenAI(base_url=base, api_key="none", timeout=1500, max_retries=0)
DIGITS = {"4": ["10001", "10001", "10001", "11111", "00001", "00001", "00001"],
          "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
          "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
          "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"]}


def png(width, height, text="4172"):
    """A white image with `text` in black 5x7 digits, about a third of the height tall."""
    cell = max(1, height // 3 // 7)
    left, top = (width - len(text) * 6 * cell) // 2, (height - 7 * cell) // 2
    rows = []
    for y in range(height):
        row = bytearray(b"\xff" * width)
        gy = (y - top) // cell
        if 0 <= gy < 7:
            for n, ch in enumerate(text):
                for gx, bit in enumerate(DIGITS[ch][gy]):
                    if bit == "1":
                        x0 = left + (n * 6 + gx) * cell
                        row[max(0, x0):max(0, min(width, x0 + cell))] = b"\x00" * (max(0, min(width, x0 + cell)) - max(0, x0))
        rows.append(b"\x00" + bytes(row))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))


for width, height in ((1024, 768), (2048, 1536), (4032, 3024)):
    url = "data:image/png;base64," + base64.b64encode(png(width, height)).decode()
    t = time.monotonic()
    try:
        r = client.chat.completions.create(model=model, max_tokens=entry.max_output, extra_body=fastest, messages=[
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "What number is written in this image? Reply with the number only."}]}])
        answer = (r.choices[0].message.content or "").strip()
        verdict = "correct" if "4172" in answer else f"WRONG (finish: {r.choices[0].finish_reason})"
        print(f"{width}x{height}: {time.monotonic() - t:.1f}s, {r.usage.prompt_tokens} prompt tokens, "
              f"{r.usage.completion_tokens} completion tokens, {verdict}: {answer[:60]!r}")
    except openai.APIError as error:
        print(f"{width}x{height}: refused after {time.monotonic() - t:.1f}s: {str(error)[:240]}")
