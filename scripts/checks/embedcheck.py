"""Does an embedding model's recipe give the right vectors, and what does it cost? Starts the registry's
exact vLLM container on a spare loopback port (not under llama-swap: run it while sewshi is down or the
model is unloaded), then measures start-up time and memory, checks the vectors against a reference in
transformers pooled the way the checkpoint's sentence-transformers files say (last token, mean or CLS,
normalized or not; cosine at least 0.999 is the bar), the
end-of-text token, `dimensions`, batch against one-by-one, a near-full-length and an over-long input,
a short input and an over-long one cut by `truncate_prompt_tokens` in one request (the #55427 hang), and
speed (a query, 32 ~350-token passages, an ~11K-token text, 8 batches at once). Prints a JSON report.

The reference needs torch and transformers, which sewshi's own environment does not have:
Usage: /path/to/torch-env/bin/python -I scripts/checks/embedcheck.py <alias> [--registry FILE] [--load-format F] [--port N]
(--registry: a copy of config/models.yaml holding a candidate recipe, so a new pin or image is checked
before the live entry changes.)"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sewshi import render  # noqa: E402
from sewshi.registry import load  # noqa: E402

CARD_QUERIES = ["What is the capital of China?", "Explain gravity"]  # Qwen3-Embedding's card example


def available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2


def docker(*args, check=True, alone=False):
    """docker through `sg` (sessions older than the docker group). alone=True runs it in a session of its
    own: a terminal hangup then cannot reach it (sg resets SIGHUP in the child that runs docker)."""
    return subprocess.run(["sg", "docker", "-c", shlex.join(["docker", *args])], check=check, capture_output=True,
                          text=True, start_new_session=alone)


class Server:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"

    def post(self, path, body, timeout=600):
        request = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode(errors="replace")

    def healthy(self):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=2) as response:
                return response.status == 200
        except Exception:
            return False

    def embed(self, alias, texts, **fields):
        status, reply = self.post("/v1/embeddings", {"model": alias, "input": texts, **fields})
        assert status == 200, (status, str(reply)[:300])
        rows = sorted(reply["data"], key=lambda row: row["index"])
        return [row["embedding"] for row in rows], reply["usage"]["prompt_tokens"]


def pooling(model):
    """How the checkpoint pools (lasttoken, mean or cls) and whether it normalizes, from its sentence-
    transformers files in the pinned snapshot; vLLM reads the same files."""
    from sewshi.registry import HF_CACHE
    snapshot = HF_CACHE / "hub" / f"models--{model.repo.replace('/', '--')}" / "snapshots" / model.revision
    try:
        config = json.loads((snapshot / "1_Pooling" / "config.json").read_text())
        modules = json.loads((snapshot / "modules.json").read_text())
    except (OSError, ValueError):
        raise SystemExit(f"{model.repo}: no sentence-transformers pooling files in {snapshot}; "
                         "this check cannot tell how to pool the reference") from None
    mode = config.get("pooling_mode") or next(
        (name for name in ("lasttoken", "mean", "cls") if config.get(
            {"lasttoken": "pooling_mode_lasttoken", "mean": "pooling_mode_mean_tokens",
             "cls": "pooling_mode_cls_token"}[name])), None)
    if mode not in ("lasttoken", "mean", "cls"):
        raise SystemExit(f"{model.repo}: pooling {mode or config} is not one this check reproduces")
    normalize = any("Normalize" in str(module.get("type", "")) for module in modules)
    return mode, normalize


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("alias")
    parser.add_argument("--load-format", help="try another loader (fastsafetensors), parity decides")
    parser.add_argument("--port", type=int, default=19400)
    parser.add_argument("--registry", help="a candidate copy of config/models.yaml (default: the live one)")
    args = parser.parse_args()
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    if missing:  # before the GPU run, not after it
        raise SystemExit(f"{', '.join(missing)} missing: run this with a Python that has torch and transformers, "
                         "e.g. /path/to/torch-env/bin/python -I scripts/checks/embedcheck.py <alias>")
    def leave(number, frame):  # a dropped SSH session still removes the container
        for later in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):  # a second hangup must not cut the cleanup
            signal.signal(later, signal.SIG_IGN)
        sys.exit(128 + number)

    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, leave)
    registry = load(args.registry) if args.registry else load()
    model = registry.embedding_models[args.alias]
    name = f"{model.container}-check"
    argv = render.docker_run(registry, model)[2:]  # without "docker run"
    argv[argv.index("--name") + 1] = name
    argv[argv.index("--label") + 1] = "sewshi.check=1"  # not sewshi.managed: llama-swap's unit leaves it alone
    argv[argv.index("-p") + 1] = f"127.0.0.1:{args.port}:8000"
    if args.load_format:
        argv += ["--load-format", args.load_format]
    server, report = Server(args.port), {"alias": model.alias, "load_format": args.load_format or "registry"}
    docker("rm", "-f", name, check=False)
    try:
        base, low, done = available(), [available()], threading.Event()

        def sample():  # the lowest MemAvailable until the measurements end, twice a second
            while not done.wait(0.5):
                low[0] = min(low[0], available())

        threading.Thread(target=sample, daemon=True).start()
        start = time.monotonic()
        docker("run", "-d", *argv)
        while not server.healthy():
            state = docker("inspect", "-f", "{{.State.Status}}", name, check=False).stdout.strip()
            if state not in ("running", "created") or time.monotonic() - start > 900:
                print(docker("logs", "--tail", "60", name, check=False).stderr[-4000:])
                raise SystemExit(f"{name}: {state or 'gone'} before it was healthy")
            time.sleep(0.5)
        report["startup_s"] = round(time.monotonic() - start, 1)
        time.sleep(30)
        report["memory_gib"] = {"available_before": round(base, 1), "resident": round(base - available(), 2),
                                "peak_while_starting": round(base - low[0], 2)}

        # The card's example: two queries (with the instruction) against two documents.
        queries = [model.query_prefix + query for query in CARD_QUERIES]
        documents = ["The capital of China is Beijing.",
                     "Gravity is a force that attracts two bodies towards each other. It gives weight to physical "
                     "objects and is responsible for the movement of planets around the sun."]
        vectors, _ = server.embed(model.alias, queries + documents)
        report["card_scores"] = [[round(dot(q, d), 4) for d in vectors[2:]] for q in vectors[:2]]
        report["length"] = len(vectors[0])
        report["norms"] = sorted({round(math.sqrt(dot(v, v)), 4) for v in vectors})
        status, tokens = server.post("/tokenize", {"model": model.alias, "prompt": "hello world"})
        report["tokenize_tail"] = tokens.get("tokens", [])[-2:] if status == 200 else f"{status}"
        allowed = model.shorter_vectors  # only where the recipe lets vLLM take `dimensions`
        if allowed:
            n = min(allowed) if isinstance(allowed, list) else min(256, model.dimensions // 2)
            short, _ = server.embed(model.alias, documents[:1], dimensions=n)
            head = vectors[2][:n]
            report[f"dimensions_{n}_vs_full_start"] = round(dot(short[0], head) / math.sqrt(dot(head, head)), 6)
        texts = ["short", "a somewhat longer sentence about the weather in Paris today",
                 " ".join(["lorem ipsum dolor sit amet"] * min(200, model.max_model_len // 8)), documents[1]]
        batch, _ = server.embed(model.alias, texts)
        alone = [server.embed(model.alias, [text])[0][0] for text in texts]
        report["batch_vs_alone_min_cosine"] = round(min(dot(a, b) for a, b in zip(batch, alone)), 6)
        long_text = "hello " * (model.max_model_len * 9 // 10)  # " hello" is one token
        t0 = time.monotonic()
        _, count = server.embed(model.alias, [long_text])
        report["long_input"] = {"tokens": count, "seconds": round(time.monotonic() - t0, 2)}
        report["over_long_status"] = server.post("/v1/embeddings", {"model": model.alias,
                                                                    "input": ["x " * (model.max_model_len + 100)]})[0]
        # A short input, then one cut to exactly max_model_len, in one request: vLLM <= 0.31 never answered.
        try:
            report["short_then_truncated_status"] = server.post("/v1/embeddings", {
                "model": model.alias, "input": ["short one", "x " * (model.max_model_len + 100)],
                "truncate_prompt_tokens": -1}, timeout=300)[0]
        except (TimeoutError, OSError) as error:  # the hang itself: say so and go on
            report["short_then_truncated_status"] = f"no answer in 300 s ({type(error).__name__})"
        report["chat_status"] = server.post("/v1/chat/completions", {
            "model": model.alias, "messages": [{"role": "user", "content": "hi"}]})[0]

        sentences = lambda n: " ".join(f"Meter M{j:04d} read {j * 7919 % 100000} litres on day {j % 31 + 1}."
                                       for j in range(n))
        speed = {}
        for label, make, runs in (
                ("query", lambda r: [f"{queries[0]} run {r} {time.time()}"], 30),
                ("batch32", lambda r: [f"Passage {i} of run {r} at {time.time()}. {sentences(17)}" for i in range(32)], 5),
                ("text11k", lambda r: [f"Run {r} at {time.time()}.\n"
                                       f"{sentences(min(560, model.max_model_len * 9 // 10 // 21))}"], 5)):
            times = []
            for r in range(runs):
                t0 = time.monotonic()
                _, count = server.embed(model.alias, make(r))
                times.append(time.monotonic() - t0)
            middle = sorted(times)[len(times) // 2]
            speed[label] = {"tokens": count, "median_s": round(middle, 4), "tok_per_s": round(count / middle)}
        counts, t0 = [], time.monotonic()
        threads = [threading.Thread(target=lambda i=i: counts.append(server.embed(
            model.alias, [f"Burst {i} passage {j} {time.time()}. {sentences(17)}" for j in range(32)])[1]))
            for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        speed["8_batches_at_once"] = {"tok_per_s": round(sum(counts) / (time.monotonic() - t0))}
        report["speed"] = speed
        done.set()
        references = queries + documents + [long_text, documents[1] * 200]  # ~29.5K and ~5.8K tokens
        served = server.embed(model.alias, references)[0]
    finally:  # the container must not outlive the check, whatever ended it
        removed = docker("rm", "-f", name, check=False, alone=True)
        if removed.returncode and "No such container" not in removed.stderr:  # gone already is fine
            print(f"could not remove {name}: run `docker rm -f {name}`", file=sys.stderr)
    print(json.dumps(report, indent=1), flush=True)  # the GPU run's numbers, before the reference can fail

    # The card's own code: last-token pooling of the final hidden state, then L2 normalization.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model.repo, revision=model.revision, padding_side="left")
    reference = AutoModel.from_pretrained(model.repo, revision=model.revision, dtype=torch.bfloat16).cuda().eval()
    mode, normalize = pooling(model)
    cosines = []
    with torch.no_grad():
        for text, theirs in zip(references, served):
            ids = tokenizer([text], return_tensors="pt", truncation=True, max_length=model.max_model_len).to("cuda")
            hidden = reference(**ids).last_hidden_state.float()  # one text, no padding
            pooled = {"lasttoken": hidden[:, -1], "cls": hidden[:, 0], "mean": hidden.mean(dim=1)}[mode]
            mine = (F.normalize(pooled, p=2, dim=1) if normalize else pooled)[0].cpu().tolist()
            # vLLM normalizes when the checkpoint does; compare directions either way
            cosines.append(round(dot(mine, theirs) / math.sqrt(dot(mine, mine) * dot(theirs, theirs)), 6))
    verdict = "PASS" if min(cosines) >= 0.999 and report["batch_vs_alone_min_cosine"] >= 0.999 else "FAIL"
    print(json.dumps({"reference_pooling": mode, "normalized": normalize, "cosine_vs_reference": cosines,
                      "verdict": verdict}, indent=1))


if __name__ == "__main__":
    main()
