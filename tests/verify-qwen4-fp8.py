"""Run the generated Qwen4 checkpoint through the native server. Requires three CUDA GPUs."""
import argparse
from array import array
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
from pathlib import Path
import socket
import struct
import subprocess
import time
import tempfile
import urllib.error
import urllib.request
import zlib


def image_uri(rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\x00" + bytes(rgb)*64)*64)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


@contextmanager
def serving(args, label, model, extra, parallel=1):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}"+path,
            data=None if body is None else json.dumps(body).encode(), headers={"Content-Type":"application/json"})
        with http.open(req, timeout=90) as response:
            if body and body.get("stream"):
                first = None
                tokens = []
                for line in response:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if event.get("tokens"):
                        first = first or time.perf_counter()
                        tokens.extend(event["tokens"])
                    if event.get("stop"):
                        if not first or len(tokens) != event["tokens_predicted"]:
                            raise RuntimeError("Incomplete token stream")
                        return tokens, first, event.get("timings", {})
                raise RuntimeError("Missing final stream event")
            return json.load(response)
    log = args.directory / (label + ".log")
    command = [str(args.server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "-c", "512", "-b", "128", "-ub", "64", "-np", str(parallel), "-t", "4", "--no-warmup", *extra]
    with log.open("wb") as out:
        p = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic()+100
            while time.monotonic() < deadline:
                if p.poll() is not None:
                    raise RuntimeError(log.read_text("utf8", errors="replace")[-3000:])
                try:
                    if request("/health").get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.15)
            else:
                raise TimeoutError(label)
            yield request
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=15)


def verify_parallel(args, target, devices, cache_opts):
    prompts = ["agent task " + str(i) + ": " + "winter river " * (1 + i % 4) for i in range(8)]
    expected = {}
    report = []
    suffix = "-cache" if args.parallel_cache else ""
    if args.parallel_spec:
        suffix += "-" + args.parallel_spec
    for count in sorted({1, *args.parallel}):
        label = f"parallel-{count}" + suffix
        opts = devices + ["--cont-batching", "--kv-unified", "--metrics"]
        if args.parallel_cache and count != 1:
            opts += cache_opts
        if args.parallel_spec and count != 1:
            opts += ["--spec-type", "draft-" + args.parallel_spec]
            if args.parallel_spec == "dflash2":
                opts += ["-md", str(args.draft), "--spec-draft-n-max", "7", "-fa", "on"]
        with serving(args, label, target, opts, count) as request, ThreadPoolExecutor(count) as pool:
            def generate(i):
                started = time.perf_counter()
                tokens, first, timings = request("/completion", {"prompt": prompts[i], "temperature": 0, "n_predict": 12,
                    "ignore_eos": True, "cache_prompt": False, "stream": True, "return_tokens": True})
                assert len(tokens) == 12
                if count == 1:
                    expected[i] = tokens
                assert tokens == expected[i], (label, i, tokens, expected[i])
                return (first - started) * 1000, timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)

            list(pool.map(generate, range(len(prompts))))
            for _ in range(args.rounds):
                start = time.perf_counter()
                samples = list(pool.map(generate, range(len(prompts))))
                elapsed = time.perf_counter() - start
                ttft = sorted(t for t, _, _ in samples)
                drafted = sum(n for _, n, _ in samples)
                if count != 1 and args.parallel_spec:
                    assert drafted > 0, "No speculative tokens were generated"
                row = dict(slots=count, requests=len(ttft), output_tokens=12*len(ttft), elapsed=elapsed,
                           tokens_per_second=12*len(ttft)/elapsed, ttft_ms=ttft, drafted=drafted,
                           accepted=sum(n for _, _, n in samples), p95_ttft_ms=ttft[math.ceil(0.95*len(ttft)) - 1])
                report.append(row)
                print(label, round(row["tokens_per_second"], 2), "tok/s")
                (args.directory / f"parallel-{args.quant}{suffix}.json").write_text(json.dumps(report, indent=2))


def run(args):
    path = args.directory
    target = path / f"text-{args.quant}.gguf"
    single = ["--device", "CUDA0", "-ngl", "99"]
    three = ["--device", "CUDA0,CUDA1,CUDA2", "--split-mode", "layer", "--tensor-split", "1,1,1", "-ngl", "99"]
    budget = 2 if args.quant == "fp8" else 1
    cache_opts = ["--moe-cache", ",".join(f"CUDA{i}={budget}" for i in range(3)), "--moe-cache-trace"]
    if args.parallel:
        verify_parallel(args, target, three, cache_opts)
        if not args.cases:
            return
    vision_opts = ["--mmproj",str(path/"vision.gguf"),"--image-min-tokens","4","--image-max-tokens","16"]
    cases = {"reference": (path/"text.gguf", ["--device","none","-ngl","0","--no-op-offload"]),
             "cpu": (target, ["--device","none","-ngl","0","--no-op-offload"]),
             "single": (target, single), "three": (target, three),
             "cache": (target, three + cache_opts),
             "cpu-share": (target, three + ["-cmoe","--moe-cache-mib","8","--moe-cache-cpu-share","0.5"]),
             "mtp": (target, three + ["--spec-type","draft-mtp"]),
             "dflash2": (target, three + ["--spec-type", "draft-dflash2", "--spec-draft-model", str(args.draft),
                                         "--spec-draft-n-max", "7", "--flash-attn", "on"]),
             "nvfp4-kv": (target, three + ["-ctk", "nvfp4", "-ctv", "nvfp4", "-fa", "on"]),
             "int4-kv": (target, three + ["-ctk", "q4_1", "-ctv", "q4_1", "-fa", "on"]),
             "vision": (target, three + vision_opts),
             "vision-mtp-cache": (target, three + cache_opts + vision_opts + ["--spec-type","draft-mtp"])}
    prompt = " clouds and water wind clouds and water over land"
    if not args.draft:
        del cases["dflash2"]
    default_cases = [label for label in cases if not label.endswith("-kv")]
    for label in args.cases or default_cases:
        model, opts = cases[label]
        with serving(args,label,model,opts) as request:
            if label.startswith("vision"):
                scores = []
                timings = []
                for color in ((255,0,0),(0,0,255)):
                    content = [{"type":"image_url","image_url":{"url":image_uri(color)}},
                               {"type":"text","text":" color"}]
                    res = request("/v1/chat/completions", {"messages":[{"role":"user","content":content}],
                        "temperature":0,"max_tokens":12,"logprobs":True,"top_logprobs":10})
                    scores.append(res["choices"][0]["logprobs"])
                    timings.append(res.get("timings", {}))
                top = [{p["id"]:p["logprob"] for p in v["content"][0]["top_logprobs"]} for v in scores]
                common = top[0].keys() & top[1].keys()
                assert top[0].keys() != top[1].keys() or any(abs(top[0][i]-top[1][i]) > 1e-5 for i in common)
                if label == "vision-mtp-cache":
                    assert all(t.get("draft_n",0) > 0 for t in timings), timings
                result = {"image_logprobs":scores,"timings":timings}
            else:
                result = request("/completion", {"prompt":prompt,
                    "temperature":0, "n_predict":12, "ignore_eos":True, "n_probs":16,"cache_prompt":False})
                assert len(result["completion_probabilities"]) == 12
                if label.endswith("-kv"):
                    assert all(math.isfinite(step["logprob"]) for step in result["completion_probabilities"])
                elif label != "reference" and (path/"reference.json").exists():
                    ref = json.loads((path/"reference.json").read_text(encoding="utf8"))
                    expected = [step["id"] for step in ref["completion_probabilities"]]
                    assert [step["id"] for step in result["completion_probabilities"]] == expected, label
                if label in ("mtp", "dflash2"):
                    assert result["timings"].get("draft_n",0) > 0, result["timings"]
                if label == "cache":
                    result["second_request"] = request("/completion", {"prompt":" winter river and sky",
                        "temperature":0,"n_predict":12,"ignore_eos":True,"cache_prompt":False})
                    stats = result["second_request"]["moe_cache"]
                    assert {s["device"] for s in stats if s["hits"] and s["misses"]} == {"CUDA0","CUDA1","CUDA2"}
                    assert any(s["miss_bytes"] > s["host_bytes"] for s in stats), "expected at least one reload"
            (path/(label+".json")).write_text(json.dumps(result, indent=2), encoding="utf8")
            print(label, "OK", flush=True)
    if args.debug:
        steps = json.loads((path/"reference.json").read_text(encoding="utf8"))["completion_probabilities"]
        errors = {}
        with tempfile.TemporaryDirectory(dir=path) as tmp:
            for step in steps:
                for label in ("reference", "cpu", "single", "three", "cache", "cpu-share"):
                    model, opts = cases[label]
                    command = [str(args.debug), "-m", str(model), "-p", prompt, "-c", "512", "-t", "4",
                               "--tensor-filter", "^$", "--save-logits", "--logits-output-dir", tmp, *opts]
                    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
                    scores = array("f")
                    scores.frombytes((Path(tmp)/("llamacpp-"+model.stem+".bin")).read_bytes())
                    assert scores and all(math.isfinite(x) for x in scores), label
                    if label == "reference":
                        expected = scores
                    else:
                        assert len(scores) == len(expected)
                        error = max(abs(a-b) for a,b in zip(scores,expected))
                        assert error < 0.006, (label, error)
                        errors.setdefault(label, []).append(error)
                prompt += bytes(step["bytes"]).decode("utf8")
        (path/"logit-errors.json").write_text(json.dumps(errors,indent=2),encoding="utf8")
        print("Full vocabulary max absolute errors:", {label:max(e) for label,e in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--debug", type=Path, help="Check the full vocabulary at every generated prefix with llama-debug")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--draft", type=Path, help="DFlash2 draft GGUF")
    parser.add_argument("--quant", choices=["fp8", "nvfp4", "int4"], default="fp8")
    parser.add_argument("--parallel", type=int, choices=[1, 2, 4, 8], nargs="+")
    parser.add_argument("--parallel-cache", action="store_true")
    parser.add_argument("--parallel-spec", choices=["dflash2", "mtp"])
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if (args.parallel_spec == "dflash2" or "dflash2" in (args.cases or [])) and not args.draft:
        parser.error("DFlash2 requires --draft")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    run(args)
