"""Strata configuration and monitoring, using the launcher's process and proxy layers."""

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path


def server_key(profile):
    return profile.get("upstream_key") or profile.get("strata", {}).get("api_key") or profile.get("env", {}).get("STRATA_API_KEY", os.environ.get("STRATA_API_KEY", ""))


def validate(profile):
    settings = profile.get("strata", {})
    if not isinstance(settings, dict):
        raise ValueError("Strata settings must be a JSON object")
    if any(k in settings for k in ("exe", "args", "cwd", "env", "log")):
        raise ValueError("Use the binary/argv/cwd/env fields; the launcher manages Strata logs")
    if not isinstance(profile.get("strata_python", ""), str) or "\0" in profile.get("strata_python", ""):
        raise ValueError("Strata Python must be a path string")
    if not isinstance(settings.get("tokenizer"), str) or not settings["tokenizer"]:
        raise ValueError("Strata requires a tokenizer directory; import its full configuration")
    if not isinstance(settings.get("lib_dirs", []), list) or not all(isinstance(x, str) for x in settings.get("lib_dirs", [])):
        raise ValueError("Strata lib_dirs must be an array of paths")
    env = settings.get("env", {})
    if not isinstance(env, dict) or any(not isinstance(k, str) or not k or "=" in k or "\0" in k or not isinstance(v, str) or "\0" in v for k, v in env.items()):
        raise ValueError("Strata env must map variable names to strings")
    port = settings.get("port", 8095)
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError("Strata port must be an integer from 1 to 65535")
    host = settings.get("host", "127.0.0.1")
    if not isinstance(host, str) or not host or "\0" in host:
        raise ValueError("Invalid Strata host")
    if not isinstance(settings.get("api_key", ""), str):
        raise ValueError("Strata api_key must be a string")
    if host not in ("127.0.0.1", "localhost", "::1") and not server_key(profile):
        raise ValueError("Strata requires an upstream API key when listening beyond loopback")
    if not isinstance(profile.get("opencode", {}), dict) or profile.get("opencode", {}).get("workers", 0) != 0:
        raise ValueError("Strata uses one inference slot; set OpenCode workers to 0")
    shared = profile.get("strata_shared_shard", {})
    if not isinstance(shared, dict):
        raise ValueError("Shared Strata shard must be an object")
    if shared:
        if not isinstance(shared.get("path"), str) or not shared["path"].strip() or "\0" in shared["path"]:
            raise ValueError("Shared Strata shard requires a file path")
        if not isinstance(shared.get("sha256"), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", shared["sha256"]):
            raise ValueError("共享分片需要目标模型 002 文件的完整 SHA-256（64 位十六进制）。")


def shared_shard_args(profile, directory):
    args = list(profile["argv"])
    shared = profile.get("strata_shared_shard")
    if not shared:
        return args
    validate(profile)

    def value(flag):
        result = ""
        for i, arg in enumerate(args):
            if arg == flag:
                result = args[i + 1] if i + 1 < len(args) else ""
            elif arg.startswith(flag + "="):
                result = arg.split("=", 1)[1]
        return result

    cwd = Path(profile.get("cwd") or ".").resolve()
    native = (cwd / Path(value("--native")).expanduser()).absolute()
    if not native.name.endswith("-00001-of-00002.gguf") or not native.is_file():
        raise ValueError("共享分片要求模型路径指向已下载的 -00001-of-00002.gguf 文件。")
    if "--no-ple" in args:
        raise ValueError("共享 n-gram 分片不能与 --no-ple 同时使用。")
    source = (cwd / Path(shared["path"]).expanduser()).resolve()
    if not source.is_file():
        raise ValueError("共享分片不存在：" + str(source))
    target = native.with_name(native.name[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf")
    if os.path.lexists(target) and not (target.is_file() and os.path.samefile(source, target)):
        raise ValueError("模型目录已存在独立的 002 文件，未覆盖：" + str(target) + "。请选择该文件作为共享源，或先整理重复副本。")
    if source.stat().st_dev != target.parent.stat().st_dev:
        raise ValueError("共享文件与模型 001 必须位于同一磁盘卷，以便使用不占额外容量的硬链接。")

    def fingerprint():
        s = source.stat()
        return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]

    before = fingerprint()
    expected = shared["sha256"].lower()
    cache_dir = Path(directory) / "shared-shards"
    cache = cache_dir / (hashlib.sha256(str(source).encode()).hexdigest() + ".json")
    try:
        previous = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    if not isinstance(previous, dict) or previous.get("stat") != before or previous.get("sha256") != expected:
        digest = hashlib.sha256()
        with source.open("rb") as file:
            for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if fingerprint() != before:
            raise ValueError("共享分片在校验期间发生变化，请等下载完成后重试。")
        if digest.hexdigest() != expected:
            raise ValueError("共享分片 SHA-256 不匹配，未创建链接或启动模型。")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(path=str(source), stat=before, sha256=expected)), encoding="utf-8")
    if not os.path.lexists(target):
        try:
            os.link(source, target)
        except OSError as exc:
            raise ValueError("无法创建共享分片硬链接；请使用支持硬链接的同一磁盘卷：" + str(exc)) from exc
    if not os.path.samefile(source, target):
        raise ValueError("共享分片链接检查失败，未启动模型。")

    # Use the companion's spelling so Strata does not scan one shard twice.
    result = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg in ("--native", "--ple-gguf"):
            skip = True
        elif not arg.startswith(("--native=", "--ple-gguf=")):
            result.append(arg)
    return result + ["--native", str(native), "--ple-gguf", str(target)]


def environment(profile):
    env = {**os.environ, **profile.get("env", {})}
    if profile.get("backend") == "strata":
        settings = profile.get("strata", {})
        env.update(settings.get("env", {}))
        cwd = Path(profile.get("cwd") or ".")
        directories = [str((cwd / p).resolve()) for p in settings.get("lib_dirs", [])]
        if directories:
            key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            env[key] = os.pathsep.join(directories + ([env[key]] if env.get(key) else []))
    return env


def server_invocation(profile, directory):
    cwd = Path(profile.get("cwd") or ".").resolve()
    server_root = cwd
    entry = ["-m", "serve.server"]
    if not (cwd / "serve/server.py").is_file():
        server_root = cwd / "terminal"
        script = server_root / "serve/server.py"
        if not script.is_file():
            raise ValueError("Strata working directory must contain serve/server.py or terminal/serve/server.py")
        entry = [str(script)]
    if profile.get("strata_python"):
        python = cwd / Path(profile["strata_python"]).expanduser()
    else:
        python = server_root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    python = python.resolve()
    if not python.is_file():
        raise ValueError("Strata Python not found: " + str(python))
    path = Path(directory).resolve() / "strata" / hashlib.sha256(profile["id"].encode()).hexdigest()[:16]
    settings = profile["strata"]
    file = path / "server.json"
    cmd = [str(python), "-u", *entry, "--engine", "strata", "--config", str(file),
           "--host", settings.get("host", "127.0.0.1"), "--port", str(settings.get("port", 8095))]
    return cmd, file


def command(profile, directory):
    cmd, file = server_invocation(profile, directory)
    path = file.parent
    cwd = Path(profile.get("cwd") or ".").resolve()
    args = shared_shard_args(profile, directory)
    path.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(profile["strata"])
    config.update(exe=str((cwd / profile["binary"]).expanduser().resolve()), args=args,
                  cwd=str(cwd), env=dict(profile.get("env", {})), log=str(path / "engine.log"))
    config.setdefault("host", "127.0.0.1")
    config.setdefault("port", 8095)
    if profile.get("upstream_key"):
        config["api_key"] = profile["upstream_key"]
    temporary = path / "server.json.tmp"
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(file)
    env = environment(profile)
    env.setdefault("STRATA_REQUEST_LINES", "1")
    if server_key(profile):
        env["STRATA_API_KEY"] = server_key(profile)
    return cmd, env


def read_sample(target, fetch):
    health = json.loads(fetch(target, "/health")[0])
    if health.get("service") != "strata":
        raise ValueError("This profile expects a Strata HTTP server")
    data = json.loads(fetch(target, "/metrics")[0])
    engine, live, totals = (data.get(k, {}) for k in ("engine", "live", "totals"))

    def numeric(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def rate(tokens, milliseconds):
        return tokens * 1000 / milliseconds if numeric(tokens) and numeric(milliseconds) and milliseconds > 0 else None

    active = live.get("state") in ("reading", "generating")
    metrics = {"requests_processing": int(active), "requests_deferred": live.get("queued", 0)}
    for name, key in (("prompt_tokens_cached_total", "reused"), ("tokens_predicted_total", "output_tokens"),
                      ("spec_decode_num_draft_tokens_total", "drafts_offered"),
                      ("spec_decode_num_accepted_tokens_total", "drafts_accepted")):
        if numeric(totals.get(key)):
            metrics[name] = totals[key]
    prompt, cached = totals.get("prompt_tokens"), totals.get("reused")
    if numeric(prompt) and numeric(cached) and prompt >= cached:
        metrics["prompt_tokens_total"] = prompt - cached
    metrics["predicted_tokens_seconds"] = live.get("tok_s") if active else rate(totals.get("output_tokens"), totals.get("decode_ms"))
    metrics["prompt_tokens_seconds"] = live.get("prefill_tok_s_mean") if active else rate(metrics.get("prompt_tokens_total"), totals.get("prompt_ms"))
    metrics = {k: v for k, v in metrics.items() if numeric(v)}
    slot = dict(id=0, n_ctx=engine.get("max_context", health.get("max_context")), is_processing=active)
    if active:
        generated, prompt = live.get("generated"), live.get("prompt_tokens")
        if numeric(totals.get("requests")):
            slot["id_task"] = totals["requests"]
        used = live.get("prompt_read") if live.get("state") == "reading" else prompt + generated if numeric(prompt) and numeric(generated) else None
        if numeric(used):
            slot["n_prompt_tokens"] = used
        processed = live.get("prompt_read") if live.get("state") == "reading" else prompt
        if numeric(processed):
            slot["n_prompt_tokens_processed"] = processed
        if numeric(generated):
            next_token = {"n_decoded": generated}
            if numeric(live.get("max_tokens")):
                next_token["n_remain"] = max(0, live["max_tokens"] - generated)
            slot["next_token"] = [next_token]
    return dict(state="ready" if health.get("loaded", True) else "unloaded", backend="strata", metrics=metrics,
                slots=[slot] if health.get("loaded", True) else [], errors={}, model=engine.get("model", health.get("model", "")),
                process_start=totals.get("since"), props={"total_slots": 1, "default_generation_settings": {"n_ctx": slot["n_ctx"]}},
                engine={k: engine[k] for k in ("version", "engine", "images", "kv", "max_context", "pool_workers", "mtp_max", "spec_min_p", "pcie_frac", "expert_cache_mib") if k in engine})
