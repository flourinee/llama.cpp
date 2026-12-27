"""Verify a real llama-server using an explicitly provided small GGUF model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import http.client
import json
import os
from pathlib import Path
import socket
import re
import time
import threading

from app import Application
from core import dumps, fetch
from worker_mcp import Bridge


def wait_for(check, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.1)
    raise TimeoutError("Verification condition was not met")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multi-gpu", action="store_true", help="Also verify CUDA1+CUDA0 main and CUDA2 workers with the small fixture")
    parser.add_argument("--worker-control", action="store_true", help="Verify worker tools while a real CPU main response is streaming")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        upstream_port = sock.getsockname()[1]
    app = Application(args.output / "data", admin_port=0, api_port=0)
    app.start()
    report = dict(binary=str(args.binary.resolve()), model=str(args.model.resolve()), checks={})
    def call(path, payload, expected_status=200):
        conn = http.client.HTTPConnection("127.0.0.1", app.api.server_port, timeout=90)
        conn.request("POST", path, dumps(payload).encode(), {"Authorization": "Bearer " + key["token"], "Content-Type": "application/json"})
        response = conn.getresponse()
        code, request_id, body = response.status, response.getheader("X-Launcher-Request-Id"), response.read()
        conn.close()
        if code != expected_status:
            raise AssertionError(f"{path}: HTTP {code}: {body[:1000]!r}")
        def ledger():
            rows = app.store.rows({"key_id": key["id"]})
            return next((r for r in rows if r["id"] == request_id and r["state"] != "pending"), None)
        return body, wait_for(ledger)
    try:
        config = app.store.config()
        profile = config["profiles"][0]
        profile.update(name="Native CPU verification", binary=str(args.binary.resolve()), argv=["--model", str(args.model.resolve()), "--host", "127.0.0.1", "--port", str(upstream_port), "--device", "none", "--gpu-layers", "0", "--fit", "off", "--ctx-size", "128", "--parallel", "1", "--threads", "2", "--batch-size", "64", "--ubatch-size", "64", "--metrics", "--slots", "--context-shift", "--alias", "launcher-check"])
        config["prices"] = {"launcher-check": dict(input="2", cached="0.5", output="6", currency="CNY")}
        app.store.save(config)
        help_data = app.manager.help(profile)
        aliases = {a for option in help_data["options"] for a in option["aliases"]}
        assert {"--model", "--ctx-size", "--port", "--metrics"}.issubset(aliases)
        report["checks"]["parameter_catalog"] = dict(groups=len(help_data["options"]), aliases=len(aliases))
        (args.output / "help.json").write_text(dumps(help_data), encoding="utf-8")
        key = app.store.create_key("native-verification")
        app.manager.start("default")
        def ready():
            state = app.manager.state()
            if state["state"] == "exited":
                raise AssertionError("llama-server exited: " + str(state.get("exit_code")))
            return state if state["state"] == "ready" else None
        wait_for(ready)
        report["checks"]["start"] = True
        expected_input = None
        for streaming in (False, True, True):
            body, row = call("/v1/chat/completions", dict(model="launcher-check", messages=[dict(role="user", content="Hello")], max_tokens=8, temperature=0, stream=streaming, stream_options={"include_usage": True}, cache_prompt=True))
            if streaming:
                frames = [json.loads(line[5:].strip()) for line in body.splitlines() if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"]
                usage = next(frame["usage"] for frame in reversed(frames) if frame.get("usage"))
            else:
                usage = json.loads(body)["usage"]
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            assert row["state"] == "complete", row
            assert (row["input_tokens"], row["cached_tokens"], row["output_tokens"]) == (usage["prompt_tokens"], cached, usage["completion_tokens"])
            expected = (Decimal(usage["prompt_tokens"] - cached) * 2 + Decimal(cached) * Decimal("0.5") + Decimal(usage["completion_tokens"]) * 6) / 1000000
            assert Decimal(row["cost"]) == expected
            expected_input = usage["prompt_tokens"]
            report["checks"].setdefault("chat_requests", []).append({k: row[k] for k in ("state", "input_tokens", "cached_tokens", "output_tokens", "cost", "ttft_ms")})
        assert expected_input > 0
        target, _ = app.manager.upstream()
        capacity = json.loads(fetch(target, "/slots")[0])[0]["n_ctx"]
        generation = capacity + 32 - 80
        body, row = call("/completion", dict(model="launcher-check", prompt=[10] * 80, n_predict=generation, temperature=0, ignore_eos=True, cache_prompt=False))
        value = json.loads(body)
        assert value["tokens_predicted"] == generation, value
        slots = json.loads(fetch(target, "/slots")[0])
        slot = slots[0]
        assert slot["n_prompt_tokens"] < slot["n_ctx"]
        assert value["tokens_evaluated"] + value["tokens_predicted"] > slot["n_ctx"]
        report["checks"]["context_shift"] = dict(capacity=slot["n_ctx"], current=slot["n_prompt_tokens"], request_input=value["tokens_evaluated"], request_output=value["tokens_predicted"], ledger_state=row["state"])
        assert row["state"] == "complete"
        snapshot = wait_for(lambda: app.manager.state() if app.manager.state().get("metrics", {}).get("tokens_predicted_total", 0) >= generation + 24 else None)
        report["checks"]["metrics"] = snapshot["metrics"]
        assert snapshot["slots"][0]["n_prompt_tokens"] == slot["n_prompt_tokens"]
        app.manager.stop()
        app.manager.start("default")
        wait_for(ready)
        report["checks"]["restart"] = True
        app.manager.stop()
        profile["argv"].remove("--ctx-size")
        profile["argv"].remove("128")
        app.store.save(config)
        app.manager.start("default")
        wait_for(ready)
        target, _ = app.manager.upstream()
        slots = json.loads(fetch(target, "/slots")[0])
        models = json.loads(fetch(target, "/v1/models")[0])
        training_context = models["data"][0]["meta"]["n_ctx_train"]
        assert slots[0]["n_ctx"] == training_context
        assert "--ctx-size" not in app.manager.process.args
        report["checks"]["engine_defaults"] = dict(context_argument_omitted=True, actual_context=slots[0]["n_ctx"], model_context=training_context)
        if args.worker_control:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                worker_port = sock.getsockname()[1]
            config = app.store.config()
            config["profiles"].append(dict(id="controlled-worker", name="CPU worker", binary=str(args.binary.resolve()), cwd=str(args.binary.resolve().parent), argv=["--model", str(args.model.resolve()), "--alias", "controlled-worker", "--host", "127.0.0.1", "--port", str(worker_port), "--device", "none", "--gpu-layers", "0", "--ctx-size", "512", "--parallel", "1", "--threads", "2", "--metrics", "--slots"], env={}, api_models=["controlled-worker"]))
            config["agents"] = {"translator": "controlled-worker", "reviewer": "controlled-worker", "main-reference": "default"}
            config["agent_options"] = {}
            app.manager.save(config)
            control_key = app.store.create_key("native-worker-control", manage_workers=True)
            key_env = "LLAMA_DESK_NATIVE_TEST_KEY"
            previous = os.environ.get(key_env)
            os.environ[key_env] = control_key["token"]
            bridge = Bridge(app.api_url, key_env, 30)
            main_process = app.manager.process
            try:
                bridge.call_tool("worker_start", {"role": "translator"})
                wait_for(lambda: app.manager.state("controlled-worker")["state"] == "ready")
                call("/v1/chat/completions", dict(model="launcher-check", messages=[dict(role="user", content="Hello")], max_tokens=8, ignore_eos=True, temperature=0, cache_prompt=True))
                started = threading.Event()
                def main_stream():
                    conn = http.client.HTTPConnection("127.0.0.1", app.api.server_port, timeout=90)
                    conn.request("POST", "/v1/chat/completions", dumps(dict(model="launcher-check", messages=[dict(role="user", content="Hello")], max_tokens=8192, ignore_eos=True, temperature=0, cache_prompt=True, stream=True, stream_options={"include_usage": True})), {"Authorization": "Bearer " + key["token"], "Content-Type": "application/json"})
                    response = conn.getresponse()
                    assert response.status == 200
                    usage, done = None, False
                    try:
                        while line := response.readline():
                            if not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                done = True
                                continue
                            event = json.loads(data)
                            if any(c.get("delta", {}).get("content") for c in event.get("choices", [])):
                                started.set()
                            if event.get("usage"):
                                usage = event["usage"]
                        return usage, done
                    finally:
                        conn.close()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(main_stream)
                    assert started.wait(10)
                    stopped = bridge.call_tool("worker_stop", {"role": "reviewer"})
                    assert stopped["state"] == "stopped" and not future.done()
                    launched = bridge.call_tool("worker_start", {"role": "translator"})
                    assert launched["state"] in ("loading", "ready") and not future.done()
                    usage, done = future.result(timeout=90)
                assert done and usage["completion_tokens"] == 8192
                assert app.manager.process is main_process and main_process.poll() is None
                _, cached = call("/v1/chat/completions", dict(model="launcher-check", messages=[dict(role="user", content="Hello")], max_tokens=8, ignore_eos=True, temperature=0, cache_prompt=True))
                assert cached["cached_tokens"] > 0
                bridge.call_tool("worker_stop", {"role": "translator"})
                report["checks"]["worker_control"] = dict(main_pid=main_process.pid, main_pid_unchanged=True, main_stream_completed=True, main_output_tokens=usage["completion_tokens"], main_cache_tokens_after_worker_controls=cached["cached_tokens"], shared_roles=stopped["affected_roles"], worker_stopped=True)
            finally:
                if previous is None:
                    os.environ.pop(key_env, None)
                else:
                    os.environ[key_env] = previous
        if args.multi_gpu:
            app.manager.stop()
            config = app.store.config()
            config["profiles"] = []
            ports = set()
            devices = {"main": ["CUDA1", "CUDA0"], "code": ["CUDA2"], "research": ["CUDA2"]}
            for role, selected_devices in devices.items():
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                assert port not in ports
                ports.add(port)
                argv = ["--model", str(args.model.resolve()), "--host", "127.0.0.1", "--port", str(port), "--alias", "t10-" + role, "--device", ",".join(selected_devices), "--split-mode", "layer" if role == "main" else "none", "--gpu-layers", "all", "--ctx-size", "512", "--parallel", "1", "--fit", "off", "--threads", "2", "--batch-size", "64", "--ubatch-size", "64", "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--metrics", "--slots"]
                if role == "main":
                    argv += ["--tensor-split", "1,1"]
                argv += ["--log-verbosity", "4"]
                config["profiles"].append(dict(id=role, name="GPU " + role, binary=str(args.binary.resolve()), cwd=str(args.binary.resolve().parent), argv=argv, env={}, api_models=["t10-" + role]))
            config.update(selected="main", default_profile="main", agents=dict(code="code", research="research"))
            app.manager.save(config)
            started = app.manager.deployment()
            assert not started["errors"], started
            wait_for(lambda: all(x["state"] == "ready" for x in app.manager.state()["instances"]))
            gpu_report = dict(devices=devices, buffers={}, requests=[])
            report["checks"]["multi_gpu"] = gpu_report
            for role, selected_devices in devices.items():
                logs = app.manager.state(role)["logs"]
                buffers = [x["text"] for x in logs if "model buffer size" in x["text"] and "CUDA" in x["text"]]
                actual = {match[1] for line in buffers if (match := re.search(r"(CUDA\d+)\s+model buffer size", line))}
                assert actual == set(selected_devices), (role, actual, buffers)
                gpu_report["buffers"][role] = buffers
            def query(role):
                body, row = call("/v1/chat/completions", dict(model="t10-" + role, messages=[dict(role="user", content="Hello")], max_tokens=8, ignore_eos=True, temperature=0))
                value = json.loads(body)
                assert row["profile"] == role and row["model"] == "t10-" + role, row
                assert row["state"] == "complete" and row["output_tokens"] == 8, row
                assert value["usage"]["completion_tokens"] == row["output_tokens"]
                return {k: row[k] for k in ("profile", "model", "state", "input_tokens", "output_tokens")}
            with ThreadPoolExecutor(max_workers=3) as pool:
                gpu_report["requests"] = list(pool.map(query, devices))
            main_pid = app.manager.engines["main"].process.pid
            app.manager.stop("code")
            _, failed = call("/v1/chat/completions", dict(model="t10-code", messages=[]), expected_status=503)
            assert failed["state"] == "failed"
            query("research")
            assert app.manager.engines["main"].process.pid == main_pid
            gpu_report["independent_stop"] = True
            app.manager.stop("research")
            config["agents"]["research"] = "code"
            code_profile = config["profiles"][1]
            code_profile["argv"][code_profile["argv"].index("--parallel") + 1] = "2"
            code_profile["argv"][code_profile["argv"].index("--ctx-size") + 1] = "1024"
            app.manager.save(config)
            app.manager.deployment()
            wait_for(lambda: app.manager.state("code")["state"] == "ready")
            target, _ = app.manager.upstream("t10-code")
            slots = json.loads(fetch(target, "/slots")[0])
            assert len(slots) == 2 and all(s["n_ctx"] == 512 for s in slots)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(query, ["code", "code"]))
            assert len([e for e in app.manager.engines.values() if e.active]) == 2
            gpu_report["shared_worker"] = dict(slots=2, context_per_slot=512)
        report["passed"] = True
    finally:
        report["logs"] = app.manager.state()["logs"][-20:]
        app.close()
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "logs"}, indent=2))


if __name__ == "__main__":
    main()
