"""Exercise the launcher through real HTTP sockets and isolated processes."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import http.client
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from app import Application
from core import Store, Usage, WINDOWS, dumps, parse_help, target_for, validate_profile
import strata_backend
import t10_clocks
import codex_config
import codex_responses
from unittest.mock import patch


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(check, seconds=12):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for condition")


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, data, status=200, kind="application/json"):
        body = (dumps(data) if not isinstance(data, str) else data).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self.reply({"status": "ok"})
        elif self.path.startswith("/props"):
            self.reply({"model_alias": getattr(self.server, "model", "test-model"), "total_slots": 1})
        elif self.path.startswith("/slots"):
            self.reply([dict(id=0, n_ctx=128, n_prompt_tokens=50, n_prompt_tokens_cache=4, is_processing=False, next_token=[dict(n_decoded=9, n_remain=10)])])
        elif self.path.startswith("/metrics"):
            self.reply("llamacpp:prompt_tokens_total 6\nllamacpp:prompt_tokens_cached_total 4\nllamacpp:tokens_predicted_total 3\nllamacpp:predicted_tokens_seconds 12\n", kind="text/plain")
        else:
            self.reply({"data": [{"id": getattr(self.server, "model", "test-model")}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = payload.get("case", "normal")
        if mode == "delay":
            time.sleep(0.2)
        if mode == "error":
            self.reply({"error": {"message": "fixture error"}}, 400)
            return
        if mode == "echo":
            self.reply(dict(payload=payload, authorization=self.headers.get("Authorization"), resume=self.headers.get("X-Conversation-Id")))
            return
        usage = dict(prompt_tokens=10, completion_tokens=3, prompt_tokens_details={"cached_tokens": 4})
        if mode == "embedding":
            usage = dict(prompt_tokens=10, total_tokens=10)
        if not payload.get("stream"):
            if mode == "missing":
                self.reply({"choices": []})
            elif self.path == "/v1/messages":
                self.reply({"type": "message", "usage": {"input_tokens": 6, "cache_read_input_tokens": 4, "output_tokens": 3}})
            elif self.path == "/v1/responses":
                self.reply({"usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 3}})
            else:
                self.reply({"model": getattr(self.server, "model", "test-model"), "choices": [{"message": {"content": "hello"}}], "usage": usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        def event(data, crlf=False):
            line = b"data: " + dumps(data).encode() + (b"\r\n\r\n" if crlf else b"\n\n")
            self.wfile.write(line)
            self.wfile.flush()
        try:
            if mode == "cancel":
                for _ in range(1000):
                    event({"choices": [{"delta": {"content": "x" * 8192}}]})
                    time.sleep(0.01)
                return
            if self.path == "/v1/messages":
                event({"type": "message_start", "message": {"model": "test-model", "usage": {"input_tokens": 6, "cache_read_input_tokens": 4, "output_tokens": 0}}})
                event({"type": "message_delta", "usage": {"output_tokens": 3}})
                event({"type": "message_stop"})
            elif self.path == "/v1/responses":
                event({"type": "response.completed", "response": {"usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 3}}})
            else:
                event({"choices": [{"delta": {"content": "hello"}}]}, True)
                if mode == "hold":
                    deadline = time.monotonic() + 20
                    while not Path(payload["release_file"]).exists() and time.monotonic() < deadline:
                        event({"choices": [{"delta": {"content": "held"}}]})
                        time.sleep(0.03)
                if mode == "error_stream":
                    event({"error": {"message": "stream failed"}})
                elif mode != "missing":
                    assert payload.get("stream_options", {}).get("include_usage")
                    event({"choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="llama-launcher-check-")
        cls.app = Application(cls.temp.name, admin_port=0, api_port=0, timeout=3)
        cls.app.start()
        cls.fake = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        cls.fake.daemon_threads = True
        cls.fake_thread = threading.Thread(target=cls.fake.serve_forever, daemon=True)
        cls.fake_thread.start()
        config = cls.app.store.config()
        config["profiles"][0].update(binary=sys.executable, argv=[str(Path(__file__).resolve()), "--fake", "--port", str(cls.fake.server_port)], upstream_url=f"http://127.0.0.1:{cls.fake.server_port}", upstream_key="private-upstream-key")
        config["prices"] = {"*": dict(input="2", cached="0.5", output="6", currency="CNY")}
        cls.app.store.save(config)
        cls.app.manager.start("default", attach=True)

    @classmethod
    def tearDownClass(cls):
        cls.app.close()
        cls.fake.shutdown()
        cls.fake.server_close()
        cls.temp.cleanup()

    def setUp(self):
        self.key = self.app.store.create_key(self.id())

    def call(self, path="/v1/chat/completions", body=None, admin=False, key=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.app.admin.server_port if admin else self.app.api.server_port, timeout=10)
        auth = {"X-Launcher-Token": self.app.token} if admin else {"Authorization": "Bearer " + (key or self.key["token"])}
        conn.request("GET" if body is None else "POST", path, body=None if body is None else dumps(body).encode(), headers={**auth, "Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        result = response.status, response.read(), dict(response.getheaders())
        conn.close()
        return result

    def record(self):
        def complete():
            rows = self.app.store.rows({"key_id": self.key["id"]})
            return rows[0] if rows and rows[0]["state"] != "pending" else None
        return wait_for(complete)

    def test_cached_billing_and_price_snapshot(self):
        code, body, _ = self.call(body={"model": "test-model"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["usage"]["prompt_tokens"], 10)
        row = self.record()
        self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (10, 4, 3))
        self.assertEqual(Decimal(row["cost"]), Decimal("0.000032"))
        config = self.app.store.config()
        config["prices"]["test-model"] = dict(input="10", cached="10", output="10", currency="USD")
        self.app.store.save(config)
        self.assertEqual(self.record()["currency"], "CNY")
        self.call(body={"model": "test-model"})
        row = self.record()
        self.assertEqual(row["currency"], "USD")
        del config["prices"]["test-model"]
        self.app.store.save(config)

    def test_stream_usage_visible_and_hidden(self):
        for include in (False, True):
            with self.subTest(include=include):
                code, body, _ = self.call(body={"stream": True, "stream_options": {"include_usage": include}})
                self.assertEqual(code, 200)
                self.assertIn(b"hello", body)
                self.assertIn(b"[DONE]", body)
                self.assertEqual(b'"usage"' in body, include)
                self.assertEqual(self.record()["output_tokens"], 3)

    def test_all_usage_protocols(self):
        for route in ("/v1/messages", "/v1/responses", "/v1/completions"):
            for streaming in (False, True):
                with self.subTest(route=route, stream=streaming):
                    self.call(route, {"stream": streaming})
                    row = self.record()
                    self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (10, 4, 3))
                    self.assertEqual(row["state"], "complete")

    def test_embeddings_have_zero_output(self):
        self.call("/v1/embeddings", {"case": "embedding"})
        self.assertEqual(self.record()["output_tokens"], 0)

    def test_missing_usage_not_invented(self):
        for stream in (False, True):
            self.call(body={"stream": stream, "case": "missing"})
            row = self.record()
            self.assertEqual(row["state"], "incomplete")
            self.assertIsNone(row["cost"])
            self.assertIsNone(row["input_tokens"])

    def test_upstream_errors_recorded(self):
        self.assertEqual(self.call(body={"case": "error"})[0], 400)
        self.assertEqual(self.record()["state"], "failed")
        self.call(body={"case": "error_stream", "stream": True})
        self.assertEqual(self.record()["state"], "failed")

    def test_client_disconnect_recorded(self):
        sock = socket.create_connection(("127.0.0.1", self.app.api.server_port))
        body = dumps({"case": "cancel", "stream": True}).encode()
        request = f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {self.key['token']}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
        sock.sendall(request)
        sock.recv(4096)
        sock.shutdown(socket.SHUT_RDWR)
        sock.close()
        row = self.record()
        self.assertEqual(row["state"], "interrupted")
        self.assertIsNone(row["cost"])

    def test_concurrency_and_client_isolation(self):
        other = self.app.store.create_key("second client")
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda i: self.call(body={"model": "test-model"}, key=other["token"] if i % 2 else self.key["token"]), range(16)))
        self.assertTrue(all(r[0] == 200 for r in responses))
        wait_for(lambda: all(r["state"] != "pending" for r in self.app.store.rows({"key_id": self.key["id"]})))
        first = self.app.store.report({"key_id": self.key["id"]})
        second = self.app.store.report({"key_id": other["id"]})
        self.assertEqual(first["total"]["requests"], 8)
        self.assertEqual(second["total"]["output"], 24)
        self.assertEqual(len(first["groups"]["client"]), 1)

    def test_auth_revocation_and_admin_isolation(self):
        self.assertEqual(self.call(key="wrong")[0], 401)
        config = self.app.store.config()
        self.assertEqual(self.call("/admin/config", config)[0], 404)
        self.assertEqual(self.call("/admin/config", config, admin=True, headers={"X-Launcher-Token": self.key["token"]})[0], 403)
        self.assertEqual(self.app.store.config(), config)
        self.app.store.revoke(self.key["id"])
        self.assertEqual(self.call()[0], 401)
        self.assertEqual(self.call("/admin/config", key="wrong")[0], 401)
        self.assertEqual(self.call("/admin/config", admin=True, headers={"X-Launcher-Token": "wrong"})[0], 403)
        self.assertEqual(self.call("/admin/config", admin=True, headers={"Origin": "https://example.org"})[0], 403)
        self.assertEqual(self.call("/", admin=True, headers={"Host": "example.org"})[0], 403)

    def test_request_pass_through_and_upstream_key(self):
        payload = dict(case="echo", temperature=0.731, extra={"a": [1, 2]}, messages=[{"role": "user", "content": "quoted path C:\\a b"}])
        code, body, _ = self.call(body=payload, headers={"X-Conversation-Id": "do-not-resume"})
        self.assertEqual(code, 200)
        value = json.loads(body)
        self.assertEqual(value["payload"], payload)
        self.assertEqual(value["authorization"], "Bearer private-upstream-key")
        self.assertIsNone(value["resume"])

    def test_context_monitor_and_csv(self):
        snapshot = wait_for(lambda: self.app.manager.state() if self.app.manager.state().get("slots") else None)
        self.assertEqual(snapshot["slots"][0]["n_prompt_tokens"], 50)
        self.assertEqual(snapshot["slots"][0]["n_ctx"], 128)
        self.assertEqual(snapshot["metrics"]["tokens_predicted_total"], 3)
        self.call(body={})
        self.record()
        code, body, _ = self.call("/admin/export?key_id=" + self.key["id"], admin=True)
        self.assertEqual(code, 200)
        self.assertIn(b"cached_tokens", body)
        self.assertIn(self.key["id"].encode(), body)
        self.assertNotIn(self.key["token"].encode(), body)

    def test_management_endpoints_validate_and_save(self):
        config = self.app.store.config()
        bad = json.loads(dumps(config))
        bad["profiles"][0]["argv"] = "not-array"
        self.assertEqual(self.call("/admin/config", bad, admin=True)[0], 400)
        self.assertEqual(self.call("/admin/config", config, admin=True)[0], 200)
        self.assertEqual(self.call("/", admin=True)[0], 200)

    def test_totals_endpoint_is_authenticated(self):
        status, raw, _ = self.call("/admin/totals", admin=True)
        self.assertEqual(status, 200)
        total = json.loads(raw)
        self.assertEqual(total["tokens"], total["input"] + total["output"])
        status, _, _ = self.call("/admin/totals", admin=True, headers={"X-Launcher-Token":"wrong"})
        self.assertEqual(status, 403)


class Lifecycle(unittest.TestCase):
    def test_reopen_verifies_the_live_data_directory(self):
        from app import existing_launcher, main
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as other:
            root = Path(directory)
            app = Application(root, admin_port=0, api_port=0)
            app.start()
            try:
                port = app.admin.server_port
                self.assertEqual(existing_launcher(root, 0, wait=0), (port, app.token))
                self.assertIsNone(existing_launcher(Path(other), port, wait=0))
                with patch("sys.argv", ["app.py", "--open", "--data-dir", directory, "--port", "0"]), patch("app.webbrowser.open") as opened:
                    main()
                opened.assert_called_once_with(app.url)
                app.data_lock.publish_admin_port(0)
                self.assertEqual(existing_launcher(root, port, wait=0), (port, app.token))
            finally:
                app.close()

    def test_stop_waits_for_release_and_is_repeatable(self):
        from app import directory_in_use, stop_launcher
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = Application(root, admin_port=0, api_port=0)
            app.start()
            def finish():
                app.shutdown_requested.wait()
                app.close()
            thread = threading.Thread(target=finish)
            thread.start()
            try:
                stop_launcher(root, 0)
                self.assertFalse(directory_in_use(root))
                stop_launcher(root, 0)
            finally:
                app.shutdown_requested.set()
                thread.join(10)
            self.assertFalse(thread.is_alive())

    def test_single_instance_lock_and_crash_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            app = Application(directory, admin_port=0, api_port=0)
            app.start()
            try:
                with self.assertRaisesRegex(ValueError, "already using"):
                    Application(directory, admin_port=0, api_port=0)
                record = app.store.begin("default", dict(id="test", name="test"), "test", "/completion")
            finally:
                app.close()
            app = Application(directory, admin_port=0, api_port=0)
            app.start()
            try:
                self.assertEqual(app.store.rows({})[0]["state"], "interrupted")
                self.assertEqual(app.store.rows({})[0]["id"], record["id"])
            finally:
                app.close()

    def test_owned_process_restart_and_persistence(self):
        with tempfile.TemporaryDirectory(prefix="llama process space ") as directory:
            app = Application(directory, admin_port=0, api_port=0)
            app.start()
            try:
                port = free_port()
                config = app.store.config()
                config["profiles"][0].update(binary=sys.executable, argv=[str(Path(__file__).resolve()), "--fake", "--port", str(port)], env={"LAUNCHER_TEST": "value with spaces"}, upstream_url=f"http://127.0.0.1:{port}")
                app.store.save(config)
                app.manager.start("default")
                old_process = app.manager.process
                self.assertEqual(old_process.args, [str(Path(sys.executable).resolve()), *config["profiles"][0]["argv"]])
                wait_for(lambda: app.manager.state().get("state") == "ready")
                with self.assertRaises(ValueError):
                    app.manager.start("default")
                app.manager.stop()
                self.assertIsNotNone(old_process.poll())
                app.manager.start("default")
                wait_for(lambda: app.manager.state().get("state") == "ready")
                self.assertNotEqual(app.manager.process.pid, old_process.pid)
                client = app.store.create_key("persisted")
                record = app.store.begin("default", dict(id=client["id"], name="persisted"), "model", "/v1/chat/completions")
                app.store.finish(record, 200, (8, 3, 2), "complete")
            finally:
                app.close()
            reopened = Store(directory)
            self.assertEqual(reopened.rows({})[0]["input_tokens"], 8)
            self.assertIsNotNone(reopened.authenticate(client["token"]))

    def test_attach_does_not_kill_external_service_and_port_conflict(self):
        fake = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = Application(directory, admin_port=0, api_port=0)
                app.start()
                try:
                    config = app.store.config()
                    config["profiles"][0].update(binary=sys.executable, upstream_url=f"http://127.0.0.1:{fake.server_port}")
                    app.store.save(config)
                    with self.assertRaisesRegex(ValueError, "already in use"):
                        app.manager.start("default")
                    app.manager.start("default", attach=True)
                    app.manager.stop()
                    conn = http.client.HTTPConnection("127.0.0.1", fake.server_port)
                    conn.request("GET", "/health")
                    response = conn.getresponse()
                    self.assertEqual(response.status, 200)
                    response.read()
                    conn.close()
                finally:
                    app.close()
        finally:
            fake.shutdown()
            fake.server_close()

    def test_failed_executable_reports_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            app = Application(directory, admin_port=0, api_port=0)
            app.start()
            try:
                config = app.store.config()
                config["profiles"][0].update(binary=sys.executable, argv=["-c", "raise SystemExit(7)"], upstream_url=f"http://127.0.0.1:{free_port()}")
                app.store.save(config)
                app.manager.start("default")
                wait_for(lambda: app.manager.state()["state"] == "exited")
                self.assertEqual(app.manager.state()["exit_code"], 7)
            finally:
                app.close()

    def test_help_aliases_negation_and_two_values(self):
        text = "----- common params -----\n-t,    --threads N                      thread count\n                                        (env: LLAMA_ARG_THREADS)\n--feature, --no-feature                  toggle feature\n--lora-scaled FNAME SCALE                scale adapter\n--very-long-parameter-name VALUE\n                                        wrapped description\n"
        parsed = parse_help(text)
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[0]["hint"], "N")
        self.assertIn("LLAMA_ARG_THREADS", parsed[0]["description"])
        self.assertEqual(parsed[0]["env"], ["LLAMA_ARG_THREADS"])
        self.assertEqual(parsed[1]["env"], [])
        self.assertEqual(parsed[1]["aliases"], ["--feature", "--no-feature"])
        self.assertEqual(parsed[1]["hint"], "")
        self.assertEqual(parsed[2]["hint"], "FNAME SCALE")
        self.assertIn("wrapped description", parsed[3]["description"])

    def test_lifetime_totals_include_old_records_without_counting_cache_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(directory)
            self.assertEqual(store.totals()["tokens"], 0)
            client = dict(id="totals-check", name="Totals check")
            old = store.begin("default", client, "model-a", "/v1/chat/completions")
            store.finish(old, 200, (1200, 400, 50), "complete")
            with store.db() as db:
                db.execute("UPDATE requests SET started=? WHERE id=?", (time.time()-60*86400, old["id"]))
            recent = store.begin("other-profile", client, "model-b", "/v1/chat/completions")
            store.finish(recent, 200, (300, 200, 25), "complete")
            missing = store.begin("other-profile", client, "model-b", "/v1/chat/completions")
            store.finish(missing, 200, None, "incomplete")
            total = store.totals()
            self.assertEqual(total, dict(requests=3, input=1500, cached=600, output=75, incomplete=1, tokens=1575))
            self.assertEqual(store.report({})["total"]["input"], 300)
            self.assertEqual(store.report({"since":0})["total"]["input"], total["input"])

    def test_empty_arguments_keep_engine_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(directory)
            config = store.config()
            self.assertNotIn("--ctx-size", config["profiles"][0]["argv"])
            self.assertNotIn("--gpu-layers", config["profiles"][0]["argv"])
            self.assertNotIn("MODEL.gguf", config["profiles"][0]["argv"])
            config["profiles"][0]["argv"] = []
            store.save(config)
            self.assertEqual(store.profile()["argv"], [])

    def test_invalid_usage_is_not_billable(self):
        observer = Usage()
        observer.consume({"usage": {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": 5}, "completion_tokens": 2}})
        self.assertIsNone(observer.value)

    def test_streamed_batch_usage_counts_each_sequence_once(self):
        observer = Usage()
        for index in (0, 1, 1):
            observer.consume({"choices": [{"index": index, "finish_reason": "stop"}]})
            observer.consume({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
        self.assertEqual(observer.value, (10, 0, 4))
        observer = Usage()
        observer.consume({"choices": [{"index": 0}, {"index": 1}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
        self.assertTrue(observer.ambiguous)


class MultiEngine(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="llama-multi-check-")
        self.app = Application(self.temp.name, admin_port=0, api_port=0, timeout=3)
        self.app.start()
        self.key = self.app.store.create_key("multi-client")
        config = self.app.store.config()
        config["profiles"] = []
        ports = set()
        for role, context in (("main", 262144), ("code", 32768), ("research", 16384)):
            port = free_port()
            while port in ports:
                port = free_port()
            ports.add(port)
            config["profiles"].append(dict(id=role, name=role, binary=sys.executable, cwd=str(Path(__file__).parent), argv=[str(Path(__file__).resolve()), "--fake", "--port", str(port), "--fixture-model", "native-" + role, "--ctx-size", str(context)], env={"LLAMA_ARG_DEVICE": "none"}, api_models=["t10-" + role], upstream_model="native-" + role, upstream_url=f"http://127.0.0.1:{port}", upstream_key="key-" + role))
        config.update(selected="main", default_profile="main", agents=dict(code="code", research="research"))
        self.app.manager.save(config)

    def tearDown(self):
        self.app.close()
        self.temp.cleanup()

    def call(self, path, payload=None, admin=False, key=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.app.admin.server_port if admin else self.app.api.server_port, timeout=12)
        headers = {"X-Launcher-Token": self.app.token} if admin else {"Authorization": "Bearer " + (key or self.key["token"])}
        conn.request("GET" if payload is None else "POST", path, body=dumps(payload).encode() if payload is not None else None, headers={**headers, "Content-Type": "application/json"})
        response = conn.getresponse()
        code, body = response.status, response.read()
        conn.close()
        return code, body

    def ready(self):
        return wait_for(lambda: all(x["state"] == "ready" for x in self.app.manager.state()["instances"]))

    def test_concurrent_routes_usage_and_independent_lifecycle(self):
        result = self.app.manager.deployment()
        self.assertEqual(result["errors"], {})
        self.ready()
        pids = {k: e.process.pid for k, e in self.app.manager.engines.items()}
        self.assertEqual(len(set(pids.values())), 3)
        code, body = self.call("/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual({m["id"] for m in json.loads(body)["data"]}, {"t10-main", "t10-code", "t10-research"})
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = [(role, pool.submit(self.call, "/v1/chat/completions", {"model": "t10-" + role})) for role in pids for _ in range(2)]
            for role, future in tasks:
                code, body = future.result()
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(body)["model"], "native-" + role)
        rows = wait_for(lambda: (r if len(r) == 6 and all(x["state"] == "complete" for x in r) else None) if (r := self.app.store.rows({"key_id": self.key["id"]})) else None)
        self.assertEqual({(r["profile"], r["model"]) for r in rows}, {(r, "t10-" + r) for r in pids})
        for role in pids:
            code, body = self.call("/v1/chat/completions", {"model": "t10-" + role, "case": "echo", "tools": [{"type": "function", "function": {"name": "read_file"}}], "messages": [{"role": "user", "content": "hello"}]})
            reply = json.loads(body)
            self.assertEqual(reply["authorization"], "Bearer key-" + role)
            self.assertEqual(reply["payload"]["model"], "native-" + role)
            self.assertEqual(reply["payload"]["tools"][0]["function"]["name"], "read_file")
        code, body = self.call("/v1/chat/completions", {"model": "t10-code", "stream": True})
        self.assertEqual(code, 200)
        self.assertIn(b"[DONE]", body)
        self.assertNotIn(b'"usage"', body)
        self.assertEqual(self.call("/v1/chat/completions", {"model": "missing"})[0], 404)
        self.assertEqual(self.call("/v1/chat/completions?model=t10-main", {"model": "t10-code"})[0], 400)
        config = self.app.store.config()
        config["selected"] = "research"
        self.app.manager.save(config)
        self.assertEqual(json.loads(self.call("/v1/chat/completions", {})[1])["model"], "native-main")
        old = self.app.manager.engines["code"].process
        self.call("/admin/stop", {"profile": "code"}, admin=True)
        self.assertIsNotNone(old.poll())
        self.assertEqual(self.call("/v1/chat/completions", {"model": "t10-code"})[0], 503)
        self.assertEqual(self.call("/v1/chat/completions", {"model": "t10-research"})[0], 200)
        self.assertEqual(self.app.manager.engines["main"].process.pid, pids["main"])
        self.app.manager.start("code")
        self.ready()
        old_research = self.app.manager.engines["research"].process
        self.call("/admin/restart", {"profile": "research"}, admin=True)
        self.ready()
        self.assertIsNotNone(old_research.poll())
        exported = json.loads(self.call("/admin/opencode", admin=True)[1])
        self.assertEqual(exported["agent"]["worker-code"]["model"], "llamadesk/t10-code")
        self.assertEqual(exported["agent"]["worker-research"]["model"], "llamadesk/t10-research")
        self.assertEqual(exported["provider"]["llamadesk"]["models"]["t10-code"]["limit"]["context"], 32768)
        self.assertEqual(exported["provider"]["llamadesk"]["options"]["apiKey"], "{env:LLAMA_DESK_API_KEY}")
        self.assertNotIn("key-research", dumps(exported))
        processes = [e.process for e in self.app.manager.engines.values()]
        self.app.manager.deployment(stop=True)
        self.assertTrue(all(p.poll() is not None for p in processes))

    def test_live_snapshots_and_route_validation(self):
        self.app.manager.deployment()
        self.ready()
        config = self.app.store.config()
        config["profiles"][1]["upstream_model"] = "changed-code"
        self.app.manager.save(config)
        self.assertTrue(self.app.manager.state("code")["pending_changes"])
        self.assertEqual(json.loads(self.call("/v1/chat/completions", {"model": "t10-code", "case": "echo"})[1])["payload"]["model"], "native-code")
        config["profiles"][1]["api_models"] = ["t10-main"]
        self.assertEqual(self.call("/admin/config", config, admin=True)[0], 400)
        config = self.app.store.config()
        config["profiles"] = [p for p in config["profiles"] if p["id"] != "code"]
        config["agents"]["code"] = ""
        self.assertEqual(self.call("/admin/config", config, admin=True)[0], 400)
        config = self.app.store.config()
        clone = json.loads(dumps(config["profiles"][0]))
        clone.update(id="duplicate", api_models=["different"])
        config["profiles"].append(clone)
        self.app.manager.save(config)
        self.assertEqual(self.call("/admin/start", {"profile": "duplicate", "attach": True}, admin=True)[0], 400)
        self.app.manager.restart("code")
        wait_for(lambda: self.app.manager.state("code")["state"] == "ready")
        self.assertEqual(json.loads(self.call("/v1/chat/completions", {"model": "t10-code", "case": "echo"})[1])["payload"]["model"], "changed-code")

    def test_partial_start_and_shared_worker(self):
        config = self.app.store.config()
        config["profiles"][2]["binary"] = str(Path(self.temp.name) / "missing.exe")
        self.app.manager.save(config)
        result = self.app.manager.deployment()
        self.assertEqual(set(result["errors"]), {"research"})
        wait_for(lambda: self.app.manager.state("code")["state"] == "ready")
        self.assertEqual(self.call("/v1/chat/completions", {"model": "t10-code"})[0], 200)
        config["agents"]["research"] = "code"
        self.app.manager.save(config)
        result = self.app.manager.deployment()
        self.assertEqual(result["errors"], {})
        self.assertEqual(set(result["results"]), {"main", "code"})
        exported = self.app.manager.opencode(self.app.api_url)
        self.assertEqual(exported["agent"]["worker-code"]["model"], exported["agent"]["worker-research"]["model"])

    def test_legacy_profiles_with_same_model_are_alternatives(self):
        config = self.app.store.config()
        for profile in config["profiles"][:2]:
            profile["api_models"] = []
            profile["monitor_model"] = "legacy"
        self.app.manager.save(config)
        self.app.manager.start("main")
        wait_for(lambda: self.app.manager.state("main")["state"] == "ready")
        self.assertEqual(json.loads(self.call("/v1/chat/completions", {"model": "legacy"})[1])["model"], "native-main")
        with self.assertRaisesRegex(ValueError, "more than one"):
            self.app.manager.start("code")
        self.app.manager.stop("main")
        self.app.manager.start("code")
        wait_for(lambda: self.app.manager.state("code")["state"] == "ready")
        self.assertEqual(json.loads(self.call("/v1/chat/completions", {"model": "legacy"})[1])["model"], "native-code")


class WorkerControl(unittest.TestCase):
    call = MultiEngine.call
    tearDown = MultiEngine.tearDown

    def setUp(self):
        MultiEngine.setUp(self)
        self.control_key = self.app.store.create_key("worker-controller", manage_workers=True)
        config = self.app.store.config()
        for profile in config["profiles"]:
            profile["env"] = {"LLAMA_ARG_DEVICE": "none"}
        config["agents"] = {"translator": "code", "reviewer": "research", "\u8d44\u6599\u6574\u7406": "research", "main-reference": "main"}
        config["agent_options"] = {"\u8d44\u6599\u6574\u7406": {"description": "Read and summarize documents", "prompt": "Cite the source files.", "read_only": True}}
        self.app.manager.save(config)

    def control(self, role, action, key=None, admin=False):
        return self.call("/admin/workers/control" if admin else "/v1/workers/control", dict(role=role, action=action), admin, key or self.control_key["token"])

    def start_main(self):
        self.app.manager.start("main")
        wait_for(lambda: self.app.manager.state("main")["state"] == "ready")
        return self.app.manager.engines["main"].process

    def test_dynamic_roles_scoped_keys_and_shared_services(self):
        main = self.start_main()
        self.assertEqual(self.call("/v1/workers")[0], 403)
        self.assertEqual(self.control("translator", "start", key=self.key["token"])[0], 403)
        code, body = self.call("/v1/workers", key=self.control_key["token"])
        self.assertEqual(code, 200)
        self.assertEqual({x["role"] for x in json.loads(body)["workers"]}, {"translator", "reviewer", "\u8d44\u6599\u6574\u7406", "main-reference"})
        self.assertEqual(self.control("\u8d44\u6599\u6574\u7406", "start")[0], 200)
        wait_for(lambda: self.app.manager.state("research")["state"] == "ready")
        worker = self.app.manager.engines["research"].process
        self.assertEqual(self.control("reviewer", "start")[0], 200)
        self.assertIs(self.app.manager.engines["research"].process, worker)
        code, body = self.control("reviewer", "stop", admin=True)
        self.assertEqual(code, 200)
        self.assertEqual(set(json.loads(body)["affected_roles"]), {"reviewer", "\u8d44\u6599\u6574\u7406"})
        self.assertIsNotNone(worker.poll())
        self.assertEqual(self.control("\u8d44\u6599\u6574\u7406", "stop")[0], 200)
        for action in ("start", "stop", "restart"):
            self.assertEqual(self.control("main-reference", action)[0], 403)
        self.assertEqual(self.control("not-configured", "start")[0], 404)
        self.assertEqual(self.call("/v1/workers/control", {"role": "translator", "action": "stop", "profile": "main"}, key=self.control_key["token"])[0], 400)
        self.assertEqual(self.call("/admin/stop", {}, key=self.control_key["token"])[0], 404)
        self.assertIsNone(main.poll())
        self.assertEqual(self.call("/v1/chat/completions", {"model": "t10-main"})[0], 200)
        self.app.store.revoke(self.control_key["id"])
        self.assertEqual(self.control("translator", "start")[0], 401)

    def test_main_gpu_and_auxiliary_devices_are_protected(self):
        config = self.app.store.config()
        config["profiles"][0]["env"]["LLAMA_ARG_DEVICE"] = "CUDA0,CUDA1"
        config["profiles"][1]["env"]["LLAMA_ARG_DEVICE"] = "CUDA0"
        self.app.manager.save(config)
        main = self.start_main()
        self.assertEqual(self.control("translator", "start")[0], 400)
        self.assertEqual(self.call("/admin/start", {"profile": "code"}, admin=True)[0], 400)
        self.assertNotIn("code", self.app.manager.engines)
        config["profiles"][1]["env"] = {"LLAMA_ARG_DEVICE": "CUDA2", "MTMD_BACKEND_DEVICE": "CUDA1"}
        self.app.manager.save(config)
        self.assertEqual(self.control("translator", "start")[0], 400)
        config["profiles"][1]["env"] = {"LLAMA_ARG_DEVICE": "CUDA2", "CUDA_VISIBLE_DEVICES": "2,0,1"}
        self.app.manager.save(config)
        self.assertEqual(self.control("translator", "start")[0], 400)
        config["profiles"][1]["env"] = {"LLAMA_ARG_DEVICE": "CUDA2"}
        self.app.manager.save(config)
        self.assertEqual(self.control("translator", "start")[0], 200)
        self.assertIsNone(main.poll())

    def test_slow_worker_start_does_not_block_main_routing(self):
        main = self.start_main()
        profile = self.app.store.profile("code")
        port = int(profile["upstream_url"].rsplit(":", 1)[1])
        original = socket.create_connection
        entered, release = threading.Event(), threading.Event()
        def delayed(address, *args, **kwargs):
            if address[1] == port:
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("Test gate was not released")
                raise OSError("Fixture port is not bound yet")
            return original(address, *args, **kwargs)
        with ThreadPoolExecutor(max_workers=3) as pool, patch("core.socket.create_connection", delayed):
            future = pool.submit(self.control, "translator", "start")
            try:
                self.assertTrue(entered.wait(4))
                request = pool.submit(self.call, "/v1/chat/completions", {"model": "t10-main"})
                self.assertEqual(request.result(timeout=2)[0], 200)
                self.assertFalse(future.done())
                self.assertEqual(self.control("translator", "stop")[0], 409)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=5)[0], 200)
        self.assertIsNone(main.poll())

    def test_mcp_controls_preserve_an_inflight_main_stream(self):
        main = self.start_main()
        release = Path(self.temp.name) / "release-main"
        started = threading.Event()
        def stream():
            conn = http.client.HTTPConnection("127.0.0.1", self.app.api.server_port, timeout=10)
            conn.request("POST", "/v1/chat/completions", dumps(dict(model="t10-main", stream=True, case="hold", release_file=str(release))), {"Authorization": "Bearer " + self.key["token"], "Content-Type": "application/json"})
            response = conn.getresponse()
            chunks = []
            try:
                while line := response.readline():
                    chunks.append(line)
                    if b"hello" in line:
                        started.set()
                return response.status, b"".join(chunks)
            finally:
                conn.close()
        requests = [dict(jsonrpc="2.0", id=1, method="initialize", params=dict(protocolVersion="2025-06-18")), dict(jsonrpc="2.0", method="notifications/initialized"), dict(jsonrpc="2.0", id=2, method="tools/list")]
        for i, action in enumerate(("start", "restart", "stop"), 3):
            requests.append(dict(jsonrpc="2.0", id=i, method="tools/call", params=dict(name="worker_" + action, arguments=dict(role="translator"))))
        requests.append(dict(jsonrpc="2.0", id=6, method="tools/call", params=dict(name="worker_stop", arguments=dict(role="main-reference"))))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(stream)
            try:
                self.assertTrue(started.wait(4))
                result = subprocess.run([sys.executable, str(Path(__file__).with_name("worker_mcp.py")), "--url", self.app.api_url], input="\n".join(dumps(x) for x in requests) + "\n", text=True, encoding="utf-8", capture_output=True, timeout=15, env={**os.environ, "LLAMA_DESK_WORKER_KEY": self.control_key["token"]}, **WINDOWS)
                self.assertEqual(result.returncode, 0, result.stderr)
                replies = {r["id"]: r for line in result.stdout.splitlines() if (r := json.loads(line))}
                self.assertEqual(len(replies[2]["result"]["tools"]), 4)
                self.assertNotIn("enum", replies[2]["result"]["tools"][1]["inputSchema"]["properties"]["role"])
                for request_id in (3, 4, 5):
                    self.assertFalse(replies[request_id]["result"]["isError"], replies[request_id])
                self.assertTrue(replies[6]["result"]["isError"])
                self.assertIn("403", replies[6]["result"]["content"][0]["text"])
                self.assertFalse(future.done())
                self.assertIsNone(main.poll())
            finally:
                release.write_text("done")
            code, body = future.result(timeout=6)
        self.assertEqual(code, 200)
        self.assertIn(b"[DONE]", body)
        self.assertIn(b"held", body)
        self.assertIs(self.app.manager.engines["main"].process, main)
        wait_for(lambda: any(r["model"] == "t10-main" and r["state"] == "complete" for r in self.app.store.rows({})))

    def test_many_roles_export_and_legacy_key_migration(self):
        config = self.app.store.config()
        config["agents"].update({"custom-" + str(i): "code" for i in range(20)})
        self.app.manager.save(config)
        exported = self.app.manager.opencode(self.app.api_url)
        for role in config["agents"]:
            self.assertIn("worker-" + role, exported["agent"])
        self.assertEqual(exported["small_model"], exported["model"])
        self.assertEqual(exported["agent"]["worker-\u8d44\u6599\u6574\u7406"]["permission"]["edit"], "deny")
        self.assertEqual(exported["mcp"]["llamadesk"]["environment"]["LLAMA_DESK_WORKER_KEY"], "{env:LLAMA_DESK_WORKER_KEY}")
        self.assertEqual(len(self.app.manager.workers()["workers"]), 24)
        with tempfile.TemporaryDirectory() as directory:
            with sqlite3.connect(Path(directory) / "launcher.sqlite3") as db:
                db.execute("CREATE TABLE keys (id TEXT PRIMARY KEY, name TEXT NOT NULL, hash TEXT UNIQUE NOT NULL, prefix TEXT NOT NULL, created REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0)")
                db.execute("INSERT INTO keys VALUES (?,?,?,?,?,?)", ("old", "old key", hashlib.sha256(b"old-test-key").hexdigest(), "old-test", 0, 0))
            db.close()
            migrated = Store(directory)
            self.assertEqual(migrated.authenticate("old-test-key")["manage_workers"], 0)
            self.assertFalse(migrated.keys()[0]["manage_workers"])


class OpenCodeIntegration(unittest.TestCase):
    def setUp(self):
        from opencode_config import OpenCodeSettings
        self.temp = tempfile.TemporaryDirectory(prefix='llama-opencode-check-')
        self.folder = Path(self.temp.name)
        self.app = Application(self.folder / 'data', admin_port=0, api_port=0)
        self.app.start()
        config = self.app.store.config()
        config['profiles'][0].update(argv=['--alias', 'main', '--device', 'none', '--ctx-size', '262144', '--parallel', '1'], api_models=['main'])
        worker = {**config['profiles'][0], 'id': 'worker', 'name': 'Worker', 'api_models': ['worker'], 'argv': ['--alias', 'worker', '--device', 'none', '--ctx-size', '327680', '--parallel', '10']}
        config['profiles'].append(worker)
        config['agents'] = {'translator': 'worker'}
        self.app.manager.save(config)
        self.app.opencode = OpenCodeSettings(self.app.store, self.folder / 'config')

    def tearDown(self):
        self.app.close()
        self.temp.cleanup()

    def call(self, action):
        conn = http.client.HTTPConnection('127.0.0.1', self.app.admin.server_port, timeout=10)
        conn.request('POST', '/admin/opencode/' + action, '{}', {'X-Launcher-Token': self.app.token, 'Content-Type': 'application/json'})
        response = conn.getresponse()
        code, value = response.status, json.load(response)
        conn.close()
        return code, value

    def test_apply_merge_repeat_and_exact_restore(self):
        settings = self.app.opencode
        target = settings.directory / 'opencode.jsonc'
        target.parent.mkdir(parents=True)
        original = b'\xef\xbb\xbf{\r\n// keep this comment\r\n"provider":{"cloud":{"options":{"apiKey":"fixture-secret"}}},"mcp":{"existing":{"type":"remote","url":"http://127.0.0.1:1/"}},"agent":{"build":{"prompt":"Keep my guidance"}},"disabled_providers":["llamadesk","unused"],"enabled_providers":["cloud"],\r\n}\r\n'
        target.write_bytes(original)
        code, status = self.call('apply')
        self.assertEqual(code, 200, status)
        self.assertEqual(Path(status['backup_path']).read_bytes(), original)
        changed = json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual(changed['provider']['cloud']['options']['apiKey'], 'fixture-secret')
        self.assertIn('existing', changed['mcp'])
        self.assertEqual(changed['model'], 'llamadesk/main')
        self.assertEqual(changed['small_model'], 'llamadesk/main')
        self.assertIn('llamadesk', changed['enabled_providers'])
        self.assertNotIn('llamadesk', changed['disabled_providers'])
        state = settings.state()
        tokens = {}
        for purpose, entry in state['keys'].items():
            tokens[purpose] = (settings.state_dir / entry['file']).read_text(encoding='utf-8')
            self.assertNotIn(tokens[purpose], target.read_text(encoding='utf-8'))
            self.assertEqual(bool(self.app.store.authenticate(tokens[purpose])['manage_workers']), purpose == 'workers')
        self.assertEqual(self.call('apply')[0], 200)
        self.assertEqual(len(self.app.store.keys()), 2)
        self.assertEqual(json.loads(target.read_text())['agent']['build']['prompt'].count('Keep my guidance'), 1)
        edited = target.read_bytes() + b'\n// a later user change\n'
        target.write_bytes(edited)
        code, restored = self.call('restore')
        self.assertEqual(code, 200, restored)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(Path(restored['current_backup_path']).read_bytes(), edited)
        self.assertFalse(settings.status()['applied'])
        for token in tokens.values():
            self.assertIsNone(self.app.store.authenticate(token))
        self.assertEqual(self.call('restore')[0], 200)
        self.assertEqual(target.read_bytes(), original)

    def test_new_file_restore_and_owner_protection(self):
        from opencode_config import OpenCodeSettings
        settings = self.app.opencode
        code, status = self.call('apply')
        self.assertEqual(code, 200)
        target = Path(status['config_path'])
        self.assertTrue(target.exists())
        other = OpenCodeSettings(Store(self.folder / 'other-data'), settings.directory)
        with self.assertRaisesRegex(ValueError, 'Another launcher'):
            other.restore()
        self.assertTrue(target.exists())
        self.assertEqual(self.call('restore')[0], 200)
        self.assertFalse(target.exists())

    def test_failed_write_keeps_original_and_revokes_new_keys(self):
        import opencode_config
        settings = self.app.opencode
        target = settings.target()
        target.parent.mkdir(parents=True)
        original = b'{"model":"cloud/original"}\n'
        target.write_bytes(original)
        write = opencode_config.atomic_write
        def fail_target(path, content):
            if path == target:
                raise OSError('fixture write failure')
            write(path, content)
        with patch('opencode_config.atomic_write', fail_target):
            self.assertEqual(self.call('apply')[0], 500)
        self.assertEqual(target.read_bytes(), original)
        self.assertFalse(settings.status()['applied'])
        self.assertTrue(all(key['revoked'] for key in self.app.store.keys()))
        self.assertEqual(list((settings.state_dir / 'credentials').glob('*.key')), [])

    def test_jsonc_strings_and_invalid_token_boundaries(self):
        from opencode_config import read_jsonc
        raw = b'{"url":"https://example.test/a//b", "text":"/*literal*/,}", "ok":true, /* trailing */ }'
        self.assertEqual(read_jsonc(raw), {'url': 'https://example.test/a//b', 'text': '/*literal*/,}', 'ok': True})
        with self.assertRaises(ValueError):
            read_jsonc(b'{"invalid":1/*not a join*/2}')

    def test_missing_credential_rotates_and_revokes_old_key(self):
        self.assertEqual(self.call('apply')[0], 200)
        settings = self.app.opencode
        old = settings.state()['keys']['workers']
        path = settings.state_dir / old['file']
        token = path.read_text()
        path.unlink()
        self.assertEqual(self.call('apply')[0], 200)
        self.assertIsNone(self.app.store.authenticate(token))
        self.assertEqual(len(self.app.store.keys()), 3)
        self.assertEqual(self.call('restore')[0], 200)
        self.assertTrue(all(key['revoked'] for key in self.app.store.keys()))

    def test_output_budget_defaults_to_window_and_honors_explicit_override(self):
        exported = self.app.manager.opencode(self.app.api_url)
        models = exported['provider']['llamadesk']['models']
        self.assertEqual(models['main']['limit'], {'context': 262144, 'output': 262144})
        self.assertEqual(models['worker']['limit'], {'context': 32768, 'output': 32768})
        config = self.app.store.config()
        config['profiles'][0]['opencode'] = {'main_output': 8192}
        self.app.manager.save(config)
        self.assertEqual(self.app.manager.opencode(self.app.api_url)['provider']['llamadesk']['models']['main']['limit']['output'], 8192)
        config['profiles'][0]['opencode']['main_output'] = 0
        self.app.manager.save(config)
        self.assertEqual(self.app.manager.opencode(self.app.api_url)['provider']['llamadesk']['models']['main']['limit']['output'], 262144)




class OpenCodeFollowFake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, value=None):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        if value is not None:
            self.wfile.write(dumps(value).encode())

    def do_GET(self):
        if self.headers.get('Authorization') != 'Basic ' + base64.b64encode(b'opencode:fixture-password').decode():
            self.reply(401)
            return
        url = urlsplit(self.path)
        if url.path == '/api/session':
            query = parse_qs(url.query)
            self.server.queries.append(query)
            offset = int(query.get('cursor', ['0'])[0])
            entries = list(self.server.sessions.values())
            self.reply(200, dict(data=entries[offset:offset + 2], cursor={'next': str(offset + 2) if offset + 2 < len(entries) else None}))
        else:
            key = unquote(url.path.rsplit('/', 1)[-1])
            session = self.server.sessions.get(key)
            self.reply(200, dict(data=session)) if session else self.reply(404)

    def do_POST(self):
        if self.path == '/api/location/reload':
            self.server.reloads += 1
            self.reply(204)
            return
        key = unquote(urlsplit(self.path).path.split('/')[-2])
        if key in self.server.failures:
            self.reply(503)
            return
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.sessions[key]['model'] = body['model']
        self.server.changed.append(key)
        self.reply(204)


class OpenCodeFollow(unittest.TestCase):
    call = OpenCodeIntegration.call

    def setUp(self):
        OpenCodeIntegration.setUp(self)
        self.fake = ThreadingHTTPServer(('127.0.0.1', 0), OpenCodeFollowFake)
        self.fake.sessions = {}
        self.fake.changed, self.fake.queries, self.fake.failures = [], [], set()
        self.fake.reloads = 0
        threading.Thread(target=self.fake.serve_forever, daemon=True).start()
        path = self.folder / 'service.json'
        path.write_text(dumps(dict(url='http://127.0.0.1:' + str(self.fake.server_port), password='fixture-password')), encoding='utf-8')
        self.app.opencode.service_path = path

    def tearDown(self):
        self.app.close()
        self.fake.shutdown()
        self.fake.server_close()
        self.temp.cleanup()

    def session(self, key, provider='llamadesk', model='old', **extra):
        self.fake.sessions[key] = dict(id=key, model=dict(providerID=provider, id=model), time={}, history=['original'], **extra)

    def test_follow_pages_global_change_and_restore(self):
        self.session('root-one')
        self.session('cloud', provider='cloud')
        self.session('child', parentID='root-one', model='worker')
        self.session('archived')
        self.fake.sessions['archived']['time']['archived'] = 1
        self.session('root-two')
        self.session('role', agent='worker-translator', model='worker')
        self.assertEqual(self.call('apply')[0], 200)
        settings = self.app.opencode
        self.assertEqual(settings.follow_sessions(ready=lambda _: False)['reason'], 'model-not-ready')
        self.assertEqual(self.fake.changed, [])
        result = settings.follow_sessions(ready=lambda _: True)
        self.assertEqual(result['state'], 'synced')
        self.assertEqual(set(self.fake.changed), {'root-one', 'root-two'})
        self.assertEqual(self.fake.reloads, 1)
        settings.follow_sessions()
        self.assertEqual(self.fake.reloads, 1)
        from opencode_config import OpenCodeSettings
        resumed = OpenCodeSettings(self.app.store, settings.directory, settings.service_path)
        resumed.follow_sessions()
        self.assertEqual(self.fake.reloads, 1)
        self.assertGreater(len(self.fake.queries), 1)
        self.assertEqual(self.fake.queries[0]['parentID'], ['null'])
        self.assertEqual(self.fake.sessions['root-one']['history'], ['original'])
        self.assertEqual(self.fake.sessions['child']['model']['id'], 'worker')
        target = settings.target()
        config = json.loads(target.read_text(encoding='utf-8'))
        config['model'] = 'llamadesk/second'
        target.write_text(dumps(config), encoding='utf-8')
        settings.follow_sessions()
        self.assertEqual(self.fake.sessions['root-one']['model']['id'], 'second')
        self.assertEqual(self.fake.sessions['cloud']['model']['providerID'], 'cloud')
        self.assertEqual(self.call('restore')[0], 200)
        count = len(self.fake.changed)
        self.assertEqual(settings.follow_sessions()['state'], 'disabled')
        self.assertEqual(len(self.fake.changed), count)

    def test_partial_failure_retries_without_blocking_other_sessions(self):
        self.session('unavailable')
        self.session('available')
        self.fake.failures.add('unavailable')
        self.assertEqual(self.call('apply')[0], 200)
        result = self.app.opencode.follow_sessions()
        self.assertEqual(result['state'], 'error')
        self.assertIn('unavailable', result['error'])
        self.assertEqual(self.fake.sessions['available']['model']['id'], 'main')
        self.fake.failures.clear()
        self.assertEqual(self.app.opencode.follow_sessions()['state'], 'synced')
        self.assertEqual(self.fake.sessions['unavailable']['model']['id'], 'main')

    def test_save_default_applies_config_and_follows(self):
        self.session('existing')
        with patch.object(self.app, 'opencode_model_ready', return_value=True):
            self.assertEqual(self.call('apply')[0], 200)
            settings = self.app.opencode
            config = self.app.store.config()
            alternate = json.loads(dumps(config['profiles'][0]))
            alternate.update(id='alternate', api_models=['second'], argv=['--alias', 'second', '--device', 'none', '--ctx-size', '131072', '--parallel', '1'])
            config['profiles'].append(alternate)
            config['default_profile'] = 'alternate'
            conn = http.client.HTTPConnection('127.0.0.1', self.app.admin.server_port, timeout=10)
            conn.request('POST', '/admin/config', dumps(config), {'X-Launcher-Token': self.app.token, 'Content-Type': 'application/json'})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            result = json.load(response)
            conn.close()
            self.assertNotIn('error', result['opencode'])
            applied = json.loads(settings.target().read_text(encoding='utf-8'))
            self.assertEqual(applied['model'], 'llamadesk/second')
            self.assertEqual(applied['provider']['llamadesk']['models']['second']['limit']['context'], 131072)
            self.assertEqual(applied['agent']['worker-translator']['model'], 'llamadesk/worker')
            self.assertEqual(self.fake.sessions['existing']['model']['id'], 'second')
            raw = settings.target().read_bytes()
            settings.sync_saved(lambda: self.app.manager.opencode(self.app.api_url))
            self.assertEqual(settings.target().read_bytes(), raw)
            self.assertEqual(len(self.app.store.keys()), 2)


class StrataFake(Fake):
    loaded = True

    def do_GET(self):
        if self.path.startswith("/health"):
            self.reply(dict(service="strata", status="ok", loaded=self.loaded, max_context=262144, model="strata-test"))
        elif self.path.startswith("/metrics"):
            self.reply(dict(engine=dict(model="strata-test", max_context=262144, images=False),
                live=dict(state="generating" if self.loaded else "unloaded", queued=2, prompt_tokens=215040,
                          generated=32, max_tokens=512, tok_s=25.2),
                totals=dict(since=42, requests=2, prompt_tokens=1000, reused=400, output_tokens=64,
                            prompt_ms=600, decode_ms=3200, drafts_offered=50, drafts_accepted=40)))
        else:
            super().do_GET()


class T10ClockPlacement(unittest.TestCase):
    def test_clock_placement_ignores_cuda_enumeration(self):
        with patch.object(t10_clocks, "windows_driver", return_value=True):
            process = type("Process", (), {"pid": 123})()
            model = t10_clocks.ModelClocks(process, {}, {}, self.fail)
        with patch.object(model, "claim") as claim:
            model.observe("llama_prepare_model_devices: using device CUDA0 (Tesla T10) (00000000:05:00.0)")
            model.observe("llama_prepare_model_devices: using device CUDA1 (Tesla T10) (0000:08:00.0)")
            model.observe("load_tensors: CUDA_Host model buffer size = 50.00 MiB")
            model.observe("load_tensors: CUDA1 model buffer size = 0.00 MiB")
            claim.assert_not_called()
            model.observe("load_tensors: CUDA0 model buffer size = 25.10 MiB")
            claim.assert_called_once_with("pci-0000:05:00.0")
            claim.reset_mock()
            model.observe("llama_prepare_model_devices: creating a Meta device with 2 devices")
            for i in range(2):
                model.observe(f"llama_prepare_model_devices: - device {i}: CUDA{i}")
            model.observe("load_tensors: Meta() model buffer size = 3.20 MiB")
            self.assertEqual([call.args[0] for call in claim.call_args_list], ["pci-0000:05:00.0", "pci-0000:08:00.0"])

    def test_clock_diagnostics_copy_the_command(self):
        args = ["llama-server", "-lv", "1", "--log-disable", "--other", "x"]
        with patch.object(t10_clocks, "windows_driver", return_value=True):
            self.assertEqual(t10_clocks.placement_command(args, {}), ["llama-server", "-lv", "4", "--other", "x"])
            self.assertEqual(t10_clocks.placement_command(["server", "--verbosity=5"], {}), ["server", "--verbosity=5"])
        self.assertEqual(args[2], "1")
        with patch.object(t10_clocks, "windows_driver", return_value=False):
            self.assertEqual(t10_clocks.placement_command(args, {}), args)


class StrataCompatibility(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows process ownership")
    def test_reconnect_legacy_listener_then_start_new_server(self):
        import core
        import strata_process
        with tempfile.TemporaryDirectory() as tmp, patch.object(t10_clocks, "windows_driver", return_value=False):
            root = Path(tmp)
            data = root / "launcher data"
            port = free_port()
            profile = self.profile(port)
            profile["cwd"] = str(root)
            script = root / "terminal/serve/server.py"
            script.parent.mkdir(parents=True)
            script.write_text("import http.server, sys\n"
                              "http.server.HTTPServer(('127.0.0.1', int(sys.argv[-1])), http.server.BaseHTTPRequestHandler).serve_forever()\n",
                              encoding="utf-8")
            store = Store(data)
            config = store.config()
            config.update(profiles=[profile], selected=profile["id"], default_profile=profile["id"])
            store.save(config)
            cmd, env = strata_backend.command(profile, data)
            with subprocess.Popen(cmd, cwd=root, env=env, **WINDOWS) as legacy:
                try:
                    def listening():
                        with socket.socket() as sock:
                            return sock.connect_ex(("127.0.0.1", port)) == 0
                    wait_for(listening)
                    log = core.engine_logfile(data, profile["id"])
                    log.write_text(f"Started pid {legacy.pid}, created 1\n", encoding="utf-8")
                    self.assertIsNone(strata_process.recover(profile, data, target_for(profile), log))
                    log.write_text(f"Started pid {legacy.pid}\n", encoding="utf-8")
                    app = Application(data, admin_port=0, api_port=0)
                    app.start()
                    try:
                        status = app.manager.state(profile["id"])
                        self.assertTrue(status["owned"])
                        self.assertEqual(status["pid"], legacy.pid)
                        app.manager.stop(profile["id"])
                        legacy.wait(timeout=5)
                        next_server = app.manager.start(profile["id"])
                        self.assertTrue(next_server["owned"])
                        wait_for(listening)
                    finally:
                        app.close()
                finally:
                    if legacy.poll() is None:
                        legacy.kill()
                self.assertFalse(listening())

    def profile(self, port):
        return dict(id="strata", name="Strata test", backend="strata", binary=sys.executable,
                    cwd=str(Path(__file__).parent), argv=["--max-context", "262144"], env={},
                    strata_python=sys.executable, strata=dict(tokenizer="tokenizer", host="127.0.0.1", port=port),
                    upstream_url="", upstream_key="", monitor_model="", request_timeout=1)

    def test_terminal_checkout_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            terminal = root / "terminal"
            server = terminal / "serve/server.py"
            server.parent.mkdir(parents=True)
            server.touch()
            python = terminal / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
            python.parent.mkdir(parents=True)
            python.touch()
            profile = self.profile(8080)
            profile.update(cwd=str(root), strata_python="", binary="engine/strata.exe")
            command, _ = strata_backend.command(profile, root / "data")
            self.assertEqual(command[:3], [str(python), "-u", str(server)])
            config = json.loads(Path(command[command.index("--config") + 1]).read_text(encoding="utf-8"))
            self.assertEqual(config["cwd"], str(root))
            self.assertEqual(config["exe"], str(root / "engine/strata.exe"))

    def test_monitor_proxy_and_external_ownership(self):
        fake = ThreadingHTTPServer(("127.0.0.1", 0), StrataFake)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as directory:
            app = Application(directory, admin_port=0, api_port=0, timeout=0.05)
            app.start()
            try:
                profile = self.profile(fake.server_port)
                config = app.store.config()
                config.update(profiles=[profile], selected="strata")
                app.store.save(config)
                app.manager.start("strata", attach=True)
                state = wait_for(lambda: app.manager.state() if app.manager.state().get("backend") == "strata" else None)
                self.assertEqual(state["slots"][0]["n_prompt_tokens"], 215072)
                self.assertEqual(state["slots"][0]["next_token"][0]["n_remain"], 480)
                self.assertEqual(state["metrics"]["prompt_tokens_total"], 600)
                self.assertEqual(state["metrics"]["predicted_tokens_seconds"], 25.2)
                self.assertEqual(state["process_start"], 42)
                key = app.store.create_key("strata-test")
                conn = http.client.HTTPConnection("127.0.0.1", app.api.server_port, timeout=5)
                conn.request("POST", "/v1/chat/completions", dumps(dict(case="delay", model="strata", messages=[])),
                             {"Authorization": "Bearer " + key["token"], "Content-Type": "application/json"})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["usage"]["completion_tokens"], 3)
                conn.close()
                row = wait_for(lambda: next((r for r in app.store.rows({}) if r["state"] == "complete"), None))
                self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (10, 4, 3))
                StrataFake.loaded = False
                wait_for(lambda: app.manager.state()["state"] == "unloaded")
                self.assertEqual(app.manager.state()["slots"], [])
                app.manager.stop()
                check = http.client.HTTPConnection("127.0.0.1", fake.server_port)
                check.request("GET", "/health")
                response = check.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
                check.close()
            finally:
                StrataFake.loaded = True
                app.close()
                fake.shutdown()
                fake.server_close()

    def test_owned_python_service_and_config_isolation(self):
        with tempfile.TemporaryDirectory(prefix="strata launcher space ") as directory:
            root = Path(directory)
            (root / "serve").mkdir()
            (root / "serve/__init__.py").write_text("")
            stub = ("import argparse,json,sys\n"
                    f"sys.path.insert(0,{str(Path(__file__).parent)!r})\n"
                    "from verify import StrataFake,ThreadingHTTPServer\n"
                    "p=argparse.ArgumentParser();p.add_argument('--engine');p.add_argument('--config');p.add_argument('--host');p.add_argument('--port',type=int,default=8095);a=p.parse_args()\n"
                    "c=json.load(open(a.config,encoding='utf-8'));ThreadingHTTPServer((a.host or c['host'],a.port),StrataFake).serve_forever()\n")
            (root / "serve/server.py").write_text(stub, encoding="utf-8")
            app = Application(root / "data", admin_port=0, api_port=0)
            app.start()
            try:
                profile = self.profile(free_port())
                profile.update(cwd=str(root), env={"STRATA_TEST": "kept"})
                profile["strata"]["gpu"] = [1, 2, 0]
                config = app.store.config()
                config.update(profiles=[profile], selected="strata")
                app.store.save(config)
                app.manager.start("strata")
                wait_for(lambda: app.manager.state()["state"] == "ready")
                proc = app.manager.process
                self.assertEqual(proc.args[1:4], ["-u", "-m", "serve.server"])
                runtime = json.loads(Path(proc.args[proc.args.index('--config') + 1]).read_text(encoding="utf-8"))
                self.assertEqual(proc.args[proc.args.index('--port') + 1], str(profile['strata']['port']))
                self.assertEqual(runtime["args"], profile["argv"])
                self.assertEqual(runtime["gpu"], [1, 2, 0])
                self.assertEqual(runtime["env"], {"STRATA_TEST": "kept"})
                self.assertNotIn("args", app.store.profile()["strata"])
                app.manager.stop()
                self.assertIsNotNone(proc.poll())
            finally:
                app.close()

    def test_settings_and_indented_help(self):
        profile = self.profile(8080)
        profile.pop("request_timeout")
        validate_profile(profile)
        self.assertEqual(target_for(profile)["request_timeout"], 3600)
        profile["strata"]["host"] = "0.0.0.0"
        with self.assertRaises(ValueError):
            validate_profile(profile)
        profile["upstream_key"] = "local-test-key"
        validate_profile(profile)
        self.assertEqual(target_for(profile)["url"], "http://127.0.0.1:8080")
        profile["opencode"] = {"workers": 1}
        with self.assertRaises(ValueError):
            validate_profile(profile)
        options = parse_help("  --max-context N     Context size\n  --mmap-experts      Use file mapping\n")
        self.assertEqual([o["aliases"] for o in options], [["--max-context"], ["--mmap-experts"]])
        self.assertEqual(options[0]["hint"], "N")

    def test_shared_shard_reuses_one_file_across_models(self):
        with tempfile.TemporaryDirectory(prefix="shared shard space ") as directory:
            root = Path(directory)
            shared = root / "shared table.gguf"
            shared.write_bytes(b"GGUF shared n-gram fixture")
            digest = hashlib.sha256(shared.read_bytes()).hexdigest()
            companions = []
            for quant in ("IQ2_XS", "IQ3_XXS"):
                native = root / (quant + "-00001-of-00002.gguf")
                native.write_bytes(b"GGUF model fixture")
                profile = self.profile(8080)
                profile.update(cwd=str(root), argv=["--native", native.name, "--ple-gguf=old.gguf", "--max-context", "262144"],
                               strata_shared_shard=dict(path=shared.name, sha256=digest))
                args = strata_backend.shared_shard_args(profile, root / "data")
                companion = root / (quant + "-00002-of-00002.gguf")
                companions.append(companion)
                self.assertTrue(os.path.samefile(shared, companion))
                self.assertEqual(args[args.index("--ple-gguf") + 1], str(companion.resolve()))
                self.assertEqual(args.count("--ple-gguf"), 1)
                self.assertEqual(args[args.index("--native") + 1], str(native.resolve()))
                self.assertIn("--ple-gguf=old.gguf", profile["argv"])
                self.assertEqual(strata_backend.shared_shard_args(profile, root / "data"), args)
            companions[0].unlink()
            self.assertEqual(shared.read_bytes(), b"GGUF shared n-gram fixture")
            self.assertTrue(os.path.samefile(shared, companions[1]))

    def test_shared_shard_rejects_bad_hash_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "model-00001-of-00002.gguf"
            companion = root / "model-00002-of-00002.gguf"
            source = root / "shared.gguf"
            native.write_bytes(b"GGUF model")
            source.write_bytes(b"GGUF table")
            profile = self.profile(8080)
            profile.update(cwd=str(root), argv=["--native", native.name], strata_shared_shard=dict(path=source.name, sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                strata_backend.shared_shard_args(profile, root / "data")
            self.assertFalse(companion.exists())
            profile["strata_shared_shard"]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            companion.write_bytes(b"keep this file")
            with self.assertRaisesRegex(ValueError, "002"):
                strata_backend.shared_shard_args(profile, root / "data")
            self.assertEqual(companion.read_bytes(), b"keep this file")
            companion.unlink()
            strata_backend.shared_shard_args(profile, root / "data")
            source.write_bytes(b"file changed after verification")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                strata_backend.shared_shard_args(profile, root / "data")
            self.assertTrue(os.path.samefile(source, companion))

    def test_shared_shard_runtime_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "serve").mkdir()
            (root / "serve/server.py").write_text("")
            native = root / "model-00001-of-00002.gguf"
            native.write_bytes(b"GGUF model")
            source = root / "table.gguf"
            source.write_bytes(b"GGUF table")
            profile = self.profile(8080)
            profile.update(cwd=str(root), argv=["--native=" + native.name, "--ple-gguf", "old.gguf"],
                           strata_shared_shard=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            command, _ = strata_backend.command(profile, root / "data")
            runtime = json.loads(Path(command[command.index("--config") + 1]).read_text(encoding="utf-8"))
            table = Path(runtime["args"][runtime["args"].index("--ple-gguf") + 1])
            self.assertTrue(os.path.samefile(table, source))
            self.assertNotIn("strata_shared_shard", runtime)
            app = Application(root / "http-data", admin_port=0, api_port=0)
            app.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", app.admin.server_port, timeout=10)
                conn.request("POST", "/admin/strata-shared-shard", dumps(dict(profile=profile)),
                             {"Content-Type": "application/json", "X-Launcher-Token": app.token})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertTrue(os.path.samefile(json.loads(response.read())["path"], source))
                self.assertIsNone(app.manager.process)
                conn.close()
            finally:
                app.close()
            for invalid in (None, {"path": "x"}, {"path": "", "sha256": "0" * 64}, {"path": "x", "sha256": "wrong"}):
                profile["strata_shared_shard"] = invalid
                with self.assertRaises(ValueError):
                    validate_profile(profile)


class CodexCompatibility(unittest.TestCase):
    def profile(self):
        return dict(id="local", name="Local", backend="strata", binary=sys.executable, argv=["--max-context","262144"],
                    strata={"tokenizer":"tokenizer"}, monitor_model="strata")

    def test_config_switch_and_exact_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); home=root/'codex'; home.mkdir()
            original=b'# Keep comments\r\nmodel = "old-model" # keep note\r\nmodel_provider = "custom"\r\n[model_providers.custom]\r\nbase_url = "https://example.invalid/v1"\r\nexperimental_bearer_token = "original-secret"\r\n[features]\r\napps = true\r\n[mcp_servers.existing]\r\ncommand = "existing-tool"\r\n'
            (home/'config.toml').write_bytes(original)
            store=Store(root/'data'); manager=codex_config.CodexConfig(store,'http://127.0.0.1:8788/v1',home)
            preview=manager.preview(self.profile())
            self.assertNotIn('original-secret',preview['preview'])
            changed=manager.apply(self.profile(),None,None,preview['expected_sha256'])
            config=codex_config.tomlkit.parse((home/'config.toml').read_text())
            self.assertEqual(config['model_provider'],'local_launcher')
            self.assertNotIn('sandbox_mode',config)
            self.assertTrue(config['features']['apps'])
            self.assertEqual(config['mcp_servers']['existing']['command'],'existing-tool')
            self.assertEqual(set(config['mcp_servers']),{'existing'})
            self.assertIn('# Keep comments',(home/'config.toml').read_text())
            self.assertTrue(store.authenticate(config['model_providers']['local_launcher']['experimental_bearer_token']))
            again=manager.apply(self.profile(),None,None,changed['state']['sha256'])
            self.assertEqual(len(store.keys()),1)
            self.assertEqual(again['state']['restore_id'],changed['backup']['id'])
            restored=manager.restore(None,changed['backup']['id'],again['state']['sha256'],changed['backup']['sha256'])
            self.assertEqual((home/'config.toml').read_bytes(),original)
            self.assertEqual(restored['state']['provider'],'custom')

    def test_restore_checks_and_existing_backups(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); home=root/'codex';home.mkdir();file=home/'config.toml'
            file.write_text('model="original"\n'); legacy=home/'config.toml.bak_example';legacy.write_text('model="legacy"\n')
            manager=codex_config.CodexConfig(Store(root/'data'),'http://127.0.0.1:8788/v1',home)
            preview=manager.preview(self.profile());file.write_text('model="edited-elsewhere"\n')
            with self.assertRaises(ValueError):manager.apply(self.profile(),None,None,preview['expected_sha256'])
            self.assertEqual(file.read_text(),'model="edited-elsewhere"\n')
            state=manager.state();backup=next(b for b in state['backups'] if b['id'].startswith('legacy:'))
            manager.restore(None,backup['id'],state['sha256'],backup['sha256'])
            self.assertEqual(file.read_bytes(),legacy.read_bytes())
            b=manager.backup();saved=manager.directory(file.resolve())/(b['id']+'.toml');saved.write_text('model="tampered"')
            with self.assertRaises(ValueError):manager.restore(None,b['id'],manager.state()['sha256'],b['sha256'])
            self.assertEqual(file.read_bytes(),legacy.read_bytes())

    def test_missing_original_restores_absence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manager=codex_config.CodexConfig(Store(root/'data'),'http://127.0.0.1:8788/v1',root/'codex')
            r=manager.apply(self.profile(),None,None,'missing')
            manager.restore(None,r['backup']['id'],r['state']['sha256'],r['backup']['sha256'])
            self.assertFalse((root/'codex/config.toml').exists())

    def test_generation_budgets_and_request_overrides(self):
        p=self.profile()
        defaults=codex_config.settings(p)
        self.assertEqual(defaults['max_output'],8192)
        self.assertEqual(defaults['reasoning_budget_tokens'],0)
        p['codex']={'max_output':65536,'reasoning_budget_tokens':32768}
        defaults=codex_config.settings(p)
        req=codex_responses.Request({'input':'hello'},defaults)
        self.assertEqual(req.body['max_tokens'],65536)
        self.assertEqual(req.body['reasoning_budget_tokens'],32768)
        for budget in (0,12):
            req=codex_responses.Request({'input':'hello','max_output_tokens':96,'reasoning_budget_tokens':budget,'reasoning':{'effort':'none'}},defaults)
            self.assertEqual(req.body['max_tokens'],96)
            self.assertEqual(req.body['reasoning_budget_tokens'],budget)
            self.assertEqual(req.body['reasoning_effort'],'none')
        for key,values in [('max_output',[0,-1,True,1.5,'65536',262144]),('reasoning_budget_tokens',[-1,True,1.5,'0',65536])]:
            for bad in values:
                with self.subTest(setting=key,value=bad),self.assertRaises(ValueError):
                    codex_config.settings(p,{key:bad})
        for key,values in [('max_output_tokens',[0,-1,True,1.5,'65536',262144]),('reasoning_budget_tokens',[-1,True,1.5,'0',2097153])]:
            for bad in values:
                with self.subTest(request=key,value=bad),self.assertRaises(ValueError):
                    codex_responses.Request({'input':'hello',key:bad},defaults)
        p.pop('codex');p['strata']['reasoning_budget_tokens']=2048
        self.assertEqual(codex_config.settings(p)['reasoning_budget_tokens'],2048)
        self.assertEqual(codex_config.settings(p,{'reasoning_budget_tokens':0})['reasoning_budget_tokens'],0)

    def test_responses_tools_history_and_images(self):
        defaults=codex_config.settings(self.profile())
        req=codex_responses.Request(dict(model='strata',instructions='system',input=[
            {'role':'developer','content':'developer'},
            {'role':'user','content':[{'type':'input_text','text':'read image'},{'type':'input_image','image_url':'data:image/png;base64,eA=='}]},
            {'type':'function_call','name':'read','namespace':'files','call_id':'c1','arguments':'{"path":"x"}'},
            {'type':'function_call_output','call_id':'c1','output':'file data'},
            {'type':'custom_tool_call','name':'apply_patch','call_id':'c2','input':'patch text'},
            {'type':'custom_tool_call_output','call_id':'c2','output':'done'}],
            tools=[{'type':'namespace','name':'files','tools':[{'type':'function','name':'read','parameters':{'type':'object'}}]},
                   {'type':'custom','name':'apply_patch','description':'patch'}],stream=True),defaults)
        self.assertEqual(req.body['messages'][1]['role'],'system')
        self.assertEqual(req.body['messages'][2]['content'][1]['image_url']['url'],'data:image/png;base64,eA==')
        self.assertEqual(req.body['messages'][3]['tool_calls'][0]['function']['name'],'files__read')
        self.assertEqual(req.body['messages'][4]['tool_call_id'],'c1')
        self.assertEqual(json.loads(req.body['messages'][5]['tool_calls'][0]['function']['arguments']),{'input':'patch text'})
        response=codex_responses.Response(req);events=response.start()
        events+=response.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'id':'c3','function':{'name':'apply_patch','arguments':'{"input":"patch'}}]}}]})
        events+=response.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':' text"}'}}]},'finish_reason':'tool_calls'}],
                              'usage':{'prompt_tokens':10,'completion_tokens':3,'prompt_tokens_details':{'cached_tokens':4}}})
        events+=response.complete();final=events[-1]['response']
        self.assertEqual(final['output'][0]['type'],'custom_tool_call')
        self.assertEqual(final['output'][0]['input'],'patch text')
        self.assertEqual(final['usage']['input_tokens_details']['cached_tokens'],4)
        self.assertEqual([e['sequence_number'] for e in events],list(range(len(events))))
        self.assertEqual(events[-1]['type'],'response.completed')

    def test_tool_namespace_aliases_and_history(self):
        defaults=codex_config.settings(self.profile())
        for namespace in ('functions','long_namespace_'+'x'*60):
            for name,kind in (('exec_command','function'),('apply_patch','custom')):
                tools=[{'type':'namespace','name':namespace,'tools':[{'type':kind,'name':name}]}]
                req=codex_responses.Request({'input':'test','tools':tools},defaults)
                canonical=next(iter(req.tools))
                for returned in (name,namespace+'.'+name,namespace+'__'+name,canonical):
                    with self.subTest(namespace=namespace,name=returned):
                        response=codex_responses.Response(req)
                        args=json.dumps({'input':'PATCH_OK'} if kind=='custom' else {'cmd':'echo OK'})
                        response.feed({'choices':[{'message':{'tool_calls':[{'id':'tool1','function':{'name':returned,'arguments':args}}]},'finish_reason':'tool_calls'}]})
                        final=response.complete()[-1]['response']
                        item=final['output'][0]
                        self.assertEqual(final['status'],'completed')
                        self.assertEqual(item['name'],name)
                        self.assertEqual(item['namespace'],namespace)
                        self.assertEqual(item['call_id'],'tool1')
                        self.assertEqual(item['type'],'custom_tool_call' if kind=='custom' else 'function_call')
                        self.assertEqual(item.get('input') if kind=='custom' else json.loads(item['arguments'])['cmd'],'PATCH_OK' if kind=='custom' else 'echo OK')
                        replay=codex_responses.Request({'input':final['output'],'tools':tools},defaults)
                        self.assertEqual(replay.body['messages'][0]['tool_calls'][0]['function']['name'],canonical)

    def test_tool_names_wait_for_the_complete_streamed_header(self):
        req=codex_responses.Request({'input':'test','tools':[{'type':'namespace','name':'functions','tools':[{'type':'function','name':n} for n in ('exec_command','exec_command_extra')]}]},codex_config.settings(self.profile()))
        response=codex_responses.Response(req);events=response.start()
        for part in ('exec_command','_extra'):
            events+=response.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'id':'call1','function':{'name':part}}]}}]})
            self.assertEqual(response.output,[])
        for part in ('{"cmd":','"echo OK"}'):
            events+=response.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':part}}]}}]})
        events+=response.feed({'choices':[{'delta':{},'finish_reason':'tool_calls'}]})
        events+=response.complete()
        item=events[-1]['response']['output'][0]
        self.assertEqual(item['name'],'exec_command_extra')
        self.assertEqual(item['namespace'],'functions')
        self.assertEqual(item['arguments'],'{"cmd":"echo OK"}')
        self.assertEqual([e['sequence_number'] for e in events],list(range(len(events))))
        self.assertEqual(''.join(e['delta'] for e in events if e['type']=='response.function_call_arguments.delta'),item['arguments'])
        empty=codex_responses.Response(req)
        empty.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'id':'call2','function':{'name':'exec_command'}}]}}]})
        empty.feed({'choices':[{'delta':{},'finish_reason':'tool_calls'}]})
        self.assertEqual(empty.complete()[-1]['response']['output'][0]['arguments'],'{}')
        changed=codex_responses.Response(req)
        changed.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'name':'exec_command','arguments':'{}'}}]}}]})
        with self.assertRaisesRegex(ValueError,'changed a tool name'):
            changed.feed({'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'name':'_extra'}}]}}]})

    def test_tool_aliases_remain_declared_and_unambiguous(self):
        defaults=codex_config.settings(self.profile())
        tools=[{'type':'namespace','name':ns,'tools':[{'type':'function','name':'exec_command'}]} for ns in ('functions','other')]
        req=codex_responses.Request({'input':'test','tools':tools},defaults)
        for bad in ('exec_command','missing','undeclared.exec_command','other__missing'):
            response=codex_responses.Response(req)
            response.feed({'choices':[{'message':{'tool_calls':[{'id':'call1','function':{'name':bad,'arguments':'{}'}}]},'finish_reason':'tool_calls'}]})
            with self.subTest(name=bad),self.assertRaisesRegex(ValueError,'unknown tool'):
                response.complete()
            self.assertEqual(response.output,[])
        self.assertEqual(req.tool_alias('functions.exec_command'),'functions__exec_command')
        exact=codex_responses.Request({'input':'test','tools':tools+[{'type':'function','name':'exec_command'}]},defaults)
        self.assertEqual(exact.tool_alias('exec_command'),'exec_command')
        dotted=codex_responses.Request({'input':'test','tools':[{'type':'function','name':'functions.exec_command'}]},defaults)
        self.assertEqual(dotted.tool_alias('exec_command'),'functions.exec_command')

    def test_responses_truncation_and_unsupported_input(self):
        defaults=codex_config.settings(self.profile())
        req=codex_responses.Request({'input':'hello'},defaults);r=codex_responses.Response(req)
        r.feed({'choices':[{'delta':{'content':'partial'}}]})
        with self.assertRaises(ValueError):r.complete()
        r.feed({'choices':[{'delta':{},'finish_reason':'length'}]});end=r.complete()[-1]
        self.assertEqual(end['type'],'response.incomplete')
        self.assertIsNone(end['response']['usage'])
        with self.assertRaises(ValueError):codex_responses.Request({'input':'x','previous_response_id':'other'},defaults)

    def test_tool_image_output_is_preserved(self):
        image={'type':'input_image','image_url':'data:image/png;base64,eA==','detail':'original'}
        req=codex_responses.Request({'input':[{'type':'function_call_output','call_id':'image_read','output':[{'type':'input_text','text':'image result'},image]}]},codex_config.settings(self.profile()))
        message=req.body['messages'][0]
        self.assertEqual(message['role'],'tool')
        self.assertEqual(message['content'][0]['text'],'image result')
        self.assertEqual(message['content'][1]['image_url'],{'url':image['image_url'],'detail':'original'})

    def test_web_search_and_deferred_tool_history(self):
        req=codex_responses.Request({'input':'look up release date','tools':[{'type':'web_search','external_web_access':False},{'type':'tool_search','execution':'client'}]},codex_config.settings(self.profile()))
        response=codex_responses.Response(req)
        response.feed({'choices':[{'message':{'tool_calls':[{'id':'web1','type':'function','function':{'name':'launcher_web_search','arguments':'{"query":"official release date"}'}}]},'finish_reason':'tool_calls'}]})
        self.assertEqual(len(response.hosted_calls()),1)
        self.assertEqual(response.output,[])
        n,events=response.search_start('official release date')
        events+=response.search_done(n,'Source: https://example.org/release')
        events+=response.complete(final=False)
        response.feed({'choices':[{'message':{'content':'The cited date'},'finish_reason':'stop'}]})
        final=response.complete()[-1]['response']
        self.assertEqual(final['status'],'completed')
        self.assertEqual(final['output'][0]['type'],'web_search_call')
        replay=codex_responses.Request({'input':final['output']},codex_config.settings(self.profile()))
        self.assertIn('https://example.org/release',str(replay.body['messages']))
        req=codex_responses.Request({'input':[
            {'type':'tool_search_call','call_id':'discover','execution':'client','arguments':{'query':'browser'}},
            {'type':'tool_search_output','call_id':'discover','execution':'client','status':'completed','tools':[{'type':'function','name':'browser_open','parameters':{'type':'object'}}]}],
            'tools':[{'type':'tool_search','execution':'client'}]},codex_config.settings(self.profile()))
        self.assertIn('browser_open',req.tools)
        self.assertEqual(req.body['messages'][1]['tool_call_id'],'discover')

    def test_catalog_and_search_provider_survive_repeated_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);home=root/'home';home.mkdir()
            original='model="original"\nmodel_provider="upstream"\n[model_providers.upstream]\nbase_url="https://example.invalid/v1"\nexperimental_bearer_token="private-token"\n'
            (home/'config.toml').write_text(original)
            manager=codex_config.CodexConfig(Store(root/'data'),'http://127.0.0.1:8788/v1',home)
            first=manager.apply(self.profile(),None,None,manager.state()['sha256'])
            manager.apply(self.profile(),None,None,first['state']['sha256'])
            provider=manager.search_provider()
            self.assertEqual(provider['model'],'original')
            self.assertEqual(provider['headers']['Authorization'],'Bearer private-token')
            config=manager.parse((home/'config.toml').read_bytes())
            model=json.loads(Path(config['model_catalog_json']).read_text())['models'][0]
            self.assertEqual(model['slug'],'strata')
            self.assertTrue(model['include_plugin_usage_instructions'])
            self.assertEqual(model['input_modalities'],['text','image'])

class CodexChatFake(StrataFake):
    seen=[]
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.seen.append(body)
        usage={'prompt_tokens':10,'completion_tokens':3,'prompt_tokens_details':{'cached_tokens':4}}
        if body.get('stream'):
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Connection','close');self.end_headers();self.close_connection=True
            for chunk in [{'choices':[{'delta':{'reasoning_content':'checking'}}]},
                          {'choices':[{'delta':{'content':'35'},'finish_reason':'stop'}]}, {'choices':[],'usage':usage}]:
                self.wfile.write(('data: '+dumps(chunk)+'\n\n').encode());self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n')
        else:self.reply({'choices':[{'message':{'role':'assistant','content':'35'},'finish_reason':'stop'}],'usage':usage})


class CodexHttp(unittest.TestCase):
    def test_bare_namespaced_tools_over_http(self):
        class Named(CodexChatFake):
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                name='apply_patch' if body['messages'][-1]['content']=='patch' else 'exec_command'
                args=json.dumps({'input':'PATCH_OK'} if name=='apply_patch' else {'cmd':'echo TOOL_OK'})
                self.seen.append(body)
                if body.get('stream'):
                    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Connection','close');self.end_headers();self.close_connection=True
                    chunks=[{'choices':[{'delta':{'tool_calls':[{'index':0,'id':'call_named','function':{'name':name[:4]}}]}}]},
                            {'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'name':name[4:]}}]}}]},
                            {'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':args}}]},'finish_reason':'tool_calls'}]},
                            {'choices':[],'usage':{'prompt_tokens':10,'completion_tokens':5}}]
                    for chunk in chunks:self.wfile.write(('data: '+dumps(chunk)+'\n\n').encode());self.wfile.flush()
                    self.wfile.write(b'data: [DONE]\n\n')
                else:self.reply({'choices':[{'message':{'tool_calls':[{'id':'call_named','function':{'name':name,'arguments':args}}]},'finish_reason':'tool_calls'}],'usage':{'prompt_tokens':10,'completion_tokens':5}})
        fake=ThreadingHTTPServer(('127.0.0.1',0),Named);threading.Thread(target=fake.serve_forever,daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app=Application(Path(directory)/'data',admin_port=0,api_port=0,codex_home=Path(directory)/'codex');app.start()
                try:
                    p=CodexCompatibility().profile();p['strata'].update(host='127.0.0.1',port=fake.server_port)
                    config=app.store.config();config.update(profiles=[p],selected=p['id']);app.store.save(config);app.manager.start(p['id'],attach=True)
                    key=app.store.create_key('test')
                    for stream in (False,True):
                        for name,kind in (('exec_command','function'),('apply_patch','custom')):
                            body={'input':'patch' if kind=='custom' else 'command','stream':stream,'tools':[{'type':'namespace','name':'functions','tools':[{'type':kind,'name':name}]}]}
                            conn=http.client.HTTPConnection('127.0.0.1',app.api.server_port,timeout=10)
                            conn.request('POST','/v1/responses',dumps(body),{'Authorization':'Bearer '+key['token'],'Content-Type':'application/json'})
                            response=conn.getresponse();raw=response.read();conn.close();self.assertEqual(response.status,200)
                            if stream:
                                events=[json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith('data: ')]
                                self.assertEqual(events[-1]['type'],'response.completed');final=events[-1]['response']
                            else:final=json.loads(raw)
                            self.assertEqual(final['status'],'completed')
                            item=final['output'][0];self.assertEqual(item['name'],name);self.assertEqual(item['namespace'],'functions')
                            self.assertEqual(item['type'],'custom_tool_call' if kind=='custom' else 'function_call')
                            self.assertEqual(item.get('input') if kind=='custom' else json.loads(item['arguments'])['cmd'],'PATCH_OK' if kind=='custom' else 'echo TOOL_OK')
                            self.assertEqual(Named.seen[-1]['tools'][0]['function']['name'],'functions__'+name)
                    rows=wait_for(lambda:[r for r in app.store.rows({}) if r['state']=='complete'])
                    self.assertEqual(len(rows),4)
                    self.assertFalse(any(r.get('error') for r in rows))
                finally:app.close()
        finally:fake.shutdown();fake.server_close()
    def test_upstream_rejection_details_reach_client_and_ledger(self):
        class Rejected(CodexChatFake):
            reply_body = b''
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(400)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(self.reply_body)))
                self.end_headers()
                self.wfile.write(self.reply_body)
        fake=ThreadingHTTPServer(('127.0.0.1',0),Rejected)
        threading.Thread(target=fake.serve_forever,daemon=True).start()
        with tempfile.TemporaryDirectory() as directory:
            app=Application(Path(directory)/'data',admin_port=0,api_port=0,codex_home=Path(directory)/'home');app.start()
            try:
                p=CodexCompatibility().profile();p['strata'].update(host='127.0.0.1',port=fake.server_port)
                config=app.store.config();config.update(profiles=[p],selected=p['id']);app.store.save(config)
                app.manager.start(p['id'],attach=True);key=app.store.create_key('test')
                cases=[(b'{"error":{"message":"vision encoder is disabled"},"private":"secret_token"}','vision encoder is disabled'),
                       (b'{"error":"prompt exceeds context"}','prompt exceeds context'),
                       (b'<html>private upstream debug page</html>',None)]
                for raw,detail in cases:
                    Rejected.reply_body=raw
                    for stream in (False,True):
                        conn=http.client.HTTPConnection('127.0.0.1',app.api.server_port,timeout=10)
                        conn.request('POST','/v1/responses',dumps({'input':'hello','stream':stream}),{'Authorization':'Bearer '+key['token'],'Content-Type':'application/json'})
                        response=conn.getresponse();body=json.loads(response.read());conn.close()
                        self.assertEqual(response.status,400)
                        expected='Upstream returned HTTP 400'+(': '+detail if detail else '')
                        self.assertEqual(body['error']['message'],expected)
                        self.assertNotIn('secret_token',str(body))
                wait_for(lambda:len([r for r in app.store.rows({}) if r['state']=='failed'])==6)
                rows=app.store.rows({})
                self.assertEqual(sum('vision encoder is disabled' in r['error'] for r in rows),2)
                self.assertTrue(all(r['status']==400 and r['input_tokens'] is None for r in rows))
            finally:app.close()
        fake.shutdown();fake.server_close()

    def test_hosted_search_is_only_used_when_called(self):
        class Chat(CodexChatFake):
            seen=[]
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.seen.append(body)
                called=any(m.get('role')=='tool' for m in body['messages'])
                if body.get('tool_choice')=='required' and not called:
                    message={'role':'assistant','content':'','tool_calls':[{'id':'call_web','type':'function','function':{'name':'launcher_web_search','arguments':'{"query":"public query"}'}}]}
                    finish='tool_calls'
                else:message={'role':'assistant','content':'Final answer'};finish='stop'
                self.reply({'choices':[{'message':message,'finish_reason':finish}],'usage':{'prompt_tokens':100,'completion_tokens':10}})
        fake=ThreadingHTTPServer(('127.0.0.1',0),Chat);threading.Thread(target=fake.serve_forever,daemon=True).start()
        with tempfile.TemporaryDirectory() as directory:
            app=Application(Path(directory)/'data',admin_port=0,api_port=0,codex_home=Path(directory)/'home');app.start()
            try:
                p=CodexCompatibility().profile();p['strata'].update(host='127.0.0.1',port=fake.server_port)
                config=app.store.config();config.update(profiles=[p],selected=p['id']);app.store.save(config);app.manager.start(p['id'],attach=True)
                key=app.store.create_key('test')
                def call(choice):
                    conn=http.client.HTTPConnection('127.0.0.1',app.api.server_port,timeout=10)
                    conn.request('POST','/v1/responses',dumps({'input':'private conversation sentinel','tools':[{'type':'web_search'}],'tool_choice':choice}),{'Authorization':'Bearer '+key['token'],'Content-Type':'application/json'})
                    r=conn.getresponse();out=json.loads(r.read());conn.close();self.assertEqual(r.status,200);return out
                with patch.object(app.codex,'search_provider',return_value={'model':'original'}),patch('app.codex_search.search',return_value={'text':'Official source https://example.org','usage':{'input_tokens':20,'output_tokens':5}}) as search:
                    call('auto');search.assert_not_called()
                    result=call('required');self.assertEqual(search.call_count,1)
                    self.assertEqual(search.call_args.args[1],'public query')
                    self.assertNotIn('private conversation sentinel',str(search.call_args.args[:3]))
                    self.assertEqual(result['output'][0]['type'],'web_search_call')
                    self.assertEqual(result['output'][-1]['content'][0]['text'],'Final answer')
                    self.assertEqual(result['usage']['input_tokens'],100)
                    wait_for(lambda:any(r['endpoint']=='/v1/responses' and r['input_tokens']==200 for r in app.store.rows({})))
                    rows=app.store.rows({})
                    self.assertTrue(any(r['endpoint']=='/codex/web-search' and r['state']=='complete' for r in rows))
                    self.assertTrue(any(r['endpoint']=='/v1/responses' and r['input_tokens']==200 for r in rows))
            finally:app.close()
        fake.shutdown();fake.server_close()

    def test_bridge_auth_usage_and_configuration_http(self):
        fake=ThreadingHTTPServer(('127.0.0.1',0),CodexChatFake);threading.Thread(target=fake.serve_forever,daemon=True).start()
        with tempfile.TemporaryDirectory() as directory:
            app=Application(Path(directory)/'data',admin_port=0,api_port=0,codex_home=Path(directory)/'codex');app.start()
            try:
                p=CodexCompatibility().profile();p['strata'].update(host='127.0.0.1',port=fake.server_port)
                config=app.store.config();config.update(profiles=[p],selected=p['id']);app.store.save(config);app.manager.start(p['id'],attach=True)
                key=app.store.create_key('Codex test')
                def call(path,body,admin=False,authorized=True):
                    conn=http.client.HTTPConnection('127.0.0.1',app.admin.server_port if admin else app.api.server_port,timeout=10)
                    headers={'Content-Type':'application/json'}
                    if authorized:headers.update({'X-Launcher-Token':app.token} if admin else {'Authorization':'Bearer '+key['token']})
                    conn.request('POST',path,dumps(body),headers);res=conn.getresponse();result=res.status,res.read();conn.close();return result
                self.assertEqual(call('/v1/responses',{'input':'hello'},authorized=False)[0],401)
                for stream in (False,True):
                    code,body=call('/v1/responses',{'model':'strata','input':'17+18','stream':stream})
                    self.assertEqual(code,200)
                    if stream:
                        events=[json.loads(x[6:]) for x in body.decode().splitlines() if x.startswith('data: ')]
                        self.assertEqual(events[-1]['type'],'response.completed')
                        value=events[-1]['response']
                    else:value=json.loads(body)
                    self.assertEqual(value['output'][-1]['content'][0]['text'],'35')
                    self.assertEqual(value['usage']['input_tokens_details']['cached_tokens'],4)
                for total,budget in ((65536,32768),(49152,0)):
                    p['codex']={'max_output':total,'reasoning_budget_tokens':budget}
                    config['profiles']=[p]
                    self.assertEqual(call('/admin/config',config,admin=True)[0],200)
                    self.assertEqual(Store(app.store.directory).profile(p['id'])['codex'],p['codex'])
                    for stream in (False,True):
                        self.assertEqual(call('/v1/responses',{'input':'new defaults','stream':stream})[0],200)
                        self.assertEqual(CodexChatFake.seen[-1]['max_tokens'],total)
                        self.assertEqual(CodexChatFake.seen[-1]['reasoning_budget_tokens'],budget)
                p['codex']['reasoning_budget_tokens']=16384
                self.assertEqual(call('/admin/config',config,admin=True)[0],200)
                for stream in (False,True):
                    self.assertEqual(call('/v1/responses',{'input':'request wins','stream':stream,'max_output_tokens':64,'reasoning_budget_tokens':0})[0],200)
                    self.assertEqual(CodexChatFake.seen[-1]['max_tokens'],64)
                    self.assertEqual(CodexChatFake.seen[-1]['reasoning_budget_tokens'],0)
                before=len(CodexChatFake.seen)
                self.assertEqual(call('/v1/responses',{'input':'invalid','max_output_tokens':0})[0],400)
                self.assertEqual(len(CodexChatFake.seen),before)
                self.assertFalse((Path(directory)/'codex/config.toml').exists())
                rows=wait_for(lambda:[r for r in app.store.rows({}) if r['state']=='complete'] or None)
                self.assertEqual(rows[0]['input_tokens'],10)
                self.assertEqual(rows[0]['cached_tokens'],4)
                code,body=call('/admin/codex/preview',{'profile':p},admin=True);self.assertEqual(code,200);preview=json.loads(body)
                code,body=call('/admin/codex/apply',{'profile':p,'path':preview['path'],'expected_sha256':preview['expected_sha256']},admin=True)
                self.assertEqual(code,200);applied=json.loads(body)
                code,body=call('/admin/codex/restore',{'path':preview['path'],'id':applied['backup']['id'],'backup_sha256':applied['backup']['sha256'],'expected_sha256':applied['state']['sha256']},admin=True)
                self.assertEqual(code,200)
                self.assertFalse(Path(preview['path']).exists())
            finally:app.close()
        fake.shutdown();fake.server_close()


if __name__ == "__main__":
    if "--fake" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--fake", action="store_true")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--fixture-model", default="test-model")
        parser.add_argument("--ctx-size")
        args = parser.parse_args()
        print("Fixture running; environment=" + os.environ.get("LAUNCHER_TEST", ""), flush=True)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Fake)
        server.model = args.fixture_model
        server.serve_forever()
    else:
        unittest.main(verbosity=2)
