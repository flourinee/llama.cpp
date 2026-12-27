#!/usr/bin/env python3
"""Run the local launcher and its separately authenticated inference API."""

import argparse
import csv
import ctypes
import http.client
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit

from core import DataDirectoryInUse, DataLock, Manager, ROOT, RouteError, Store, Usage, connection, dumps, validate_profile
from opencode_config import OpenCodeSettings
import strata_backend
import t10_clocks
import codex_config
import codex_responses
import codex_search


INFERENCE = {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/v1/embeddings", "/v1/rerank", "/completion", "/completions", "/embeddings", "/embedding", "/rerank"}
READ_API = {"/v1/models", "/models", "/props", "/health", "/v1/health", "/v1/stream"}
WRITE_API = INFERENCE | {"/tokenize", "/detokenize", "/apply-template", "/v1/responses/input_tokens", "/v1/chat/completions/input_tokens", "/v1/messages/count_tokens", "/v1/chat/completions/control", "/v1/streams/lookup"}
HOP_HEADERS = {"connection", "transfer-encoding", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade", "content-length", "content-encoding", "server", "date", "access-control-allow-origin"}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, address, app, admin=False):
        self.app, self.admin = app, admin
        super().__init__(address, Handler)

    def handle_error(self, request, address):
        self.app.manager.log("HTTP request handler failed; inspect launcher stderr for details")
        super().handle_error(request, address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LocalLlama/1"

    def log_message(self, fmt, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    @property
    def app(self):
        return self.server.app

    def respond(self, status, body, content_type="application/json; charset=utf-8", headers=None):
        if not isinstance(body, bytes):
            body = dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(body)

    def body(self):
        if self.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Compressed requests are unsupported; disable Codex features.enable_request_compression.")
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("Send Content-Length instead of a chunked request body")
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 64 * 1024 * 1024:
            raise ValueError("Request body exceeds 64 MiB")
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("Incomplete request body")
        return body

    def json_body(self):
        result = json.loads(self.body() or b"{}")
        if not isinstance(result, dict):
            raise ValueError("Request must be a JSON object")
        return result

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def do_DELETE(self):
        self.dispatch()

    def do_OPTIONS(self):
        self.respond(405, {"error": "Use the API from your local client; cross-origin browser access is disabled"})

    def dispatch(self):
        try:
            if self.server.admin:
                self.admin()
            else:
                token = self.headers.get("Authorization", "").removeprefix("Bearer ") or self.headers.get("X-Api-Key", "")
                client = self.app.store.authenticate(token)
                if not client:
                    self.respond(401, {"error": {"message": "Invalid or revoked launcher API key", "type": "authentication_error"}})
                    return
                if urlsplit(self.path).path.startswith("/v1/workers"):
                    if not client["manage_workers"]:
                        self.respond(403, {"error": {"message": "This API key cannot manage workers"}})
                        return
                    self.worker_control(urlsplit(self.path).path.removeprefix("/v1"), client["name"])
                else:
                    self.proxy(self.path, client)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except RouteError as exc:
            self.respond(exc.status, {"error": {"message": str(exc)}})
        except (ValueError, KeyError, TypeError) as exc:
            self.respond(400, {"error": str(exc)})
        except Exception as exc:
            self.app.manager.log("Management error: " + str(exc))
            self.respond(500, {"error": str(exc)})

    def admin(self):
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in allowed:
            self.respond(403, {"error": "Invalid management host"})
            return
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://" + h for h in allowed}:
            self.respond(403, {"error": "Cross-origin management access is disabled"})
            return
        path = urlsplit(self.path).path
        if self.command == "GET" and path in ("/", "/app.js", "/style.css", "/favicon.svg"):
            file = Path(__file__).parent / "static" / ("index.html" if path == "/" else path[1:])
            content = file.read_bytes().replace(b"__ADMIN_TOKEN__", self.app.token.encode())
            csp = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
            self.respond(200, content, mimetypes.guess_type(str(file))[0] or "text/plain", {"Content-Security-Policy": csp, "X-Frame-Options": "DENY"})
            return
        if not secrets.compare_digest(self.headers.get("X-Launcher-Token", ""), self.app.token):
            self.respond(403, {"error": "Reload the launcher page to refresh its management session"})
            return
        store, manager = self.app.store, self.app.manager
        query = {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}
        if path.startswith("/admin/workers"):
            self.worker_control(path.removeprefix("/admin"), "manual")
            return
        if path.startswith("/play/"):
            self.proxy(self.path.removeprefix("/play"), dict(id="playground", name="Playground"))
            return
        if self.command == "GET":
            if path == "/admin/config":
                self.respond(200, dict(config=store.config(), api_url=self.app.api_url, data_dir=str(store.directory)))
            elif path == "/admin/status":
                self.respond(200, manager.state(query.get("profile")))
            elif path == "/admin/opencode":
                self.respond(200, manager.opencode(self.app.api_url))
            elif path == "/admin/opencode/status":
                self.respond(200, self.app.opencode.status())
            elif path == "/admin/history":
                self.respond(200, manager.history(query.get("profile", store.config()["selected"])))
            elif path == "/admin/report":
                self.respond(200, store.report(query))
            elif path == "/admin/totals":
                self.respond(200, store.totals())
            elif path == "/admin/keys":
                self.respond(200, store.keys())
            elif path == "/admin/codex":
                self.respond(200, self.app.codex.state(query.get("path")))
            elif path == "/admin/export":
                rows = store.rows(query)
                output = io.StringIO(newline="")
                fields = ["id", "started", "profile", "client", "key_id", "model", "endpoint", "status", "state", "input_tokens", "cached_tokens", "output_tokens", "cost", "currency", "price", "latency_ms", "ttft_ms", "error"]
                writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    safe = {k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v) for k, v in row.items()}
                    writer.writerow(safe)
                self.respond(200, b"\xef\xbb\xbf" + output.getvalue().encode("utf-8"), "text/csv; charset=utf-8", {"Content-Disposition": 'attachment; filename="llama-usage.csv"'})
            else:
                self.respond(404, {"error": "Not found"})
        elif self.command == "POST":
            body = self.json_body()
            if path == "/admin/config":
                manager.save(body)
                result = {"ok": True}
                try:
                    status = self.app.opencode.sync_saved(lambda: manager.opencode(self.app.api_url))
                    if status is not None:
                        self.app.opencode.follow_sessions(self.app.opencode_model_ready)
                        result['opencode'] = self.app.opencode.status()
                except (OSError, ValueError) as exc:
                    result['opencode'] = {'error': str(exc)}
                self.respond(200, result)
            elif path == "/admin/help":
                self.respond(200, manager.help(body["profile"]))
            elif path == "/admin/strata-shared-shard":
                profile = body["profile"]
                validate_profile(profile)
                if profile.get("backend") != "strata" or not profile.get("strata_shared_shard"):
                    raise ValueError("请先填写 Strata 共享分片路径和 SHA-256。")
                args = strata_backend.shared_shard_args(profile, store.directory)
                self.respond(200, dict(ok=True, path=args[args.index("--ple-gguf") + 1]))
            elif path == "/admin/start":
                self.respond(200, manager.start(body.get("profile"), body.get("attach", False)))
            elif path == "/admin/stop":
                self.respond(200, manager.stop(body.get("profile")))
            elif path == "/admin/restart":
                self.respond(200, manager.restart(body.get("profile")))
            elif path == "/admin/start-deployment":
                self.respond(200, manager.deployment())
            elif path == "/admin/stop-deployment":
                self.respond(200, manager.deployment(stop=True))
            elif path == "/admin/keys":
                self.respond(200, store.create_key(body.get("name", ""), body.get("manage_workers", False)))
            elif path == "/admin/codex/preview":
                validate_profile(body["profile"])
                self.respond(200, self.app.codex.preview(body["profile"], body.get("settings"), body.get("path")))
            elif path == "/admin/codex/apply":
                validate_profile(body["profile"])
                self.respond(200, self.app.codex.apply(body["profile"], body.get("settings"), body.get("path"), body["expected_sha256"]))
            elif path == "/admin/codex/backup":
                saved = self.app.codex.backup(body.get("path"), expected=body["expected_sha256"])
                self.respond(200, dict(ok=True, backup=saved, state=self.app.codex.state(body.get("path"))))
            elif path == "/admin/codex/restore":
                self.respond(200, self.app.codex.restore(body.get("path"), body["id"], body["expected_sha256"], body["backup_sha256"]))
            elif path == "/admin/revoke":
                store.revoke(body["id"])
                self.respond(200, {"ok": True})
            elif path == "/admin/shutdown":
                try:
                    self.respond(200, {"ok": True})
                finally:
                    self.app.shutdown_requested.set()
            elif path == "/admin/opencode/apply":
                self.app.opencode.apply(manager.opencode(self.app.api_url))
                self.app.opencode.follow_sessions(self.app.opencode_model_ready)
                self.respond(200, self.app.opencode.status())
            elif path == "/admin/opencode/restore":
                self.respond(200, self.app.opencode.restore())
            else:
                self.respond(404, {"error": "Not found"})
        else:
            self.respond(405, {"error": "Method not allowed"})

    def worker_control(self, path, actor):
        if self.command == "GET" and path == "/workers":
            self.respond(200, self.app.manager.workers())
        elif self.command == "POST" and path == "/workers/control":
            body = self.json_body()
            if set(body) != {"role", "action"} or not isinstance(body["role"], str):
                raise ValueError("Worker control accepts only role and action")
            self.respond(200, self.app.manager.control_worker(body["role"], body["action"], actor))
        else:
            self.respond(404, {"error": {"message": "Unknown worker control endpoint"}})

    def proxy(self, path, client):
        route = urlsplit(path).path
        if not ((self.command == "GET" and route in READ_API) or (self.command == "POST" and route in WRITE_API) or (self.command == "DELETE" and route == "/v1/stream")):
            self.respond(404, {"error": {"message": "Unknown inference endpoint"}})
            return
        if self.command == "GET" and route in ("/v1/models", "/models"):
            models = self.app.manager.models()
            if models is not None:
                self.respond(200, models)
                return
        body = self.body() if self.command == "POST" else b""
        payload = json.loads(body) if body else {}
        if not isinstance(payload, dict):
            raise ValueError("Inference request must be a JSON object")
        query = parse_qs(urlsplit(path).query)
        requested_model = payload.get("model") or query.get("model", [""])[-1]
        if not isinstance(requested_model, str):
            raise ValueError("model must be a string")
        if "model" in payload and not isinstance(payload["model"], str):
            raise ValueError("model must be a string")
        if payload.get("model") and "model" in query and payload["model"] != query["model"][-1]:
            raise ValueError("Body and query model names must match")
        include_usage = True
        if payload.get("stream") and route in {"/v1/chat/completions", "/v1/completions"}:
            options = payload.get("stream_options") or {}
            if not isinstance(options, dict):
                raise ValueError("stream_options must be an object")
            include_usage = bool(options.get("include_usage"))
            payload["stream_options"] = {**options, "include_usage": True}
            body = dumps(payload).encode()
        try:
            target, profile_id = self.app.manager.upstream(requested_model)
            model = target["public_model"]
            upstream_model = target["request_model"]
            if upstream_model and self.command == "POST":
                payload["model"] = upstream_model
                body = dumps(payload).encode()
            if upstream_model and "model" in query:
                parts = urlsplit(path)
                params = [(k, upstream_model if k == "model" else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
                path = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))
        except RouteError as exc:
            record = self.app.store.begin("", client, requested_model or "default", route)
            self.app.store.finish(record, exc.status, None, "failed", str(exc))
            self.respond(exc.status, {"error": {"message": str(exc)}}, headers={"X-Launcher-Request-Id": record["id"]})
            return
        record = self.app.store.begin(profile_id, client, model, route)
        if self.command == "POST" and route == "/v1/responses":
            try:
                profile = self.app.store.profile(profile_id)
            except ValueError:
                profile = getattr(self.app.manager.engines.get(profile_id), "active", None) or {}
            mode = profile.get("codex", {}).get("responses_mode", "auto")
            if mode == "chat" or (mode == "auto" and target.get("backend") == "strata"):
                return self.proxy_responses(target, record, payload, profile, client)
        observer = Usage()
        status, sent, interrupted, error, ttft = 502, False, False, "", None
        upstream_socket = None
        conn, base = connection(target, target.get("request_timeout") or self.app.timeout)
        try:
            headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            if target.get("key"):
                headers["Authorization"] = "Bearer " + target["key"]
            for name in ("Accept", "Anthropic-Version", "Anthropic-Beta"):
                if self.headers.get(name):
                    headers[name] = self.headers[name]
            # Resumable generation is not forwarded: each billed request owns one upstream stream.
            conn.request(self.command, base + path, body=body or None, headers=headers)
            upstream_socket = conn.sock
            with self.app.proxy_condition:
                if self.app.closing:
                    raise ValueError("Launcher is shutting down")
                self.app.upstream_sockets.add(upstream_socket)
            response = conn.getresponse()
            status = response.status
            content_type = response.getheader("Content-Type", "application/json")
            self.send_response(status)
            for name, value in response.getheaders():
                if name.lower() not in HOP_HEADERS:
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.send_header("X-Launcher-Request-Id", record["id"])
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.close_connection, sent = True, True
            if "text/event-stream" in content_type:
                lines = []
                while True:
                    line = response.readline(4 * 1024 * 1024 + 1)
                    if len(line) > 4 * 1024 * 1024:
                        raise ValueError("Upstream SSE line exceeds 4 MiB")
                    if not line:
                        if lines:
                            self.event(lines, observer, include_usage)
                        break
                    if line in (b"\n", b"\r\n"):
                        first = self.event(lines, observer, include_usage)
                        if first and ttft is None:
                            ttft = (time.time() - record["started"]) * 1000
                        lines = []
                    else:
                        lines.append(line)
                        if sum(map(len, lines)) > 8 * 1024 * 1024:
                            raise ValueError("Upstream SSE event exceeds 8 MiB")
            else:
                chunks, size = [], 0
                while True:
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    size += len(chunk)
                    if size <= 64 * 1024 * 1024:
                        chunks.append(chunk)
                if size <= 64 * 1024 * 1024:
                    try:
                        value = json.loads(b"".join(chunks))
                        if isinstance(value, list):
                            usages = []
                            for entry in value:
                                unit = Usage()
                                unit.consume(entry)
                                if unit.value is not None:
                                    usages.append(unit.value)
                            if len(usages) == len(value) and usages:
                                observer.value = tuple(sum(u[i] for u in usages) for i in range(3))
                        else:
                            observer.consume(value)
                    except (ValueError, UnicodeDecodeError):
                        error = "Response has no readable usage JSON"
                else:
                    error = "Response exceeds usage inspection limit (64 MiB)"
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
            interrupted, error = sent, "Connection interrupted: " + type(exc).__name__
            if not sent:
                status = 502
                self.respond(status, {"error": {"message": error}})
        except Exception as exc:
            error = str(exc)
            if not sent:
                self.respond(502, {"error": {"message": error}})
        finally:
            conn.close()
            error = error or observer.error
            if interrupted:
                state = "interrupted"
            elif status >= 400 or error:
                state = "failed"
            elif route not in INFERENCE:
                state = "unmetered"
            else:
                state = "complete" if observer.value is not None and not observer.ambiguous else "incomplete"
            if state == "incomplete":
                error = "Upstream batch usage may describe only the first sequence; use streaming or separate requests" if observer.ambiguous else "Upstream did not return final token usage"
            usage = observer.value if route in INFERENCE and status < 400 and not observer.ambiguous else None
            self.app.store.finish(record, status, usage, state, error, ttft)
            with self.app.proxy_condition:
                self.app.upstream_sockets.discard(upstream_socket)
                self.app.proxy_condition.notify_all()

    def proxy_responses(self, target, record, payload, profile, client):
        observer = Usage()
        status, error, interrupted, ttft = 400, "", False, None
        conn = upstream_socket = bridge = None
        totals = [0, 0, 0]
        measured = False
        def register(sock):
            with self.app.proxy_condition:
                if self.app.closing:
                    raise ValueError("Launcher is shutting down")
                self.app.upstream_sockets.add(sock)
        def unregister(sock):
            with self.app.proxy_condition:
                self.app.upstream_sockets.discard(sock)
                self.app.proxy_condition.notify_all()
        def emit(event):
            nonlocal ttft
            if not bridge.sent:
                return
            raw = ("event: " + event["type"] + "\ndata: " + dumps(event) + "\n\n").encode()
            self.wfile.write(raw)
            self.wfile.flush()
            if ttft is None and event["type"] in ("response.output_text.delta", "response.reasoning_summary_text.delta", "response.function_call_arguments.delta", "response.custom_tool_call_input.delta"):
                ttft = (time.time() - record["started"]) * 1000
        try:
            request = codex_responses.Request(payload, codex_config.settings(profile))
            bridge = codex_responses.Response(request)
            status = 502
            headers = {"Content-Type":"application/json", "Accept-Encoding":"identity"}
            if target.get("key"):
                headers["Authorization"] = "Bearer " + target["key"]
            for round_index in range(7):
                observer = Usage()
                if round_index == 6:
                    request.body["tool_choice"] = "none"
                conn, base = connection(target, target.get("request_timeout") or self.app.timeout)
                conn.request("POST", base + "/v1/chat/completions", body=dumps(request.body).encode(), headers=headers)
                upstream_socket = conn.sock
                register(upstream_socket)
                response = conn.getresponse()
                status = response.status
                if status >= 400:
                    message = "Upstream returned HTTP " + str(status)
                    raw_error = response.read(65537)
                    try:
                        detail = json.loads(raw_error) if len(raw_error) <= 65536 else None
                    except (ValueError, UnicodeDecodeError):
                        detail = None
                    if isinstance(detail, dict):
                        detail = detail.get("error", detail)
                        if isinstance(detail, dict):
                            detail = detail.get("message")
                        if isinstance(detail, str) and detail.strip():
                            message += ": " + detail.strip()[:2000]
                    raise ValueError(message)
                if request.stream:
                    if "text/event-stream" not in response.getheader("Content-Type", ""):
                        raise ValueError("Expected a streaming Chat Completions response")
                    if not bridge.sent:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Connection", "close")
                        self.send_header("X-Launcher-Request-Id", record["id"])
                        self.end_headers()
                        self.close_connection = bridge.sent = True
                        for event in bridge.start(): emit(event)
                    lines, size = [], 0
                    while True:
                        line = response.readline(4 * 1024 * 1024 + 1)
                        if len(line) > 4 * 1024 * 1024:
                            raise ValueError("Upstream SSE line exceeds 4 MiB")
                        if not line or line in (b"\n", b"\r\n"):
                            data = b"\n".join(x[5:].strip() for x in lines if x.startswith(b"data:"))
                            if data == b"[DONE]": break
                            if data:
                                chunk = json.loads(data)
                                observer.consume(chunk)
                                for event in bridge.feed(chunk): emit(event)
                            elif lines:
                                self.wfile.write(b": keepalive\n\n"); self.wfile.flush()
                            lines, size = [], 0
                            if not line: break
                        else:
                            lines.append(line); size += len(line)
                            if size > 8 * 1024 * 1024:
                                raise ValueError("Upstream SSE event exceeds 8 MiB")
                else:
                    body = response.read(64 * 1024 * 1024 + 1)
                    if len(body) > 64 * 1024 * 1024:
                        raise ValueError("Upstream response exceeds 64 MiB")
                    chunk = json.loads(body)
                    observer.consume(chunk)
                    bridge.feed(chunk)
                conn.close(); conn = None
                unregister(upstream_socket); upstream_socket = None
                if observer.value is not None:
                    totals = [x + y for x,y in zip(totals, observer.value)]
                    measured = True
                if observer.error: raise ValueError(observer.error)
                hosted = bridge.hosted_calls()
                if hosted:
                    if not bridge.finish_reason or bridge.finish_reason in ("length", "content_filter"):
                        raise ValueError("Web search tool arguments were not completed")
                    if round_index == 6:
                        raise ValueError("Local model exceeded the web lookup round limit")
                    request.body["messages"].append(bridge.round_message())
                    for call in hosted:
                        query = json.loads(call["arguments"])["query"]
                        n, events = bridge.search_start(query)
                        for event in events: emit(event)
                        success = True
                        search_record = None
                        try:
                            provider = self.app.codex.search_provider()
                            search_record = self.app.store.begin(profile.get("id", ""), client, provider["model"], "/codex/web-search")
                            result = codex_search.search(provider, query, request.web_tool, register, unregister)
                            search_usage = Usage(); search_usage.consume({"usage":result["usage"]})
                            self.app.store.finish(search_record, 200, search_usage.value, "complete" if search_usage.value else "incomplete")
                            answer = result["text"]
                        except Exception as exc:
                            success = False
                            answer = "Web search failed: " + str(exc) + ". Tell the user; do not invent search results."
                            if search_record: self.app.store.finish(search_record, 502, None, "failed", str(exc))
                        for event in bridge.search_done(n, answer, success): emit(event)
                        request.body["messages"].append(dict(role="tool", tool_call_id=call["id"], content=answer))
                    if len(hosted) == len(bridge.calls):
                        for event in bridge.complete(final=False): emit(event)
                        request.body["tool_choice"] = "auto"
                        continue
                events = bridge.complete()
                for event in events: emit(event)
                observer.done = True
                if not request.stream:
                    self.respond(200, events[-1]["response"], headers={"X-Launcher-Request-Id":record["id"]})
                break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            interrupted, error = True, "Client or upstream disconnected"
        except Exception as exc:
            error = str(exc)
            if bridge and bridge.sent:
                try: emit(bridge.failed(error))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError): interrupted = True
            else:
                self.respond(status if status >= 400 else 502, {"error":{"message":error,"type":"invalid_request_error" if status == 400 else "server_error"}})
        finally:
            if conn: conn.close()
            error = error or observer.error
            state = "interrupted" if interrupted else "failed" if error or status >= 400 else "complete" if measured else "incomplete"
            if state == "incomplete": error = "Upstream did not return final token usage"
            self.app.store.finish(record, status, tuple(totals) if measured and status < 400 else None, state, error, ttft)
            unregister(upstream_socket)

    def event(self, lines, observer, include_usage):
        if not lines:
            return False
        data = b"\n".join(line[5:].lstrip(b" ").rstrip(b"\r\n") for line in lines if line.startswith(b"data:"))
        first = False
        if data == b"[DONE]":
            observer.done = True
        elif data:
            try:
                obj = json.loads(data)
                observer.consume(obj)
                first = any(c.get("text") or any((c.get("delta") or {}).get(k) for k in ("content", "reasoning_content", "tool_calls")) for c in obj.get("choices", [])) or obj.get("type") in ("content_block_delta", "response.output_text.delta") or bool(obj.get("content"))
                if not include_usage and "usage" in obj:
                    if obj.get("choices") == []:
                        return first
                    obj.pop("usage")
                    lines = [line for line in lines if not line.startswith(b"data:")] + [b"data: " + dumps(obj).encode() + b"\n"]
            except (ValueError, TypeError, AttributeError):
                pass
        self.wfile.write(b"".join(lines) + b"\n")
        self.wfile.flush()
        return first


class Application:
    def __init__(self, directory, admin_port=8787, api_host="127.0.0.1", api_port=8788, timeout=600, codex_home=None):
        self.data_lock = DataLock(directory)
        try:
            self.store = Store(directory)
            self.manager = Manager(self.store)
            self.opencode = OpenCodeSettings(self.store)
        except Exception:
            self.data_lock.close()
            raise
        self.token = secrets.token_urlsafe(32)
        self.timeout = timeout
        self.proxy_condition = threading.Condition()
        self.upstream_sockets = set()
        self.closing = False
        self.shutdown_requested = threading.Event()
        self.api = self.admin = None
        try:
            self.admin = Server(("127.0.0.1", admin_port), self, True)
            self.api = Server((api_host, api_port), self)
        except Exception:
            if self.admin:
                self.admin.server_close()
            self.manager.close()
            self.data_lock.close()
            raise
        self.api_url = f"http://{'127.0.0.1' if api_host == '0.0.0.0' else api_host}:{self.api.server_port}/v1"
        self.url = f"http://127.0.0.1:{self.admin.server_port}"
        self.codex = codex_config.CodexConfig(self.store, self.api_url, codex_home)
        self.threads = []

    def start(self):
        self.manager.recover_strata()
        for server in (self.admin, self.api):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.threads.append(thread)
        self.data_lock.publish_admin_port(self.admin.server_port)
        thread = threading.Thread(target=self.follow_opencode, daemon=True)
        thread.start()
        self.threads.append(thread)

    def opencode_model_ready(self, model):
        try:
            _, profile_id = self.manager.upstream(model)
            state = self.manager.state(profile_id)
            active = state.get('active') or {}
            saved = self.store.profile(profile_id)
            fields = ('argv', 'binary', 'cwd', 'env', 'strata', 'upstream_url', 'upstream_model')
            return state['state'] == 'ready' and all(active.get(key) == saved.get(key) for key in fields) and active.get('backend', 'llama.cpp') == saved.get('backend', 'llama.cpp')
        except ValueError:
            return False

    def follow_opencode(self):
        while not self.shutdown_requested.is_set():
            self.opencode.follow_sessions(self.opencode_model_ready, self.shutdown_requested)
            self.shutdown_requested.wait(5)

    def close(self):
        self.shutdown_requested.set()
        with self.proxy_condition:
            self.closing = True
            for sock in self.upstream_sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        for server in (self.admin, self.api):
            server.shutdown()
            server.server_close()
        self.manager.close()
        with self.proxy_condition:
            self.proxy_condition.wait_for(lambda: not self.upstream_sockets, timeout=5)
        for thread in self.threads:
            thread.join(timeout=3)
        self.data_lock.close()


def existing_launcher(directory, requested_port, wait=3):
    directory = Path(directory).resolve()
    deadline = time.monotonic() + wait
    while True:
        for port in dict.fromkeys((DataLock.admin_port(directory), requested_port)):
            if not port or not 0 < port <= 65535:
                continue
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
            try:
                conn.request("GET", "/")
                with conn.getresponse() as response:
                    if response.status != 200:
                        continue
                    token = re.search(br'name="launcher-token" content="([A-Za-z0-9_-]+)"', response.read(4096))
                if not token:
                    continue
                conn.close()
                conn.request("GET", "/admin/config", headers={"X-Launcher-Token": token[1].decode("ascii")})
                with conn.getresponse() as response:
                    if response.status == 200:
                        data = json.loads(response.read(64 * 1024 * 1024))
                        if isinstance(data, dict) and directory == Path(data["data_dir"]):
                            return port, token[1].decode("ascii")
            except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
                pass
            finally:
                conn.close()
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.1)


def directory_in_use(directory):
    if not (directory / "launcher.lock").exists():
        return False
    try:
        lock = DataLock(directory)
    except DataDirectoryInUse:
        return True
    lock.close()
    return False


def stop_launcher(directory, requested_port):
    if not directory_in_use(directory):
        print("Llama Desk is already stopped.")
        return
    owner = existing_launcher(directory, requested_port)
    if not owner:
        raise SystemExit(f"Data directory in use; its management page is unavailable: {directory.resolve()}")
    port, token = owner
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", "/admin/shutdown", body=b"{}", headers={
            "X-Launcher-Token": token, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200 or json.loads(response.read()).get("ok") is not True:
            raise SystemExit(f"Llama Desk refused shutdown (HTTP {response.status}).")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise SystemExit(f"Could not confirm the shutdown request: {exc}") from None
    finally:
        conn.close()
    deadline = time.monotonic() + 30
    while directory_in_use(directory):
        if time.monotonic() >= deadline:
            raise SystemExit("Shutdown requested; the data directory is still in use.")
        time.sleep(0.1)
    print("Llama Desk stopped.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "work/local-launcher/data")
    parser.add_argument("--port", type=int, default=8787, help="Loopback management port")
    parser.add_argument("--api-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8788)
    parser.add_argument("--timeout", type=int, default=600, help="Upstream read timeout in seconds")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--open", action="store_true")
    action.add_argument("--stop", action="store_true", help="Stop the launcher using this data directory")
    parser.add_argument("--codex-home", type=Path, help="Codex configuration directory; defaults to CODEX_HOME or ~/.codex")
    args = parser.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetErrorMode(3)
    if args.stop:
        stop_launcher(args.data_dir, args.port)
        return
    try:
        app = Application(args.data_dir, args.port, args.api_host, args.api_port, args.timeout, args.codex_home)
    except DataDirectoryInUse:
        owner = existing_launcher(args.data_dir, args.port)
        if owner:
            url = f"http://127.0.0.1:{owner[0]}"
            print(f"Llama Desk is already running at {url}", flush=True)
            if args.open:
                webbrowser.open(url)
                return
        parser.exit(1, f"Data directory in use: {args.data_dir.resolve()}\n")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.shutdown_requested.set())
    app.start()
    try:
        t10_clocks.start_watcher(app.manager.log)
    except OSError as exc:
        app.manager.log("T10 clock helper unavailable: " + str(exc))
    print("Launcher: " + app.url, flush=True)
    print("Metered API: " + app.api_url, flush=True)
    if args.open:
        webbrowser.open(app.url)
    try:
        app.shutdown_requested.wait()
    finally:
        app.close()


if __name__ == "__main__":
    main()
