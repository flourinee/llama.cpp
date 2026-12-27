"""Local process management, usage accounting, and server inspection."""

import copy
from contextlib import contextmanager
import hashlib
import http.client
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

import strata_backend
import strata_process
import codex_config
import t10_clocks


ROOT = Path(__file__).resolve().parent.parent
WINDOWS = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}


class DataDirectoryInUse(ValueError):
    pass


class DataLock:
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.file = (directory / "launcher.lock").open("a+b")
        if self.file.tell() == 0:
            self.file.write(b"0")
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise DataDirectoryInUse("Another launcher is already using this data directory") from None

    def publish_admin_port(self, port):
        # Windows locks byte zero. Readers can inspect the endpoint after that byte.
        self.file.seek(1)
        self.file.truncate()
        self.file.write(f"{port}\n".encode("ascii"))
        self.file.flush()

    @staticmethod
    def admin_port(directory):
        try:
            with (Path(directory) / "launcher.lock").open("rb", buffering=0) as lock:
                lock.seek(1)
                raw = lock.readline(6)
            if raw.endswith(b"\n") and raw[:-1].isdigit():
                port = int(raw)
                if 0 < port <= 65535:
                    return port
        except OSError:
            pass
        return None

    def close(self):
        self.file.close()


def dumps(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def parse_help(text):
    options, current, group = [], None, "common params"
    for line in text.replace("\r", "").splitlines():
        if line.startswith("-----"):
            group = line.strip("- ")
        elif re.match(r"^ {0,4}--?[\w]", line):
            line = line.lstrip()
            match = re.match(r"((?:-{1,2}[\w-]+)(?:,\s*-{1,2}[\w-]+)*)(.*)", line)
            if not match:
                continue
            aliases = re.findall(r"-{1,2}[\w-]+", match[1])
            rest = match[2]
            parts = re.split(r"\s{2,}", rest.strip(), maxsplit=1)
            if rest.startswith("  "):
                hint, description = "", rest.strip()
            else:
                hint = parts[0] if parts else ""
                description = parts[1] if len(parts) > 1 else ""
            current = dict(aliases=aliases, hint=hint, description=description, group=group)
            options.append(current)
        elif current and line.strip():
            current["description"] += " " + line.strip()
    for option in options:
        option["env"] = list(dict.fromkeys(re.findall(r"\(env:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", option["description"])))
    return options


def arg_value(argv, names, default=""):
    value = default
    for i, arg in enumerate(argv):
        flag, sep, inline = arg.partition("=")
        if flag in names:
            if sep:
                value = inline
            elif i + 1 < len(argv):
                value = argv[i + 1]
    return value


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError("Profile must be an object")
    if not isinstance(profile.get("argv"), list) or not all(isinstance(x, str) and "\0" not in x for x in profile["argv"]):
        raise ValueError("argv must be an array of strings without NUL characters")
    env = profile.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and k and "=" not in k and "\0" not in k and isinstance(v, str) and "\0" not in v for k, v in env.items()):
        raise ValueError("env must map environment variable names to strings")
    for field in ("name", "binary", "cwd", "upstream_url", "upstream_key", "monitor_model", "upstream_model"):
        if not isinstance(profile.get(field, ""), str) or "\0" in profile.get(field, ""):
            raise ValueError(field + " must be a string without NUL characters")
    if not profile.get("name", "").strip():
        raise ValueError("Profile name is required")
    if profile.get("backend", "llama.cpp") not in ("llama.cpp", "strata"):
        raise ValueError("Unknown backend")
    timeout = profile.get("request_timeout")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 86400):
        raise ValueError("Request timeout must be 1-86400 seconds")
    if profile.get("backend") == "strata":
        strata_backend.validate(profile)
    if "codex" in profile:
        codex_config.settings(profile)
    aliases = profile.get("api_models", [])
    if not isinstance(aliases, list) or not all(isinstance(x, str) and x.strip() == x and x and not any(c.isspace() or ord(c) < 32 for c in x) for x in aliases):
        raise ValueError("API model names must be nonempty strings without whitespace")
    if len(aliases) != len(set(aliases)):
        raise ValueError("API model names must be unique")
    target_for(profile, read_key=False)


def model_names(profile):
    if profile.get("api_models"):
        return profile["api_models"]
    if profile.get("backend") == "strata":
        settings = profile.get("strata", {})
        aliases = settings.get("aliases", [])
        names = list(aliases) if isinstance(aliases, list) else []
        if settings.get("model_name"):
            names.append(settings["model_name"])
        if names:
            return list(dict.fromkeys(names))
    alias = arg_value(profile["argv"], {"-a", "--alias"}, profile.get("env", {}).get("LLAMA_ARG_ALIAS", ""))
    if alias:
        return [x.strip() for x in alias.split(",") if x.strip()]
    if profile.get("monitor_model"):
        return [profile["monitor_model"]]
    model = arg_value(profile["argv"], {"-m", "--model"})
    return [Path(model).stem] if model else []


def validate_routes(profiles):
    owners = {}
    for profile in profiles:
        for name in model_names(profile):
            if name in owners and owners[name] != profile["id"]:
                raise ValueError("API model name is used by more than one profile: " + name)
            owners[name] = profile["id"]


def gpu_devices(profile):
    argv, env = profile["argv"], {**os.environ, **profile.get("env", {})}
    selected = arg_value(argv, {"--device", "-dev"}, env.get("LLAMA_ARG_DEVICE", ""))
    if selected == "none":
        devices = set()
    elif not selected:
        raise ValueError("Set explicit --device values for GPU isolation: " + profile["name"])
    else:
        devices = {x.strip() for x in selected.split(",")}
    for names, environment in (({"--mmproj-device", "-mmdev"}, "MTMD_BACKEND_DEVICE"), ({"--spec-draft-device", "--device-draft", "-devd"}, "")):
        extra = arg_value(argv, names, env.get(environment, ""))
        if extra and extra != "none":
            devices.update(x.strip() for x in extra.split(","))
    for flag, environment in (("--override-tensor", "LLAMA_ARG_OVERRIDE_TENSOR"), ("--moe-cache", "LLAMA_ARG_MOE_CACHE")):
        values = [env.get(environment, "")]
        for i, argument in enumerate(argv):
            name, sep, value = argument.partition("=")
            if name in (flag, "-ot" if flag == "--override-tensor" else flag):
                values.append(value if sep else argv[i + 1] if i + 1 < len(argv) else "")
        for value in values:
            devices.update(re.findall(r"CUDA\d+", value))
    if any(not re.fullmatch(r"CUDA\d+", name) for name in devices):
        raise ValueError("Worker isolation requires explicit CUDA devices or --device none")
    visibility = tuple(env.get(name, "").replace(" ", "") for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"))
    return devices, visibility


def check_worker_devices(worker, main):
    worker_devices, worker_visibility = gpu_devices(worker)
    if not worker_devices:
        return
    main_devices, main_visibility = gpu_devices(main)
    if main_devices and worker_visibility != main_visibility:
        raise ValueError("Use the same CUDA visibility/order and separate --device values for main and workers")
    overlap = worker_devices & main_devices
    if overlap:
        raise ValueError("Worker would use the main model's GPU: " + ", ".join(sorted(overlap)))


def target_for(profile, read_key=True):
    if profile.get("backend") == "strata":
        settings = profile.get("strata", {})
        host = settings.get("host", "127.0.0.1")
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        if ":" in host and not host.startswith("["):
            host = "[" + host + "]"
        url = (profile.get("upstream_url") or f"http://{host}:{settings.get('port', 8095)}").rstrip("/")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Invalid Strata upstream URL")
        if parsed.port is not None and not 0 < parsed.port < 65536:
            raise ValueError("Invalid upstream port")
        return dict(url=url, key=strata_backend.server_key(profile),
                    model=profile.get("monitor_model", ""), backend="strata", request_timeout=profile.get("request_timeout", 3600))
    argv, env = profile["argv"], {**os.environ, **profile.get("env", {})}
    port = arg_value(argv, {"--port"}, env.get("LLAMA_ARG_PORT", "8080"))
    host = arg_value(argv, {"--host"}, env.get("LLAMA_ARG_HOST", "127.0.0.1"))
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1" if host == "0.0.0.0" else "[::1]"
    if ":" in host and not host.startswith("["):
        host = "[" + host + "]"
    scheme = "https" if arg_value(argv, {"--ssl-cert-file"}) else "http"
    url = (profile.get("upstream_url") or f"{scheme}://{host}:{port}").rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Upstream must be an http(s) URL without credentials, query, or fragment")
    if parsed.port is not None and not 0 < parsed.port < 65536:
        raise ValueError("Invalid upstream port")
    key = profile.get("upstream_key") or arg_value(argv, {"--api-key"}, env.get("LLAMA_API_KEY", ""))
    if not key and read_key:
        key_file = arg_value(argv, {"--api-key-file"})
        if key_file:
            path = Path(profile.get("cwd") or ROOT) / key_file
            if path.is_file():
                key = path.read_text(encoding="utf-8").splitlines()[0].strip()
    return dict(url=url, key=key.split(",")[0], model=profile.get("monitor_model", ""))


def connection(target, timeout=15):
    parsed = urlsplit(target["url"])
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return cls(parsed.hostname, parsed.port, timeout=timeout), parsed.path.rstrip("/")


def fetch(target, path, timeout=2):
    conn, base = connection(target, timeout)
    headers = {"Authorization": "Bearer " + target["key"]} if target.get("key") else {}
    try:
        conn.request("GET", base + path, headers=headers)
        response = conn.getresponse()
        body = response.read(4 * 1024 * 1024)
        if response.status != 200:
            raise ValueError(f"{path}: HTTP {response.status}")
        return body.decode("utf-8"), dict(response.getheaders())
    finally:
        conn.close()


class Store:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "launcher.sqlite3"
        self.lock = threading.RLock()
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS keys (id TEXT PRIMARY KEY, name TEXT NOT NULL, hash TEXT UNIQUE NOT NULL, prefix TEXT NOT NULL, created REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, started REAL NOT NULL, finished REAL, profile TEXT, client TEXT, key_id TEXT, model TEXT, endpoint TEXT, status INTEGER, state TEXT NOT NULL, input_tokens INTEGER, cached_tokens INTEGER, output_tokens INTEGER, cost TEXT, currency TEXT, price TEXT, latency_ms REAL, ttft_ms REAL, error TEXT);
                CREATE INDEX IF NOT EXISTS requests_started ON requests(started);
                CREATE TABLE IF NOT EXISTS samples (timestamp REAL NOT NULL, profile TEXT NOT NULL, value TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS samples_time ON samples(timestamp);
            """)
            if "manage_workers" not in {row["name"] for row in db.execute("PRAGMA table_info(keys)")}:
                db.execute("ALTER TABLE keys ADD COLUMN manage_workers INTEGER NOT NULL DEFAULT 0")
            db.execute("UPDATE requests SET state='interrupted', error='Launcher exited before final usage was recorded' WHERE state='pending'")
            if not db.execute("SELECT 1 FROM settings WHERE id=1").fetchone():
                default = dict(profiles=[dict(id="default", name="Local model", binary=str(ROOT / "build/bin/Release/llama-server.exe"), cwd=str(ROOT), argv=["--host", "127.0.0.1", "--port", "8081", "--metrics", "--slots"], env={}, upstream_url="", upstream_key="", monitor_model="")], selected="default", prices={"*": dict(input="0", cached="0", output="0", currency="CNY")})
                db.execute("INSERT INTO settings VALUES (1, ?)", (dumps(default),))

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def config(self):
        with self.lock, self.db() as db:
            config = json.loads(db.execute("SELECT value FROM settings WHERE id=1").fetchone()[0])
            config.setdefault("default_profile", config["selected"])
            config.setdefault("agents", {})
            config.setdefault("agent_options", {"research": {"read_only": True}} if "research" in config["agents"] else {})
            return config

    def save(self, config):
        if not isinstance(config, dict) or not isinstance(config.get("profiles"), list) or not config["profiles"]:
            raise ValueError("At least one profile is required")
        ids = []
        for profile in config["profiles"]:
            validate_profile(profile)
            if not isinstance(profile.get("id"), str) or not profile["id"]:
                raise ValueError("Profile id is required")
            ids.append(profile["id"])
        if len(set(ids)) != len(ids) or config.get("selected") not in ids:
            raise ValueError("Profile ids must be unique and selected must exist")
        config = copy.deepcopy(config)
        config.setdefault("default_profile", config["selected"])
        if config["default_profile"] not in ids and len(ids) == 1:
            config["default_profile"] = config["selected"]
        if config["default_profile"] not in ids:
            raise ValueError("Default profile must exist")
        agents = config.setdefault("agents", {})
        if not isinstance(agents, dict) or any(not re.fullmatch(r"[\w.-]{1,64}", k) or not isinstance(v, str) or (v and v not in ids) for k, v in agents.items()):
            raise ValueError("Role names must use 1-64 letters, digits, underscore, dot or hyphen and refer to existing profiles")
        agent_options = config.setdefault("agent_options", {})
        if not isinstance(agent_options, dict):
            raise ValueError("agent_options must be an object")
        for role, settings in agent_options.items():
            if role not in agents or not isinstance(settings, dict):
                raise ValueError("Role options must refer to an existing role")
            if any(not isinstance(settings.get(k, ""), str) for k in ("description", "prompt")) or not isinstance(settings.get("read_only", False), bool):
                raise ValueError("Invalid role description, prompt or read_only setting")
        validate_routes([p for p in config["profiles"] if p.get("api_models")])
        prices = config.get("prices", {})
        if not isinstance(prices, dict):
            raise ValueError("Prices must be a model-to-price object")
        for price in prices.values():
            if not isinstance(price, dict) or not re.fullmatch(r"[A-Z]{3}", price.get("currency", "")):
                raise ValueError("Currency must have three uppercase letters")
            for field in ("input", "cached", "output"):
                try:
                    amount = Decimal(str(price[field]))
                    if not amount.is_finite() or not 0 <= amount <= Decimal("1000000000"):
                        raise ValueError("Price must be finite and nonnegative")
                except (InvalidOperation, KeyError):
                    raise ValueError("Invalid token price") from None
        with self.lock, self.db() as db:
            db.execute("UPDATE settings SET value=? WHERE id=1", (dumps(config),))

    def profile(self, profile_id=None):
        config = self.config()
        for profile in config["profiles"]:
            if profile["id"] == (profile_id or config["selected"]):
                return profile
        raise ValueError("Profile not found")

    def create_key(self, name, manage_workers=False):
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise ValueError("Key name must contain 1-100 characters")
        if not isinstance(manage_workers, bool):
            raise ValueError("manage_workers must be a boolean")
        token = "llk_" + secrets.token_urlsafe(32)
        key_id = secrets.token_hex(8)
        with self.lock, self.db() as db:
            db.execute("INSERT INTO keys (id,name,hash,prefix,created,manage_workers) VALUES (?,?,?,?,?,?)", (key_id, name.strip(), hashlib.sha256(token.encode()).hexdigest(), token[:12], time.time(), int(manage_workers)))
        return dict(id=key_id, name=name.strip(), token=token, manage_workers=manage_workers)

    def keys(self):
        with self.db() as db:
            return [dict(x) for x in db.execute("SELECT id,name,prefix,created,revoked,manage_workers FROM keys ORDER BY created DESC")]

    def revoke(self, key_id):
        with self.lock, self.db() as db:
            db.execute("UPDATE keys SET revoked=1 WHERE id=?", (key_id,))

    def authenticate(self, token):
        with self.db() as db:
            row = db.execute("SELECT id,name,manage_workers FROM keys WHERE hash=? AND revoked=0", (hashlib.sha256(token.encode()).hexdigest(),)).fetchone()
            return dict(row) if row else None

    def begin(self, profile, client, model, endpoint):
        config = self.config()
        price = copy.deepcopy(config.get("prices", {}).get(model, config.get("prices", {}).get("*", dict(input="0", cached="0", output="0", currency="CNY"))))
        record = dict(id=secrets.token_hex(12), started=time.time(), profile=profile, client=client["name"], key_id=client["id"], model=model, endpoint=endpoint, price=price)
        with self.lock, self.db() as db:
            db.execute("INSERT INTO requests (id,started,profile,client,key_id,model,endpoint,state,currency,price) VALUES (?,?,?,?,?,?,?,'pending',?,?)", (record["id"], record["started"], profile, client["name"], client["id"], model, endpoint, price["currency"], dumps(price)))
        return record

    def finish(self, record, status, usage, state, error="", ttft=None, model=None):
        cost = None
        if usage is not None:
            price = record["price"]
            cost = str((Decimal(usage[0] - usage[1]) * Decimal(str(price["input"])) + Decimal(usage[1]) * Decimal(str(price["cached"])) + Decimal(usage[2]) * Decimal(str(price["output"]))) / Decimal(1000000))
        with self.lock, self.db() as db:
            db.execute("UPDATE requests SET finished=?,status=?,state=?,input_tokens=?,cached_tokens=?,output_tokens=?,cost=?,latency_ms=?,ttft_ms=?,error=?,model=? WHERE id=? AND state='pending'", (time.time(), status, state, *(usage or (None, None, None)), cost, (time.time() - record["started"]) * 1000, ttft, error[:500], model or record["model"], record["id"]))

    def rows(self, filters, limit=None):
        since = float(filters.get("since", time.time() - 30 * 86400))
        until = float(filters.get("until", time.time() + 60))
        query, args = "SELECT * FROM requests WHERE started>=? AND started<=?", [since, until]
        for name in ("model", "key_id", "profile", "state"):
            if filters.get(name):
                query += f" AND {name}=?"
                args.append(filters[name])
        query += " ORDER BY started DESC"
        if limit is not None:
            query += " LIMIT ?"
            args.append(limit)
        with self.db() as db:
            return [dict(x) for x in db.execute(query, args)]

    def totals(self):
        with self.db() as db:
            result = dict(db.execute("SELECT COUNT(*) AS requests, COALESCE(SUM(input_tokens), 0) AS input, COALESCE(SUM(cached_tokens), 0) AS cached, COALESCE(SUM(output_tokens), 0) AS output, COALESCE(SUM(CASE WHEN state NOT IN ('complete', 'unmetered') THEN 1 ELSE 0 END), 0) AS incomplete FROM requests").fetchone())
        result["tokens"] = result["input"] + result["output"]
        return result

    def report(self, filters):
        rows = self.rows(filters)
        def aggregate(items):
            costs = {}
            for row in items:
                if row["cost"] is not None:
                    currency = row["currency"]
                    costs[currency] = costs.get(currency, Decimal(0)) + Decimal(row["cost"])
            return dict(requests=len(items), input=sum(r["input_tokens"] or 0 for r in items), cached=sum(r["cached_tokens"] or 0 for r in items), output=sum(r["output_tokens"] or 0 for r in items), errors=sum(r["state"] == "failed" for r in items), incomplete=sum(r["state"] not in ("complete", "unmetered") for r in items), costs={k: str(v) for k, v in costs.items()})
        groups = {}
        for field in ("model", "client", "day"):
            buckets = {}
            for row in rows:
                key = time.strftime("%Y-%m-%d", time.localtime(row["started"])) if field == "day" else (row["key_id"] if field == "client" else row[field])
                buckets.setdefault(key, []).append(row)
            groups[field] = [dict(name=(items[0]["client"] if field == "client" else key), id=key, **aggregate(items)) for key, items in sorted(buckets.items())]
        return dict(total=aggregate(rows), groups=groups, requests=rows[:200])


class Usage:
    def __init__(self):
        self.value = None
        self.model = None
        self.done = False
        self.error = ""
        self.anthropic = {}
        self.parts = {}
        self.index = 0
        self.ambiguous = False

    def consume(self, obj):
        if not isinstance(obj, dict):
            return
        kind = obj.get("type", "")
        choices = obj.get("choices")
        if isinstance(choices, list) and len(choices) == 1:
            self.index = choices[0].get("index", 0)
        elif isinstance(choices, list) and len(choices) > 1 and obj.get("usage"):
            self.ambiguous = True
        if "error" in obj:
            self.error = "Upstream returned an error event"
        if isinstance(obj.get("model"), str):
            self.model = obj["model"]
        if kind == "message_start":
            message = obj.get("message", {})
            self.anthropic.update(message.get("usage", {}))
            self.model = message.get("model", self.model)
            return
        if kind == "message_delta":
            self.anthropic.update(obj.get("usage", {}))
        if kind == "message_stop":
            self.done = True
        if isinstance(obj.get("response"), dict):
            self.consume(obj["response"])
        if kind in ("response.completed", "response.incomplete"):
            self.done = True
        usage = obj.get("usage")
        if self.anthropic and kind in ("message_delta", "message_stop"):
            usage = self.anthropic
        try:
            if isinstance(usage, dict):
                if "prompt_tokens" in usage:
                    prompt = usage["prompt_tokens"]
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    output = usage.get("completion_tokens", 0)
                elif "input_tokens" in usage:
                    prompt = usage["input_tokens"]
                    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
                    if "cache_read_input_tokens" in usage or kind in ("message", "message_delta", "message_stop"):
                        cached = usage.get("cache_read_input_tokens", 0)
                        prompt += cached + usage.get("cache_creation_input_tokens", 0)
                    output = usage.get("output_tokens", 0)
                else:
                    return
                values = (prompt, cached, output)
                if all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in values) and cached <= prompt:
                    if "prompt_tokens" in usage:
                        self.parts[self.index] = values
                        self.value = tuple(sum(part[i] for part in self.parts.values()) for i in range(3))
                    else:
                        self.value = values
            elif "tokens_evaluated" in obj and (obj.get("stop") or "embedding" in obj):
                timings = obj.get("timings", {})
                self.parts[obj.get("index", 0)] = (int(obj["tokens_evaluated"]), int(timings.get("cache_n", 0)), int(obj.get("tokens_predicted", 0)))
                self.value = tuple(sum(part[i] for part in self.parts.values()) for i in range(3))
            if obj.get("stop") is True:
                self.done = True
        except (TypeError, ValueError):
            self.error = "Invalid upstream usage"


def engine_logfile(directory, profile_id):
    filename = "server.log" if profile_id == "default" else "server-" + hashlib.sha256(profile_id.encode()).hexdigest()[:16] + ".log"
    return directory / filename


class Engine:
    def __init__(self, store, profile_id):
        self.store, self.lock = store, threading.RLock()
        self.process, self.active, self.target = None, None, None
        self.reader = None
        self.logs = deque(maxlen=1200)
        self.snapshot = dict(state="stopped", metrics={}, slots=[], errors={})
        self.stop_event = threading.Event()
        self.logger = logging.getLogger("launcher." + str(id(self)))
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logfile = engine_logfile(store.directory, profile_id)
        handler = RotatingFileHandler(self.logfile, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
        self.logger.addHandler(handler)
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()

    def log(self, line):
        entry = dict(time=time.time(), text=line.rstrip()[:8000])
        with self.lock:
            self.logs.append(entry)
        self.logger.info(entry["text"])

    def help(self, profile):
        validate_profile(profile)
        binary = ((Path(profile.get("cwd") or ROOT) / profile["binary"]) if profile.get("backend") == "strata" else Path(profile["binary"])).expanduser().resolve()
        if not binary.is_file():
            raise ValueError("Executable not found: " + str(binary))
        env = strata_backend.environment(profile)
        result = subprocess.run([str(binary), "--help"], cwd=profile.get("cwd") or ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=25, **WINDOWS)
        output = result.stdout.decode("utf-8", "replace") + result.stderr.decode("utf-8", "replace")
        if result.returncode != 0:
            raise ValueError(f"--help failed: exit {result.returncode} (0x{result.returncode & 0xffffffff:08x}). Check the executable's DLLs and profile PATH. " + output[-1000:])
        options = parse_help(output)
        if not options:
            raise ValueError("No options found in executable help")
        return dict(options=options, raw=output, binary=str(binary))

    def start(self, profile_id, attach=False, recovered=None):
        profile = self.store.profile(profile_id)
        validate_profile(profile)
        target = target_for(profile)
        with self.lock:
            if self.active:
                raise ValueError("Stop or detach the active profile first")
        process = recovered
        if attach and profile.get("backend") == "strata":
            if process is None:
                process = strata_process.recover(profile, self.store.directory, target, self.logfile)
            if process:
                env = strata_backend.environment(profile)
        elif not attach:
            binary = ((Path(profile.get("cwd") or ROOT) / profile["binary"]) if profile.get("backend") == "strata" else Path(profile["binary"])).expanduser().resolve()
            if not binary.is_file():
                raise ValueError("Executable not found: " + str(binary))
            parsed = urlsplit(target["url"])
            try:
                sock = socket.create_connection((parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)), timeout=0.5)
            except OSError:
                pass
            else:
                sock.close()
                raise ValueError("Upstream port is already in use. Attach to the existing server or choose a different port.")
            command, env = ([str(binary), *profile["argv"]], strata_backend.environment(profile))
            if profile.get("backend") == "strata":
                command, env = strata_backend.command(profile, self.store.directory)
            else:
                command = t10_clocks.placement_command(command, env)
            spawn = strata_process.start_contained if os.name == "nt" and profile.get("backend") == "strata" else subprocess.Popen
            process = spawn(command, cwd=profile.get("cwd") or ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **WINDOWS)
        with self.lock:
            self.process = process
            if process:
                self.reader = threading.Thread(target=self.read_logs, args=(process, profile, env), daemon=True)
                self.reader.start()
            self.active = copy.deepcopy(profile)
            self.target = target
            self.snapshot = dict(state="connecting" if attach else "loading", metrics={}, slots=[], errors={})
        if attach:
            self.log("Reconnected to managed Strata pid " + str(process.pid) if process else "Attached to " + target["url"])
        else:
            message = "Started pid " + str(process.pid)
            if os.name == "nt" and profile.get("backend") == "strata":
                message += ", created " + str(strata_process.creation_ticks(process._handle))
            self.log(message)
        return self.state()

    def read_logs(self, process, profile, env):
        clocks = t10_clocks.ModelClocks(process, profile, env, self.log)
        try:
            if process.stdout is not None:
                for line in iter(process.stdout.readline, b""):
                    text = line.decode("utf-8", "replace")
                    clocks.observe(text)
                    if not clocks.quiet:
                        self.log(text)
            code = process.wait()
            self.log("Process exited with code " + str(code))
        finally:
            clocks.close()
            if process.stdout is not None:
                process.stdout.close()
            if getattr(process, "launcher_job", None):
                process.launcher_job.Close()

    def stop(self):
        with self.lock:
            process = self.process
            reader, self.reader = self.reader, None
            self.process, self.active, self.target = None, None, None
            self.snapshot = dict(state="stopped", metrics={}, slots=[], errors={})
        if process and process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, **WINDOWS)
            else:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=5)
        if getattr(process, "launcher_job", None):
            process.launcher_job.Close()
        if reader:
            reader.join(timeout=5)
        return self.state()

    def state(self):
        with self.lock:
            result = copy.deepcopy(self.snapshot)
            result.update(active=copy.deepcopy(self.active), target={"url": self.target["url"]} if self.target else None, pid=self.process.pid if self.process and self.process.poll() is None else None, owned=self.process is not None, logs=list(self.logs))
            if self.process and self.process.poll() is not None:
                result.update(state="exited", exit_code=self.process.returncode, metrics={}, slots=[], errors={"process": "Process exited with code " + str(self.process.returncode)})
            return result

    def upstream(self):
        with self.lock:
            if not self.target or (self.process and self.process.poll() is not None):
                raise ValueError("Start or attach a server first")
            return copy.deepcopy(self.target), self.active["id"]

    def monitor(self):
        from urllib.parse import urlencode
        while not self.stop_event.wait(2):
            with self.lock:
                target, profile = copy.deepcopy(self.target), copy.deepcopy(self.active)
                process = self.process
                previous_state = self.snapshot.get("state")
            if not target or (process and process.poll() is not None):
                continue
            sample = dict(timestamp=time.time(), state="ready", metrics={}, slots=[], errors={}, model=target.get("model", ""))
            suffix = "?" + urlencode({"model": target["model"]}) if target.get("model") else ""
            if profile.get("backend") == "strata":
                try:
                    sample.update(strata_backend.read_sample(target, fetch))
                except Exception as exc:
                    sample.update(state="loading" if process and previous_state == "loading" else "unavailable", errors={"strata": str(exc)[:200]})
            for endpoint in (() if profile.get("backend") == "strata" else ("health", "metrics", "slots", "props")):
                try:
                    body, headers = fetch(target, "/" + endpoint + (suffix if endpoint != "health" else ""))
                    if endpoint == "metrics":
                        for line in body.splitlines():
                            if line.startswith("llamacpp:"):
                                name, value = line.rsplit(None, 1)
                                if "{" not in name:
                                    sample["metrics"][name.removeprefix("llamacpp:")] = float(value)
                        sample["process_start"] = next((v for k, v in headers.items() if k.lower() == "process-start-time-unix"), None)
                    elif endpoint == "slots":
                        slots = json.loads(body)
                        if not isinstance(slots, list):
                            raise ValueError("Expected a slot array; select a monitor model for router mode")
                        sample["slots"] = [{k: v for k, v in slot.items() if k not in ("prompt", "generated")} for slot in slots]
                    elif endpoint == "props":
                        props = json.loads(body)
                        sample["model"] = props.get("model_alias") or props.get("model_path") or sample["model"]
                        sample["props"] = {k: props.get(k) for k in ("total_slots", "is_sleeping", "default_generation_settings", "role")}
                except Exception as exc:
                    sample["errors"][endpoint] = str(exc)[:200]
                    if endpoint == "health":
                        sample["state"] = "unavailable"
            with self.lock:
                if self.active != profile or self.target != target:
                    continue
                self.snapshot = sample
            try:
                with self.store.lock, self.store.db() as db:
                    db.execute("INSERT INTO samples VALUES (?,?,?)", (sample["timestamp"], profile["id"], dumps(sample)))
                    db.execute("DELETE FROM samples WHERE timestamp<?", (time.time() - 86400,))
            except Exception as exc:
                self.log("Could not save monitor sample: " + str(exc))

    def history(self, profile_id):
        with self.store.db() as db:
            rows = db.execute("SELECT value FROM samples WHERE profile=? ORDER BY timestamp DESC LIMIT 300", (profile_id,)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def close(self):
        self.stop_event.set()
        self.stop()
        self.thread.join(timeout=10)
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)


class RouteError(ValueError):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


class Manager:
    help = Engine.help
    history = Engine.history

    def __init__(self, store):
        self.store = store
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.engines = {}
        self.busy = {}
        self.starting = {}
        self.closed = False
        self.logs = deque(maxlen=100)

    def log(self, line):
        with self.lock:
            self.logs.append(dict(time=time.time(), text=line.rstrip()[:8000]))

    def recover_strata(self):
        if os.name != "nt":
            return
        for profile in self.store.config()["profiles"]:
            if profile.get("backend") != "strata":
                continue
            profile_id = profile["id"]
            try:
                target = target_for(profile)
                process = strata_process.recover(profile, self.store.directory, target,
                                                 engine_logfile(self.store.directory, profile_id))
                if process is not None:
                    engine = Engine(self.store, profile_id)
                    self.engines[profile_id] = engine
                    engine.start(profile_id, attach=True, recovered=process)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.log("Could not reconnect to " + profile_id + ": " + str(exc))

    @property
    def process(self):
        with self.lock:
            engine = self.engines.get(self.store.config()["default_profile"])
            return engine.process if engine else None

    def profiles(self, config=None):
        config = config or self.store.config()
        profiles = []
        for profile in config["profiles"]:
            engine = self.engines.get(profile["id"])
            if engine:
                with engine.lock:
                    profile = engine.active or self.starting.get(profile["id"], profile)
            else:
                profile = self.starting.get(profile["id"], profile)
            profiles.append(profile)
        return profiles

    def save(self, config):
        with self.lock:
            if self.closed:
                raise ValueError("Launcher is shutting down")
            if self.busy:
                raise ValueError("Wait for the running start/stop operation before saving")
            ids = {p.get("id") for p in config.get("profiles", []) if isinstance(p, dict)}
            if any(e.active and key not in ids for key, e in self.engines.items()):
                raise ValueError("Stop or detach a profile before deleting it")
            validate_routes([p for p in self.profiles(config) if p["id"] in self.engines and self.engines[p["id"]].active])
            self.store.save(config)
            removed = [self.engines.pop(key) for key in list(self.engines) if key not in ids]
        for engine in removed:
            engine.close()

    def operate(self, profile_id, action, attach=False, worker_role=None):
        with self.condition:
            if self.closed:
                raise ValueError("Launcher is shutting down")
            profile = self.store.profile(profile_id)
            profile_id = profile["id"]
            if worker_role is None and not attach:
                config = self.store.config()
                if profile_id != config["default_profile"]:
                    worker_role = next((r for r, p in config["agents"].items() if p == profile_id), None)
            if profile_id in self.busy:
                raise RouteError("A start/stop operation is already running for this profile", 409)
            engine = self.engines.get(profile_id)
            state = engine.state() if engine else {}
            if worker_role is not None:
                worker, main = self.worker_profiles(worker_role)
                if worker["id"] != profile_id:
                    raise RouteError("Worker role binding changed; refresh its status", 409)
                if action == "start" and state.get("active") and state.get("state") != "exited":
                    return self.state(profile_id)
                if action != "stop":
                    check_worker_devices(worker, main)
            if action == "restart" and state.get("active") and not state.get("owned"):
                raise ValueError("An attached external server cannot be restarted by the launcher")
            if action == "start" and state.get("active"):
                if worker_role is not None and state["state"] == "exited":
                    action = "restart"
                else:
                    raise ValueError("Stop or detach the active profile first")
            if action != "stop":
                validate_profile(profile)
                effective = self.profiles()
                validate_routes([profile if p["id"] == profile_id else p for p in effective if p["id"] == profile_id or p.get("api_models") or p["id"] in self.starting or (p["id"] in self.engines and self.engines[p["id"]].active)])
                def address(p):
                    url = urlsplit(target_for(p, read_key=False)["url"])
                    return ("loopback" if url.hostname in ("localhost", "127.0.0.1", "::1") else url.hostname, url.port or (443 if url.scheme == "https" else 80))
                target_address = address(profile)
                for other in effective:
                    key = other["id"]
                    if key != profile_id and (key in self.starting or (key in self.engines and self.engines[key].active)) and address(other) == target_address:
                        raise ValueError("Another active profile already uses this upstream port")
                self.starting[profile_id] = copy.deepcopy(profile)
            self.busy[profile_id] = action
        try:
            if engine and action in ("stop", "restart"):
                engine.stop()
            if action != "stop":
                if engine is None:
                    engine = Engine(self.store, profile_id)
                    with self.lock:
                        self.engines[profile_id] = engine
                engine.start(profile_id, attach)
        finally:
            with self.condition:
                self.busy.pop(profile_id, None)
                self.starting.pop(profile_id, None)
                self.condition.notify_all()
        return self.state(profile_id)

    def start(self, profile_id=None, attach=False):
        return self.operate(profile_id, "start", attach)

    def stop(self, profile_id=None):
        return self.operate(profile_id or self.store.config()["default_profile"], "stop")

    def restart(self, profile_id=None):
        return self.operate(profile_id or self.store.config()["default_profile"], "restart")

    def state(self, profile_id=None):
        with self.lock:
            config = self.store.config()
            selected = profile_id or config["default_profile"]
            result = None
            instances = []
            for p in config["profiles"]:
                engine = self.engines.get(p["id"])
                s = engine.state() if engine else dict(state="stopped", active=None, target=None, pid=None, owned=False, logs=[], metrics={}, slots=[], errors={})
                s.update(profile_id=p["id"], name=p["name"], running=bool(s["active"]), api_models=model_names(s["active"] or p), pending_changes=bool(s["active"] and s["active"] != p))
                s["operation"] = self.busy.get(p["id"])
                if s["operation"]:
                    s["state"] = "stopping" if s["operation"] == "stop" else "loading"
                if p["id"] == selected:
                    result = s
                instances.append({k: v for k, v in s.items() if k not in ("logs", "active", "props")})
            if result is None:
                raise ValueError("Profile not found")
            result["logs"] += list(self.logs)
            result.update(instances=instances, default_profile=config["default_profile"], agents=config["agents"])
            return result

    def upstream(self, model=""):
        with self.lock:
            config = self.store.config()
            profiles = self.profiles(config)
            matches = [p for p in profiles if model and model in model_names(p)]
            running_matches = [p for p in matches if p["id"] in self.engines and self.engines[p["id"]].active]
            if running_matches:
                matches = running_matches
            if len(matches) > 1:
                raise RouteError("Ambiguous model route: " + model, 409)
            if matches:
                profile = matches[0]
            elif model and not (len(profiles) == 1 and not profiles[0].get("api_models")):
                raise RouteError("Unknown model: " + model, 404)
            else:
                profile = next(p for p in profiles if p["id"] == config["default_profile"])
            engine = self.engines.get(profile["id"])
            if not engine:
                raise RouteError("Start or attach the requested profile first: " + profile["name"])
            try:
                target, profile_id = engine.upstream()
            except ValueError as exc:
                raise RouteError("Requested profile is not running: " + profile["name"]) from exc
            target["request_model"] = profile.get("upstream_model", "")
            target["public_model"] = model or next(iter(model_names(profile)), "") or engine.state().get("model", "") or "default"
            return target, profile_id

    def models(self):
        with self.lock:
            profiles = self.profiles()
            if len(profiles) == 1 and not profiles[0].get("api_models"):
                return None
            data = []
            for p in profiles:
                engine = self.engines.get(p["id"])
                if not engine:
                    continue
                with engine.lock:
                    active, process = engine.active, engine.process
                if not active or (process and process.poll() is not None):
                    continue
                data.extend(dict(id=name, object="model", created=0, owned_by="llama-desk") for name in model_names(p))
            return dict(object="list", data=data)

    def deployment(self, stop=False):
        config = self.store.config()
        ids = list(dict.fromkeys([config["default_profile"], *filter(None, config["agents"].values())]))
        results, errors = {}, {}
        for profile_id in reversed(ids) if stop else ids:
            try:
                engine = self.engines.get(profile_id)
                state = engine.state() if engine else {}
                if stop:
                    results[profile_id] = self.stop(profile_id)["state"]
                elif state.get("active"):
                    results[profile_id] = self.restart(profile_id)["state"] if state["state"] == "exited" else state["state"]
                else:
                    results[profile_id] = self.start(profile_id)["state"]
            except (ValueError, OSError) as exc:
                errors[profile_id] = str(exc)
        return dict(results=results, errors=errors)

    def worker_profiles(self, role):
        with self.lock:
            config = self.store.config()
            profile_id = config["agents"].get(role) if isinstance(role, str) else None
            if not profile_id:
                raise RouteError("Unknown or disabled worker role", 404)
            if profile_id == config["default_profile"]:
                raise RouteError("The main model cannot be controlled through a worker role", 403)
            main = next(p for p in self.profiles(config) if p["id"] == config["default_profile"])
            return self.store.profile(profile_id), main

    def workers(self):
        with self.lock:
            config = self.store.config()
            states = {s["profile_id"]: s for s in self.state()["instances"]}
            profiles = {p["id"]: p for p in config["profiles"]}
            main = next(p for p in self.profiles(config) if p["id"] == config["default_profile"])
            reasons = {}
            result = []
            for role, profile_id in config["agents"].items():
                settings = config.get("agent_options", {}).get(role, {})
                item = dict(role=role, agent="worker-" + role, profile=profile_id, description=settings.get("description", ""), shared_roles=[r for r, p in config["agents"].items() if p and p == profile_id], state="disabled", ready=False, owned=False, can_start=False, can_stop=False, can_restart=False)
                if not profile_id:
                    result.append(item)
                    continue
                state = states[profile_id]
                item.update(state=state["state"], ready=state["state"] == "ready", owned=state["owned"], pid=state["pid"], models=state["api_models"], operation=state["operation"], exit_code=state.get("exit_code"), error=state["errors"].get("process", ""), active_requests=sum(bool(s.get("is_processing")) for s in state["slots"]))
                try:
                    if profile_id == config["default_profile"]:
                        raise ValueError("The main model cannot be controlled through a worker role")
                    item["can_stop"] = state["running"] and not state["operation"]
                    if profile_id not in reasons:
                        try:
                            check_worker_devices(profiles[profile_id], main)
                            reasons[profile_id] = ""
                        except ValueError as exc:
                            reasons[profile_id] = str(exc)
                    if reasons[profile_id]:
                        raise ValueError(reasons[profile_id])
                    item["can_start"] = (not state["running"] or state["state"] == "exited") and not state["operation"]
                    item["can_restart"] = (not state["running"] or state["owned"]) and not state["operation"]
                except ValueError as exc:
                    item["reason"] = str(exc)
                result.append(item)
            return dict(workers=result)

    def control_worker(self, role, action, actor="manual"):
        if action not in ("start", "stop", "restart"):
            raise ValueError("Unknown worker action")
        worker, _ = self.worker_profiles(role)
        before = self.state(worker["id"])
        state = self.operate(worker["id"], action, worker_role=role)
        message = f"Worker {role}: {action} by {actor}"
        self.log(message)
        engine = self.engines.get(worker["id"])
        if engine:
            engine.log(message)
        return dict(role=role, profile=worker["id"], action=action, state=state["state"], ready=state["state"] == "ready", detached=bool(action == "stop" and before["running"] and not before["owned"]), affected_roles=[r for r, p in self.store.config()["agents"].items() if p == worker["id"]])

    def opencode(self, api_url):
        config = self.store.config()
        selected = [self.store.profile(profile_id) for profile_id in dict.fromkeys([config["default_profile"], *filter(None, config["agents"].values())])]
        validate_routes(selected)
        models, names = {}, {}
        for p in selected:
            aliases = model_names(p)
            if not aliases:
                raise ValueError("Set an API model name for " + p["name"])
            name = aliases[0]
            names[p["id"]] = "llamadesk/" + name
            count = max(1, int(arg_value(p["argv"], {"-np", "--parallel"}, "1")))
            context = int(arg_value(p["argv"], {"--kv-unified-per-slot"}, "0")) or int(arg_value(p["argv"], {"-c", "--ctx-size"}, "0")) // count
            if p.get("backend") == "strata":
                context = int(arg_value(p["argv"], {"--max-context"}, str(p.get("opencode", {}).get("main_context", 0))))
            model = dict(name=p["name"], tool_call=True)
            if context > 0:
                output = p.get("opencode", {}).get("main_output", 0)
                if isinstance(output, bool) or not isinstance(output, int) or output < 0:
                    raise ValueError("OpenCode output budget must be a nonnegative integer")
                model["limit"] = dict(context=context, output=min(output, context) if output else context)
            models[name] = model
        main_name = names[config["default_profile"]]
        instructions = "Use the configured worker-<role> subagents. Use the llamadesk MCP server's workers_status, worker_start, worker_stop and worker_restart tools through the interface advertised by the client. In OpenCode Code Mode, use execute and the exact tools.llamadesk methods shown in its catalog. Before delegating, inspect workers_status, start the role's service if stopped, and poll until ready. Report an exited worker instead of repeatedly restarting it. You can stop a worker after its tasks finish to release memory. Stopping a shared service affects all roles listed in shared_roles. Worker controls cannot stop or restart the main model. Do not substitute shell commands for a rejected worker action."
        agents = {name: dict(model=main_name, prompt=instructions, tools={"llamadesk_*": True, "llamadesk.*": True}, permission={"task": "allow", "subagent": "allow", "llamadesk_*": "allow", "llamadesk.*": "allow"}) for name in ("build", "plan")}
        agents.update(general=dict(disable=True), explore=dict(disable=True))
        for role, profile_id in config["agents"].items():
            if not profile_id:
                continue
            settings = config.get("agent_options", {}).get(role, {})
            permission = {"task": "deny", "subagent": "deny", "llamadesk_*": "deny", "llamadesk.*": "deny"}
            if settings.get("read_only"):
                permission.update(edit="deny", write="deny", bash="deny")
            agents["worker-" + role] = dict(mode="subagent", model=names[profile_id], description=settings.get("description") or "Local worker role: " + role, tools={"llamadesk_*": False, "llamadesk.*": False}, permission=permission)
            if settings.get("prompt"):
                agents["worker-" + role]["prompt"] = settings["prompt"]
        mcp = {"llamadesk": dict(type="local", command=[sys.executable, str(Path(__file__).with_name("worker_mcp.py")), "--url", api_url], environment={"LLAMA_DESK_WORKER_KEY": "{env:LLAMA_DESK_WORKER_KEY}"}, enabled=any(config["agents"].values()), timeout=60000)}
        return {"$schema": "https://opencode.ai/config.json", "model": main_name, "small_model": main_name, "compaction": dict(auto=True, prune=True), "provider": {"llamadesk": {"npm": "@ai-sdk/openai-compatible", "name": "Llama Desk", "options": {"baseURL": api_url, "apiKey": "{env:LLAMA_DESK_API_KEY}"}, "models": models}}, "agent": agents, "mcp": mcp}

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.wait_for(lambda: not self.busy)
            engines = list(self.engines.values())
        for engine in engines:
            engine.close()
