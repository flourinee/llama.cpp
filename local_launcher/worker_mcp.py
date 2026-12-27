"""Expose configured worker lifecycle controls over MCP stdio."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit


TOOLS = [
    dict(name="workers_status", description="List all configured worker roles, their model services, readiness and shared_roles. Role names are configured by the user, not a fixed list.", inputSchema=dict(type="object", properties={}, additionalProperties=False), annotations=dict(readOnlyHint=True, openWorldHint=False)),
]
for action in ("start", "stop", "restart"):
    description = {
        "start": "Start the model service bound to a configured role. This is idempotent. It returns loading while weights load; poll workers_status until ready before delegating. It never starts or changes the main model.",
        "stop": "Stop a worker and cancel its outstanding requests. All roles in shared_roles use this same service. External attached services are only detached and remain running. The main model is protected.",
        "restart": "Restart a launcher-owned worker. This cancels its outstanding requests and affects every role sharing that service. The main model is protected. Poll workers_status until ready.",
    }[action]
    TOOLS.append(dict(name="worker_" + action, description=description, inputSchema=dict(type="object", properties={"role": dict(type="string", description="An enabled role returned by workers_status")}, required=["role"], additionalProperties=False), annotations=dict(readOnlyHint=False, destructiveHint=action != "start", idempotentHint=action != "restart", openWorldHint=False)))


class Bridge:
    def __init__(self, url, key_env, timeout):
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Use an http(s) API base URL without credentials, query or fragment")
        self.url = url.rstrip("/")
        self.key_env, self.timeout = key_env, timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.initialized = False

    def call_tool(self, name, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        key = os.environ.get(self.key_env, "")
        if not key:
            raise ValueError("Set " + self.key_env + " to a launcher API key with worker-control permission")
        payload = None
        if name == "workers_status":
            if arguments:
                raise ValueError("workers_status takes no arguments")
            path = "/workers"
        elif name in ("worker_start", "worker_stop", "worker_restart"):
            if set(arguments) != {"role"} or not isinstance(arguments["role"], str) or not arguments["role"]:
                raise ValueError("Supply only the configured role name")
            payload = json.dumps(dict(role=arguments["role"], action=name.removeprefix("worker_"))).encode("utf-8")
            path = "/workers/control"
        else:
            raise ValueError("Unknown tool: " + str(name))
        request = urllib.request.Request(self.url + path, data=payload, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                error = json.loads(exc.read(65536)).get("error", {})
                message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
            except (ValueError, UnicodeError):
                message = "Launcher request failed"
            raise ValueError(f"HTTP {exc.code}: {message}") from None

    def handle(self, message):
        request_id = message.get("id") if isinstance(message, dict) else None
        def response(result=None, error=None):
            return dict(jsonrpc="2.0", id=request_id, **({"error": error} if error else {"result": result}))
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return response(error=dict(code=-32600, message="Invalid request"))
        method = message["method"]
        if "id" not in message:
            return None
        params = message.get("params", {})
        if not isinstance(params, dict):
            return response(error=dict(code=-32602, message="Invalid params"))
        if method == "initialize":
            version = params.get("protocolVersion")
            if version not in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
                version = "2025-06-18"
            self.initialized = True
            return response(dict(protocolVersion=version, capabilities=dict(tools={}), serverInfo=dict(name="llama-desk-workers", version="1.0.0")))
        if method == "ping":
            return response({})
        if not self.initialized:
            return response(error=dict(code=-32002, message="Initialize the MCP connection first"))
        if method == "tools/list":
            return response(dict(tools=TOOLS))
        if method == "tools/call":
            try:
                value = self.call_tool(params.get("name"), params.get("arguments", {}))
                return response(dict(content=[dict(type="text", text=json.dumps(value, ensure_ascii=False))], isError=False))
            except (ValueError, OSError, urllib.error.URLError) as exc:
                return response(dict(content=[dict(type="text", text=str(exc))], isError=True))
        return response(error=dict(code=-32601, message="Method not found"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8788/v1")
    parser.add_argument("--key-env", default="LLAMA_DESK_WORKER_KEY")
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    bridge = Bridge(args.url, args.key_env, args.timeout)
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    for line in sys.stdin:
        try:
            result = bridge.handle(json.loads(line))
        except ValueError:
            result = dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="Invalid JSON"))
        if result is not None:
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
