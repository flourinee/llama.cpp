# Llama Desk on Windows

Run `start.cmd` with Python 3.10 or newer available on PATH. For a separate test instance use a new data directory and unused ports, for example `./start.ps1 -Port 18787 -ApiPort 18788 -DataDir "$env:TEMP/llama-desk-test"`. The launcher stores local settings and usage data outside the source files. Keep data directories and API keys private.

In the model settings choose the llama.cpp backend, set the path to the built `llama-server.exe`, and select a local GGUF. The [T10 guide](../docs/development/t10-sm75.md) describes the build and available weight formats.

The T10 multi-agent panel edits the argument preview. Choose slots, tokens per slot and optional KV, draft or projector settings. Verify the GPU list and total pool before saving and restarting the selected service. Multiple roles can share the same server. Stop or restart affects all roles bound to that service. Keep the API bound to loopback unless remote access has been configured deliberately.

The optional Windows GPU clock helper can request elevation. Decline to keep automatic clock management. Closing the browser does not stop the launcher. Use the exit control or `stop.cmd` with the same data directory. Existing externally managed services remain under their original owner.
