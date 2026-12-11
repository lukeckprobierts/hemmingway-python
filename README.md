# hemmingway-python

PyPI-ready Python client for **Hemmingway Cloud** (`https://cloud.hemmingway.io/v1`, `qwen4-35b` at 1,500 tok/s) and **Hemmingway Writing** (`https://hemmingway.io/v1`, `hemmingway-1.5`).

- **Zero runtime dependencies** (`urllib.request` standard library client: `HemmingwayCloudClient` & `HemmingwayWritingClient`).
- **Streaming SSE** via `stream_chat_completions(...)`.
- **Official `openai` SDK helpers** (`create_openai_client` & `create_async_openai_client`) when installed with `hemmingway[openai]`.

---

## Installation

```bash
pip install hemmingway
# Optional: include official OpenAI Python SDK for async/sync SDK helpers
pip install "hemmingway[openai]"
```

---

## Quick Start (Zero Dependencies)

```python
import os
from hemmingway import HemmingwayCloudClient, HemmingwayWritingClient

# 1. Hemmingway Cloud — Qwen4 35B at 1,500 tok/s (1M context)
cloud = HemmingwayCloudClient(api_key=os.environ["HEMMINGWAY_API_KEY"])
print(cloud.complete("Summarize Raft consensus in 3 bullet points."))

# Streaming SSE chunks
for chunk in cloud.stream_chat_completions(
    [{"role": "user", "content": "Write a Python binary search."}]
):
    delta = chunk["choices"][0]["delta"].get("content", "")
    print(delta, end="", flush=True)

# 2. Hemmingway Writing — Hemmingway-1.5 (natural prose & dialogue)
writer = HemmingwayWritingClient(api_key=os.environ["HEMMINGWAY_API_KEY"])
print(writer.complete("Rewrite this email so it sounds warm and direct: ..."))
```

---

## Official `openai` SDK Helpers (Sync & Async)

```python
import asyncio
from hemmingway import (
    WRITING_BASE_URL,
    create_openai_client,
    create_async_openai_client,
)

client = create_openai_client()  # defaults to https://cloud.hemmingway.io/v1
resp = client.chat.completions.create(
    model="qwen4-35b",
    messages=[{"role": "user", "content": "Hello!"}],
)

async def main():
    aclient = create_async_openai_client(base_url=WRITING_BASE_URL)
    aresp = await aclient.chat.completions.create(
        model="hemmingway-1.5",
        messages=[{"role": "user", "content": "Draft an intro paragraph."}],
    )
    print(aresp.choices[0].message.content)

asyncio.run(main())
```

---

## Models & Pricing Reference

| Model ID | Base URL | Speed / Specialty | Context | Input / Cached / Output (USD per 1M) |
| --- | --- | --- | --- | --- |
| `qwen4-35b` | `https://cloud.hemmingway.io/v1` | 1,500 tok/s · General & code | 1,048,576 | `$0.30` / `$0.06` / `$1.00` |
| `hemmingway-1.5` | `https://hemmingway.io/v1` | Specialist writing | 262,144 | `$0.72` / `$0.072` / `$2.70` |
| `hemmingway-1` | `https://hemmingway.io/v1` | Everyday writing | 262,144 | `$0.72` / `$0.072` / `$2.70` |
| `hemmingway-script` | `https://hemmingway.io/v1` | Screenplay (Fountain) | 262,144 | `$0.72` / `$0.072` / `$2.70` |

---

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Guides & Benchmarks

- [Integration Guides](https://cloud.hemmingway.io/guides/) — OpenAI SDK, OpenAI Agents SDK, Vercel AI SDK, LangChain, Cursor, Cline, SillyTavern
- [Speed Benchmarks](https://cloud.hemmingway.io/benchmarks/) — Live throughput & TTFT comparisons (`qwen4-35b` at 1,500 tok/s)
- [Qwen4 35B Native FP8 Specs](https://cloud.hemmingway.io/models/qwen4-35b-fp8/) — 1M context, 64k output, and `$0.06/1M` prompt caching
- [Qwen4 35B Benchmark Dataset (Hugging Face)](https://huggingface.co/datasets/HemmingwayAI/qwen4-35b-bench-results) — Public benchmark runs & raw results
- [BYOK Config Generator](https://cloud.hemmingway.io/tools/byok-config-generator/) — Ready-to-paste configs for editors, CLI coding agents, and OpenAI-compatible SDKs
- [MCP Config Generator](https://cloud.hemmingway.io/tools/mcp-config-generator/) — Ready-to-paste MCP client configs for Claude Desktop, Cursor, Cline, Windsurf, Zed, and VS Code
- [OpenAI cURL, Node & Python Generator](https://cloud.hemmingway.io/tools/openai-curl-generator/) — Generate ready-to-run cURL, Node.js `fetch`, and Python SDK commands for streaming SSE, strict JSON output, and tool calling
- [Anthropic-to-OpenAI Payload & SDK Migrator](https://cloud.hemmingway.io/tools/anthropic-to-openai-migrator/) — Convert Anthropic `/v1/messages` payloads and tool schemas into OpenAI Chat Completions JSON, Node.js, Python, and cURL
- [Prompt Caching Savings Calculator](https://cloud.hemmingway.io/tools/prompt-caching-calculator/) — Estimate multi-turn coding-agent prompt caching savings on `qwen4-35b` and `hemmingway-1.5`
- [LLM Throughput & Latency Calculator](https://cloud.hemmingway.io/tools/llm-throughput-calculator/) — Compare wall-clock decode time at 1,500 tok/s (`qwen4-35b`) vs standard 75 tok/s endpoints

## License

MIT — see [LICENSE](./LICENSE).
