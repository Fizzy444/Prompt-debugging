"""Day 2: Capture and inspect default trace payloads across Arize Phoenix, Langfuse, and LangSmith.

Uses a deterministic local OpenAI-compatible mock HTTP server so all three SDKs
can be exercised and compared with zero external LLM API keys required.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterator
import uuid
import zlib

from dotenv import load_dotenv


PROMPT_TEMPLATE = "You are a {tone} support assistant helping with {topic}."
PROMPT_VARIABLES = {
    "tone": "concise",
    "topic": "order tracking",
    "order_id": "ORD-1042",
}
USER_MESSAGE = "Where is order ORD-1042?"

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up current shipping status and ETA for an order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order identifier, e.g. ORD-1042",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    }
]

MODEL_PARAMS: dict[str, Any] = {
    "model": "gpt-4o-mini",
    "temperature": 0.2,
    "max_tokens": 256,
    "top_p": 0.9,
}


def lookup_order_status(order_id: str) -> dict[str, str]:
    """Deterministic simulated tool with realistic latency."""
    time.sleep(0.012)
    return {"order_id": order_id, "status": "Shipped", "eta": "Friday"}


def build_initial_messages() -> list[dict[str, Any]]:
    """Render the prompt template with PROMPT_VARIABLES and append the user turn."""
    system_prompt = PROMPT_TEMPLATE.format(
        tone=PROMPT_VARIABLES["tone"],
        topic=PROMPT_VARIABLES["topic"],
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": USER_MESSAGE},
    ]


def _make_mock_openai_handler() -> type[BaseHTTPRequestHandler]:
    class MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length else b"{}"
            req = json.loads(raw_body.decode("utf-8"))

            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return

            time.sleep(0.015)
            messages = req.get("messages", [])
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            model = req.get("model", MODEL_PARAMS["model"])
            now = int(time.time())

            if not has_tool_result:
                payload = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": now,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_order_1042",
                                        "type": "function",
                                        "function": {
                                            "name": "lookup_order_status",
                                            "arguments": json.dumps({"order_id": "ORD-1042"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 142,
                        "completion_tokens": 24,
                        "total_tokens": 166,
                        "prompt_tokens_details": {"cached_tokens": 32},
                        "completion_tokens_details": {"reasoning_tokens": 8},
                    },
                }
            else:
                payload = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": now,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Order ORD-1042 is Shipped and arrives Friday.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 188,
                        "completion_tokens": 19,
                        "total_tokens": 207,
                        "prompt_tokens_details": {"cached_tokens": 64},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }

            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return MockOpenAIHandler


@contextmanager
def run_mock_openai_server() -> Iterator[str]:
    """Start a local OpenAI-compatible mock server and yield its base_url."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_openai_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _run_two_turn_openai_workflow(
    openai_client: Any,
    tool_executor: Callable[[str], dict[str, str]],
) -> str:
    """Execute a shared 2-turn tool-calling chat completion workflow."""
    messages = build_initial_messages()
    first = openai_client.chat.completions.create(
        messages=messages,
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
        **MODEL_PARAMS,
    )
    assistant_msg = first.choices[0].message
    tool_call = assistant_msg.tool_calls[0]
    args = json.loads(tool_call.function.arguments)
    tool_result = tool_executor(args["order_id"])

    messages.append(
        {
            "role": "assistant",
            "content": assistant_msg.content,
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(tool_result),
        }
    )

    second = openai_client.chat.completions.create(
        messages=messages,
        tools=TOOLS_SCHEMA,
        **MODEL_PARAMS,
    )
    return second.choices[0].message.content or ""


def _serialize_otel_span(span: Any) -> dict[str, Any]:
    """Convert an OpenTelemetry ReadableSpan into a JSON-serializable dict."""
    duration_ms = None
    if span.start_time is not None and span.end_time is not None:
        duration_ms = round((span.end_time - span.start_time) / 1_000_000, 3)

    attrs: dict[str, Any] = {}
    for key, value in sorted((span.attributes or {}).items()):
        if isinstance(value, str) and (value.startswith("{") or value.startswith("[")):
            try:
                attrs[key] = json.loads(value)
                continue
            except Exception:
                pass
        attrs[key] = list(value) if isinstance(value, tuple) else value

    return {
        "name": span.name,
        "trace_id": f"{span.context.trace_id:032x}",
        "span_id": f"{span.context.span_id:016x}",
        "parent_span_id": f"{span.parent.span_id:016x}" if span.parent else None,
        "start_time_ns": span.start_time,
        "end_time_ns": span.end_time,
        "duration_ms": duration_ms,
        "status": span.status.status_code.name if span.status else "UNSET",
        "attributes": attrs,
    }


def capture_phoenix(live: bool = False) -> dict[str, Any]:
    """Capture default OpenInference OTel trace payloads for Arize Phoenix."""
    import openai
    from openinference.instrumentation.openai import OpenAIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory_exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create({"openinference.project.name": "day2-payload-inspection"})
    )
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))

    if live:
        try:
            import httpx
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            phoenix_url = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006").rstrip("/")
            if httpx.get(phoenix_url, timeout=2.0).status_code < 400:
                provider.add_span_processor(
                    SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{phoenix_url}/v1/traces"))
                )
        except Exception:
            pass

    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(tracer_provider=provider)

    try:
        with run_mock_openai_server() as base_url:
            client = openai.OpenAI(base_url=base_url, api_key="sk-mock-phoenix")
            tracer = provider.get_tracer("day2.phoenix")

            def run_tool(order_id: str) -> dict[str, str]:
                with tracer.start_as_current_span("lookup_order_status") as tool_span:
                    tool_span.set_attribute("openinference.span.kind", "TOOL")
                    tool_span.set_attribute("tool.name", "lookup_order_status")
                    tool_span.set_attribute("input.value", json.dumps({"order_id": order_id}))
                    res = lookup_order_status(order_id)
                    tool_span.set_attribute("output.value", json.dumps(res))
                    return res

            with tracer.start_as_current_span("support-workflow") as root_span:
                root_span.set_attribute("openinference.span.kind", "CHAIN")
                root_span.set_attribute("input.value", USER_MESSAGE)
                answer = _run_two_turn_openai_workflow(client, run_tool)
                root_span.set_attribute("output.value", answer)

            provider.force_flush()
            spans = [_serialize_otel_span(s) for s in memory_exporter.get_finished_spans()]
    finally:
        instrumentor.uninstrument()

    return {
        "tool": "arize-phoenix",
        "wire_format": "OTLP / OpenInference Span Attributes",
        "span_count": len(spans),
        "final_answer": answer,
        "spans": spans,
    }


def capture_langfuse(live: bool = False) -> dict[str, Any]:
    """Capture default Langfuse v5 OpenTelemetry trace payloads."""
    from langfuse import Langfuse
    from langfuse.openai import openai as lf_openai
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory_exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-day2-inspect",
        secret_key="sk-lf-day2-inspect",
        base_url="http://127.0.0.1:3100",
        span_exporter=memory_exporter,
    )

    with run_mock_openai_server() as base_url:
        oa_client = lf_openai.OpenAI(base_url=base_url, api_key="sk-mock-langfuse")

        def run_tool(order_id: str) -> dict[str, str]:
            with client.start_as_current_observation(
                as_type="tool",
                name="lookup_order_status",
                input={"order_id": order_id},
            ) as tool_obs:
                res = lookup_order_status(order_id)
                tool_obs.update(output=res)
                return res

        with client.start_as_current_observation(
            as_type="span",
            name="support-workflow",
            input={"user_message": USER_MESSAGE},
        ) as root_obs:
            answer = _run_two_turn_openai_workflow(oa_client, run_tool)
            root_obs.update(output={"answer": answer})

    client.flush()
    spans = [_serialize_otel_span(s) for s in memory_exporter.get_finished_spans()]
    client.shutdown()

    if live:
        try:
            import httpx

            lf_url = (
                os.getenv("LANGFUSE_BASE_URL")
                or os.getenv("LANGFUSE_HOST")
                or "http://localhost:3100"
            ).rstrip("/")
            if httpx.get(f"{lf_url}/api/public/health", timeout=2.0).status_code < 400:
                live_client = Langfuse()
                if live_client.auth_check():
                    with run_mock_openai_server() as base_url:
                        live_oa = lf_openai.OpenAI(base_url=base_url, api_key="sk-mock-langfuse")
                        with live_client.start_as_current_observation(
                            as_type="span",
                            name="support-workflow",
                            input={"user_message": USER_MESSAGE},
                        ) as root_obs:
                            res = _run_two_turn_openai_workflow(live_oa, lookup_order_status)
                            root_obs.update(output={"answer": res})
                    live_client.flush()
                live_client.shutdown()
        except Exception:
            pass

    return {
        "tool": "langfuse",
        "wire_format": "OTLP / Langfuse Span Attributes (langfuse.observation.*)",
        "span_count": len(spans),
        "final_answer": answer,
        "spans": spans,
    }


def _decode_langsmith_multipart(content_type: str, body: bytes) -> list[dict[str, Any]]:
    """Decode a LangSmith /runs/multipart HTTP payload into structured parts."""
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_block + body)
    decoded_parts: list[dict[str, Any]] = []
    for part in msg.iter_parts():
        part_name = part.get_param("name", header="content-disposition") or "unknown"
        raw_payload = part.get_payload(decode=True) or b""
        if part.get_content_type() == "application/json" or raw_payload.lstrip().startswith((b"{", b"[")):
            try:
                parsed = json.loads(raw_payload.decode("utf-8"))
            except Exception:
                parsed = raw_payload.decode("utf-8", errors="replace")
        else:
            parsed = raw_payload.decode("utf-8", errors="replace")
        decoded_parts.append({"part_name": part_name, "data": parsed})
    return decoded_parts


def _merge_langsmith_runs(requests_log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge LangSmith post/patch/sub-part payloads by run ID for inspection."""
    runs: dict[str, dict[str, Any]] = {}

    for req in requests_log:
        path = req["path"]
        if path == "/runs/multipart":
            for part in req["parts"]:
                pname = part["part_name"]
                data = part["data"]
                # Format: "<op>.<run_id>" or "<op>.<run_id>.<field>"
                segments = pname.split(".")
                if len(segments) < 2:
                    continue
                op, run_id = segments[0], segments[1]
                entry = runs.setdefault(run_id, {"id": run_id, "_ops": []})
                entry["_ops"].append(pname)
                if len(segments) == 2 and isinstance(data, dict):
                    entry.update(data)
                elif len(segments) == 3:
                    field = segments[2]
                    entry[field] = data
        elif path.startswith("/runs/batch"):
            for op in ("post", "patch"):
                for item in req.get("json", {}).get(op, []):
                    run_id = item.get("id", "unknown")
                    entry = runs.setdefault(run_id, {"id": run_id, "_ops": []})
                    entry["_ops"].append(op)
                    entry.update(item)
        elif path.startswith("/runs"):
            item = req.get("json", {})
            run_id = item.get("id") or path.rsplit("/", 1)[-1]
            entry = runs.setdefault(run_id, {"id": run_id, "_ops": []})
            entry["_ops"].append(req["method"].lower())
            entry.update(item)

    result = sorted(runs.values(), key=lambda r: (r.get("start_time") or "", r.get("name") or ""))
    for run in result:
        st, et = run.get("start_time"), run.get("end_time")
        if isinstance(st, str) and isinstance(et, str):
            try:
                dt = datetime.fromisoformat(et) - datetime.fromisoformat(st)
                run["duration_ms"] = round(dt.total_seconds() * 1000, 3)
            except ValueError:
                pass
    return result


@contextmanager
def run_mock_langsmith_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Start an in-process LangSmith capture server and yield (api_url, captured_requests)."""
    captured: list[dict[str, Any]] = []
    lock = threading.Lock()

    class MockLangSmithHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            encoding = (self.headers.get("Content-Encoding") or "").lower()
            if encoding == "zstd":
                try:
                    import zstandard as zstd

                    raw = zstd.ZstdDecompressor().decompress(raw)
                except Exception:
                    pass
            elif encoding == "gzip":
                raw = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
            return raw

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/info":
                body = json.dumps(
                    {
                        "version": "mock",
                        "batch_ingest_config": {
                            "use_multipart_endpoint": True,
                            "size_limit": 20971520,
                            "size_limit_bytes": 20971520,
                            "scale_up_qsize_trigger": 1000,
                            "scale_up_nthreads_limit": 4,
                        },
                        "instance_flags": {"zstd_compression_enabled": False},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def _handle_write(self, method: str) -> None:
            raw = self._read_body()
            ctype = self.headers.get("Content-Type", "")
            record: dict[str, Any] = {
                "method": method,
                "path": self.path,
                "content_type": ctype,
            }
            if "multipart/form-data" in ctype:
                record["parts"] = _decode_langsmith_multipart(ctype, raw)
            elif raw:
                try:
                    record["json"] = json.loads(raw.decode("utf-8"))
                except Exception:
                    record["raw"] = raw.decode("utf-8", errors="replace")

            with lock:
                captured.append(record)

            resp = b'{"status":"accepted"}'
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def do_POST(self) -> None:
            self._handle_write("POST")

        def do_PATCH(self) -> None:
            self._handle_write("PATCH")

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockLangSmithHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}", captured
    finally:
        server.shutdown()
        server.server_close()


def capture_langsmith(live: bool = False) -> dict[str, Any]:
    """Capture default LangSmith RunTree / multipart trace payloads."""
    import logging
    import openai
    from langsmith import Client, traceable
    from langsmith.wrappers import wrap_openai

    logging.getLogger("langsmith").setLevel(logging.ERROR)
    os.environ["LANGSMITH_TRACING"] = "true"

    with run_mock_langsmith_server() as (api_url, captured_requests):
        ls_client = Client(
            api_url=api_url,
            api_key="lsv2_pt_mock_langsmith_capture",
            auto_batch_tracing=True,
        )

        with run_mock_openai_server() as openai_base_url:
            wrapped_oa = wrap_openai(
                openai.OpenAI(base_url=openai_base_url, api_key="sk-mock-langsmith"),
                tracing_extra={"client": ls_client},
            )

            @traceable(name="lookup_order_status", run_type="tool", client=ls_client)
            def traced_tool(order_id: str) -> dict[str, str]:
                return lookup_order_status(order_id)

            @traceable(name="support-workflow", run_type="chain", client=ls_client)
            def traced_workflow(user_message: str) -> str:
                return _run_two_turn_openai_workflow(wrapped_oa, traced_tool)

            answer = traced_workflow(USER_MESSAGE)

        ls_client.flush()
        ls_client.close()

    runs = _merge_langsmith_runs(captured_requests)

    if live:
        real_key = os.getenv("LANGSMITH_API_KEY", "").strip()
        if real_key and real_key != "lsv2_pt_your_langsmith_api_key_here":
            try:
                live_client = Client()
                with run_mock_openai_server() as openai_base_url:
                    live_oa = wrap_openai(
                        openai.OpenAI(base_url=openai_base_url, api_key="sk-mock-langsmith"),
                        tracing_extra={"client": live_client},
                    )

                    @traceable(name="support-workflow", run_type="chain", client=live_client)
                    def live_workflow(user_message: str) -> str:
                        return _run_two_turn_openai_workflow(live_oa, lookup_order_status)

                    live_workflow(USER_MESSAGE)
                live_client.flush()
                live_client.close()
            except Exception:
                pass

    return {
        "tool": "langsmith",
        "wire_format": "LangSmith RunTree (POST /runs/multipart)",
        "run_count": len(runs),
        "final_answer": answer,
        "raw_http_requests_count": len(captured_requests),
        "runs": runs,
    }


def run_worker_subprocess(tool_name: str, live: bool) -> dict[str, Any]:
    """Run each tool capture in an isolated process to avoid global OTel state collisions."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", tool_name]
    if live:
        cmd.append("--live")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=45)
    return json.loads(proc.stdout)


def print_field_summary(results: dict[str, Any]) -> None:
    """Print a concise summary of where key fields appear in each captured payload."""
    print("\nDay 2 Payload Inspection Summary")
    print("=" * 60)

    phoenix_llm = next(
        (
            s
            for s in results["arize_phoenix"]["spans"]
            if s["attributes"].get("openinference.span.kind") == "LLM"
        ),
        {},
    )
    lf_gen = next(
        (
            s
            for s in results["langfuse"]["spans"]
            if s["attributes"].get("langfuse.observation.type") == "generation"
        ),
        {},
    )
    ls_llm = next(
        (r for r in results["langsmith"]["runs"] if r.get("run_type") == "llm"),
        {},
    )

    print(
        f"Arize Phoenix : {results['arize_phoenix']['span_count']} spans | "
        f"LLM attrs sample keys={len(phoenix_llm.get('attributes', {}))} | "
        f"latency={phoenix_llm.get('duration_ms')}ms"
    )
    print(
        f"Langfuse      : {results['langfuse']['span_count']} spans | "
        f"Gen attrs keys={sorted(lf_gen.get('attributes', {}).keys())} | "
        f"latency={lf_gen.get('duration_ms')}ms"
    )
    print(
        f"LangSmith     : {results['langsmith']['run_count']} runs | "
        f"LLM run top keys={sorted(k for k in ls_llm.keys() if k != '_ops')}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect default trace payloads across 3 tools.")
    parser.add_argument(
        "--worker",
        choices=["phoenix", "langfuse", "langsmith"],
        help="Internal worker mode for isolated capture.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also forward captured traces to any reachable live Phoenix/Langfuse/LangSmith.",
    )
    parser.add_argument(
        "--output",
        default="day2/captured_payloads.json",
        help="Output path for captured payloads JSON.",
    )
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

    if args.worker == "phoenix":
        print(json.dumps(capture_phoenix(live=args.live)))
        return 0
    if args.worker == "langfuse":
        print(json.dumps(capture_langfuse(live=args.live)))
        return 0
    if args.worker == "langsmith":
        print(json.dumps(capture_langsmith(live=args.live)))
        return 0

    results = {
        "scenario": {
            "prompt_template": PROMPT_TEMPLATE,
            "prompt_variables": PROMPT_VARIABLES,
            "model_params": MODEL_PARAMS,
            "tools_schema": TOOLS_SCHEMA,
            "user_message": USER_MESSAGE,
        },
        "arize_phoenix": run_worker_subprocess("phoenix", args.live),
        "langfuse": run_worker_subprocess("langfuse", args.live),
        "langsmith": run_worker_subprocess("langsmith", args.live),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_field_summary(results)
    print(f"\nSaved full captured payloads to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
