"""Day 2: Live Gemini tracing script across Arize Phoenix, Langfuse, and LangSmith.

Sends a real 2-turn Gemini tool-calling workflow to each configured tracer
and inspects the emitted span/run fields for prompt variables, hyperparameters,
tool schemas/calls, token usage, and span-level latency.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types
import httpx


PROMPT_TEMPLATE = "You are a {tone} support assistant helping with {topic}."
PROMPT_VARIABLES = {
    "tone": "concise",
    "topic": "order tracking",
    "order_id": "ORD-1042",
}
USER_MESSAGE = "Where is order ORD-1042?"

ORDER_DB = {
    "ORD-1042": {"order_id": "ORD-1042", "status": "Shipped", "eta": "Friday"},
    "ORD-2088": {"order_id": "ORD-2088", "status": "Processing", "eta": "Monday"},
}

ORDER_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {
            "type": "string",
            "description": "Order identifier such as ORD-1042.",
        }
    },
    "required": ["order_id"],
}

GEMINI_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="lookup_order_status",
            description="Look up shipping status and delivery ETA for an order ID.",
            parameters_json_schema=ORDER_TOOL_SCHEMA,
        )
    ]
)

HYPERPARAMETERS = {
    "temperature": 0.2,
    "max_output_tokens": 256,
    "top_p": 0.9,
}


@dataclass
class GeminiTurnResult:
    """Summary of one Gemini generate_content call."""

    response: Any
    usage: dict[str, int]
    function_calls: list[dict[str, Any]]
    text: str


def lookup_order_status(order_id: str) -> dict[str, str]:
    """Deterministic local order lookup tool."""
    return ORDER_DB.get(
        order_id,
        {"order_id": order_id, "status": "Not Found", "eta": "Unknown"},
    )


def require_gemini_key() -> str:
    """Return configured GEMINI_API_KEY or exit with setup instructions."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in .env. "
            "Set GEMINI_API_KEY before running live Gemini traces."
        )
    return api_key


def get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def build_system_instruction() -> str:
    return PROMPT_TEMPLATE.format(
        tone=PROMPT_VARIABLES["tone"],
        topic=PROMPT_VARIABLES["topic"],
    )


def extract_usage_dict(response: Any) -> dict[str, int]:
    """Normalize Gemini GenerateContentResponse.usage_metadata to a plain dict."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {}
    fields = (
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "cached_content_token_count",
        "thoughts_token_count",
    )
    return {
        key: int(val)
        for key in fields
        if (val := getattr(meta, key, None)) is not None
    }


def extract_function_calls(response: Any) -> list[dict[str, Any]]:
    """Extract function calls from Gemini response candidates."""
    calls: list[dict[str, Any]] = []
    for fc in getattr(response, "function_calls", None) or []:
        calls.append(
            {
                "id": getattr(fc, "id", None),
                "name": getattr(fc, "name", None),
                "args": dict(getattr(fc, "args", None) or {}),
            }
        )
    return calls


def make_generate_config(system_instruction: str, include_tools: bool = True) -> types.GenerateContentConfig:
    """Build GenerateContentConfig with explicit hyperparameters and manual tool control."""
    kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": HYPERPARAMETERS["temperature"],
        "max_output_tokens": HYPERPARAMETERS["max_output_tokens"],
        "top_p": HYPERPARAMETERS["top_p"],
    }
    if include_tools:
        kwargs["tools"] = [GEMINI_TOOL]
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
            disable=True
        )
    return types.GenerateContentConfig(**kwargs)


def run_gemini_two_turn_workflow(
    gemini_client: Any,
    model: str,
    invoke_llm: Callable[[str, list[Any], types.GenerateContentConfig], GeminiTurnResult],
    invoke_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> str:
    """Execute a shared 2-turn Gemini tool-calling workflow across any tracer."""
    system_instruction = build_system_instruction()
    config = make_generate_config(system_instruction, include_tools=True)

    initial_contents = [
        types.Content(role="user", parts=[types.Part.from_text(text=USER_MESSAGE)])
    ]
    turn1 = invoke_llm("gemini-tool-selection", initial_contents, config)

    tool_calls = turn1.function_calls
    if not tool_calls:
        return turn1.text

    call = tool_calls[0]
    tool_result = invoke_tool(call["name"], call["args"])

    model_content = turn1.response.candidates[0].content
    tool_response_part = types.Part.from_function_response(
        name=call["name"],
        response=tool_result,
        id=call.get("id"),
    )
    followup_contents = [
        *initial_contents,
        model_content,
        types.Content(role="user", parts=[tool_response_part]),
    ]
    turn2 = invoke_llm("gemini-final-synthesis", followup_contents, config)
    return turn2.text


def trace_phoenix(api_key: str, model: str) -> None:
    """Send live Gemini traces to Arize Phoenix and print captured OpenInference keys."""
    from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    phoenix_url = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006").rstrip("/")
    httpx.get(phoenix_url, timeout=5.0).raise_for_status()

    memory_exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create(
            {"openinference.project.name": os.getenv("PHOENIX_PROJECT_NAME", "prompt-debugging-day2")}
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
    provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{phoenix_url}/v1/traces"))
    )

    instrumentor = GoogleGenAIInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        gemini_client = genai.Client(api_key=api_key)
        tracer = provider.get_tracer("day2.live.phoenix")

        def invoke_llm(_step: str, contents: list[Any], cfg: types.GenerateContentConfig) -> GeminiTurnResult:
            resp = gemini_client.models.generate_content(model=model, contents=contents, config=cfg)
            return GeminiTurnResult(
                response=resp,
                usage=extract_usage_dict(resp),
                function_calls=extract_function_calls(resp),
                text=getattr(resp, "text", "") or "",
            )

        def invoke_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            with tracer.start_as_current_span(name) as span:
                span.set_attribute("openinference.span.kind", "TOOL")
                span.set_attribute("tool.name", name)
                span.set_attribute("input.value", json.dumps(args))
                res = lookup_order_status(args.get("order_id", ""))
                span.set_attribute("output.value", json.dumps(res))
                return res

        with tracer.start_as_current_span("day2-gemini-workflow") as root:
            root.set_attribute("openinference.span.kind", "CHAIN")
            root.set_attribute("input.value", USER_MESSAGE)
            answer = run_gemini_two_turn_workflow(gemini_client, model, invoke_llm, invoke_tool)
            root.set_attribute("output.value", answer)

        provider.force_flush()
        spans = memory_exporter.get_finished_spans()
        llm_spans = [s for s in spans if (s.attributes or {}).get("openinference.span.kind") == "LLM"]
        print(f"[Phoenix] Exported {len(spans)} spans to {phoenix_url} | Answer: {answer}")
        if llm_spans:
            print("  Sample LLM attribute keys:", sorted((llm_spans[0].attributes or {}).keys()))
    finally:
        instrumentor.uninstrument()


def trace_langfuse(api_key: str, model: str) -> None:
    """Send live Gemini traces to local Langfuse via OTel observations."""
    from langfuse import Langfuse

    base_url = (
        os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or "http://localhost:3100"
    ).rstrip("/")
    httpx.get(f"{base_url}/api/public/health", timeout=5.0).raise_for_status()

    lf = Langfuse(base_url=base_url)
    if not lf.auth_check():
        raise RuntimeError(f"Langfuse auth_check() failed for {base_url}")

    gemini_client = genai.Client(api_key=api_key)

    def invoke_llm(step: str, contents: list[Any], cfg: types.GenerateContentConfig) -> GeminiTurnResult:
        input_payload = {
            "system_instruction": cfg.system_instruction,
            "contents": [c.model_dump(mode="json", exclude_none=True) for c in contents],
            "tools": [ORDER_TOOL_SCHEMA],
        }
        with lf.start_as_current_observation(
            as_type="generation",
            name=step,
            model=model,
            model_parameters=HYPERPARAMETERS,
            input=input_payload,
        ) as gen:
            resp = gemini_client.models.generate_content(model=model, contents=contents, config=cfg)
            usage = extract_usage_dict(resp)
            calls = extract_function_calls(resp)
            text = getattr(resp, "text", "") or ""
            gen.update(
                output={"text": text, "function_calls": calls},
                usage_details={
                    "input": usage.get("prompt_token_count", 0),
                    "output": usage.get("candidates_token_count", 0),
                    "total": usage.get("total_token_count", 0),
                },
            )
            return GeminiTurnResult(response=resp, usage=usage, function_calls=calls, text=text)

    def invoke_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        with lf.start_as_current_observation(as_type="tool", name=name, input=args) as tool_obs:
            res = lookup_order_status(args.get("order_id", ""))
            tool_obs.update(output=res)
            return res

    with lf.start_as_current_observation(
        as_type="span",
        name="day2-gemini-workflow",
        input={"user_message": USER_MESSAGE},
        metadata={"prompt_variables": PROMPT_VARIABLES},
    ) as root:
        answer = run_gemini_two_turn_workflow(gemini_client, model, invoke_llm, invoke_tool)
        root.update(output={"answer": answer})
        trace_id = lf.get_current_trace_id()

    lf.flush()
    lf.shutdown()
    print(f"[Langfuse] Sent live trace {trace_id} to {base_url} | Answer: {answer}")


def trace_langsmith(api_key: str, model: str) -> None:
    """Send live Gemini traces to LangSmith via wrap_gemini + @traceable."""
    from langsmith import Client, traceable
    from langsmith.wrappers import wrap_gemini

    ls_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    if not ls_key or ls_key == "lsv2_pt_your_langsmith_api_key_here":
        raise RuntimeError("LANGSMITH_API_KEY is not configured in .env")

    ls_client = Client()
    gemini_client = wrap_gemini(
        genai.Client(api_key=api_key),
        tracing_extra={"client": ls_client},
    )

    @traceable(name="lookup_order_status", run_type="tool", client=ls_client)
    def run_tool(order_id: str) -> dict[str, Any]:
        return lookup_order_status(order_id)

    def invoke_llm(_step: str, contents: list[Any], cfg: types.GenerateContentConfig) -> GeminiTurnResult:
        resp = gemini_client.models.generate_content(model=model, contents=contents, config=cfg)
        return GeminiTurnResult(
            response=resp,
            usage=extract_usage_dict(resp),
            function_calls=extract_function_calls(resp),
            text=getattr(resp, "text", "") or "",
        )

    def invoke_tool(_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return run_tool(args.get("order_id", ""))

    @traceable(name="day2-gemini-workflow", run_type="chain", client=ls_client)
    def workflow(user_message: str) -> str:
        return run_gemini_two_turn_workflow(gemini_client, model, invoke_llm, invoke_tool)

    answer = workflow(USER_MESSAGE)
    ls_client.flush()
    ls_client.close()
    print(f"[LangSmith] Sent live trace to {os.getenv('LANGSMITH_PROJECT', 'default')} | Answer: {answer}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live Day 2 Gemini traces across tracers.")
    parser.add_argument(
        "--tool",
        choices=["phoenix", "langfuse", "langsmith", "all"],
        default="all",
        help="Target observability platform.",
    )
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
    api_key = require_gemini_key()
    model = get_gemini_model()

    targets = ["phoenix", "langfuse", "langsmith"] if args.tool == "all" else [args.tool]
    runners = {
        "phoenix": trace_phoenix,
        "langfuse": trace_langfuse,
        "langsmith": trace_langsmith,
    }
    for target in targets:
        runners[target](api_key, model)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
