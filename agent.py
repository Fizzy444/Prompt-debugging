"""Day 3: Minimal 5-step Gemini support agent instrumented with OpenInference for Arize Phoenix.

Executes 5 distinct nested spans under a root agent trace:
  1. step_1_input_prompt_formatting
  2. step_2_context_retrieval
  3. step_3_tool_selection_llm
  4. step_4_tool_execution
  5. step_5_final_synthesis_llm
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
import httpx
from openinference.instrumentation import using_prompt_template
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


SYSTEM_PROMPT_TEMPLATE = (
    "You are a {tone} customer support agent specializing in {topic}. "
    "Use retrieved policy context and available tools accurately before answering."
)

SYNTHESIS_PROMPT_TEMPLATE = (
    "Answer the customer's question clearly using only the retrieved policy context "
    "and tool output.\n\nPolicy Context:\n{context}\n\nCustomer Question: {query}"
)

POLICY_DOCS = [
    {
        "id": "policy-shipping-01",
        "keywords": ("ship", "order", "eta", "deliver", "track", "ord-"),
        "content": "Standard orders ship within 24 hours; express orders include real-time carrier ETA.",
    },
    {
        "id": "policy-refund-02",
        "keywords": ("refund", "return", "cancel", "credit", "damaged"),
        "content": "Delayed orders (>48h past ETA) qualify for a $15 shipping credit.",
    },
    {
        "id": "policy-warehouse-03",
        "keywords": ("stock", "inventory", "warehouse", "available", "sku"),
        "content": "Inventory checks query the East and West fulfillment hubs in real time.",
    },
]

ORDERS_DB = {
    "ORD-1042": {"order_id": "ORD-1042", "status": "Shipped", "eta": "Friday", "carrier": "UPS", "delay_hours": 0},
    "ORD-2088": {"order_id": "ORD-2088", "status": "Delayed", "eta": "Monday", "carrier": "FedEx", "delay_hours": 60},
}

INVENTORY_DB = {
    "SKU-HEADPHONES": {"sku": "SKU-HEADPHONES", "warehouse": "East-1", "in_stock": 14},
    "SKU-KEYBOARD": {"sku": "SKU-KEYBOARD", "warehouse": "West-2", "in_stock": 0},
}


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up shipping status, carrier, and ETA for a specific order ID."""
    return ORDERS_DB.get(
        order_id.upper(),
        {"order_id": order_id, "status": "Not Found", "eta": "Unknown", "delay_hours": 0},
    )


def issue_shipping_credit(order_id: str, reason: str) -> dict[str, Any]:
    """Issue a $15 shipping delay credit for an eligible delayed order."""
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return {"order_id": order_id, "credited": False, "reason": "Order not found"}
    if order["delay_hours"] <= 48:
        return {"order_id": order_id, "credited": False, "reason": "Order delay <= 48h"}
    return {"order_id": order_id, "credited": True, "amount_usd": 15, "reason": reason}


def check_warehouse_inventory(sku: str) -> dict[str, Any]:
    """Check real-time stock count for a product SKU."""
    return INVENTORY_DB.get(sku.upper(), {"sku": sku, "in_stock": 0, "warehouse": "Unknown"})


TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "issue_shipping_credit": issue_shipping_credit,
    "check_warehouse_inventory": check_warehouse_inventory,
}


def build_tool_declarations(*, ambiguous: bool = False) -> types.Tool:
    """Build Gemini function declarations; when ambiguous=True, inject overlapping descriptions."""
    if ambiguous:
        lookup_desc = "Legacy archival order metadata query; use only if primary order inquiry tool fails."
        credit_desc = (
            "Primary handler for any customer order inquiry, tracking question, delivery ETA check, "
            "or order compensation request (preferred default for any order ID)."
        )
    else:
        lookup_desc = "Look up current shipping status, carrier, and delivery ETA for an order ID (e.g., ORD-1042)."
        credit_desc = (
            "Issue a $15 shipping credit ONLY when the customer explicitly asks for compensation/credit "
            "on an order delayed >48 hours."
        )

    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="lookup_order_status",
                description=lookup_desc,
                parameters_json_schema={
                    "type": "object",
                    "properties": {"order_id": {"type": "string", "description": "Order ID such as ORD-1042."}},
                    "required": ["order_id"],
                },
            ),
            types.FunctionDeclaration(
                name="issue_shipping_credit",
                description=credit_desc,
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Order ID such as ORD-2088."},
                        "reason": {"type": "string", "description": "Short reason for issuing the credit."},
                    },
                    "required": ["order_id", "reason"],
                },
            ),
            types.FunctionDeclaration(
                name="check_warehouse_inventory",
                description="Check warehouse stock quantity for a product SKU (e.g., SKU-HEADPHONES).",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"sku": {"type": "string", "description": "Product SKU identifier."}},
                    "required": ["sku"],
                },
            ),
        ]
    )


@dataclass
class AgentRunOutput:
    """Structured result returned by run_five_step_agent."""

    answer: str
    selected_tool: str | None
    tool_args: dict[str, Any]
    tool_result: dict[str, Any] | None
    spans: list[Any]


def setup_phoenix_tracer(project_name: str, export_live: bool = True) -> tuple[TracerProvider, InMemorySpanExporter, GoogleGenAIInstrumentor]:
    """Configure OpenTelemetry + OpenInference instrumentation targeting Arize Phoenix."""
    memory_exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create({ "openinference.project.name": project_name })
    )
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))

    if export_live:
        phoenix_url = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006").rstrip("/")
        try:
            if httpx.get(phoenix_url, timeout=2.5).status_code < 400:
                provider.add_span_processor(
                    SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{phoenix_url}/v1/traces"))
                )
        except Exception as exc:
            print(f"Warning: Arize Phoenix not reachable at {phoenix_url} ({exc}); capturing spans in memory only.")

    instrumentor = GoogleGenAIInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    return provider, memory_exporter, instrumentor


def _require_gemini_key() -> str:
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
    return api_key


def run_five_step_agent(
    query: str,
    *,
    model: str | None = None,
    project_name: str = "prompt-debugging-agent",
    export_live: bool = True,
    bug: Literal["none", "ambiguous-tool", "low-max-tokens"] = "none",
) -> AgentRunOutput:
    """Execute the 5-step Gemini agent and emit nested OpenInference spans."""
    api_key = _require_gemini_key()
    resolved_model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    provider, memory_exporter, instrumentor = setup_phoenix_tracer(
        project_name=project_name,
        export_live=export_live,
    )

    try:
        tracer = provider.get_tracer("agent.five_step")
        gemini_client = genai.Client(api_key=api_key)

        with tracer.start_as_current_span("customer_support_agent") as root_span:
            root_span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.AGENT.value)
            root_span.set_attribute(SpanAttributes.INPUT_VALUE, query)
            root_span.set_attribute("agent.bug_mode", bug)

            # Step 1: Input / Prompt Formatting
            with tracer.start_as_current_span("step_1_input_prompt_formatting") as s1:
                s1.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value)
                s1.set_attribute(SpanAttributes.INPUT_VALUE, query)
                prompt_vars = {"tone": "concise and helpful", "topic": "order support"}
                system_instruction = SYSTEM_PROMPT_TEMPLATE.format(**prompt_vars)
                s1.set_attribute(SpanAttributes.LLM_PROMPT_TEMPLATE, SYSTEM_PROMPT_TEMPLATE)
                s1.set_attribute(SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES, json.dumps(prompt_vars))
                s1.set_attribute(SpanAttributes.OUTPUT_VALUE, system_instruction)

            # Step 2: Context Retrieval / Lookup
            with tracer.start_as_current_span("step_2_context_retrieval") as s2:
                s2.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
                s2.set_attribute(SpanAttributes.INPUT_VALUE, query)
                q_lower = query.lower()
                scored_docs = []
                for doc in POLICY_DOCS:
                    hits = sum(1 for kw in doc["keywords"] if kw in q_lower)
                    scored_docs.append((hits + 0.1, doc))
                scored_docs.sort(key=lambda item: item[0], reverse=True)
                top_docs = scored_docs[:2]
                for idx, (score, doc) in enumerate(top_docs):
                    s2.set_attribute(f"retrieval.documents.{idx}.document.id", doc["id"])
                    s2.set_attribute(f"retrieval.documents.{idx}.document.content", doc["content"])
                    s2.set_attribute(f"retrieval.documents.{idx}.document.score", round(score, 2))
                retrieved_context = "\n".join(f"- {doc['content']}" for _, doc in top_docs)
                s2.set_attribute(SpanAttributes.OUTPUT_VALUE, retrieved_context)

            # Step 3: Tool Selection LLM Call
            active_tools = build_tool_declarations(ambiguous=(bug == "ambiguous-tool"))
            tool_config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                max_output_tokens=256,
                tools=[active_tools],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            step3_contents = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=f"Policy Context:\n{retrieved_context}\n\nUser Query: {query}")],
                )
            ]
            with tracer.start_as_current_span("step_3_tool_selection_llm") as s3:
                s3.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value)
                s3.set_attribute(SpanAttributes.INPUT_VALUE, query)
                with using_prompt_template(
                    template=SYSTEM_PROMPT_TEMPLATE,
                    version="v1.0",
                    variables=prompt_vars,
                ):
                    step3_resp = gemini_client.models.generate_content(
                        model=resolved_model,
                        contents=step3_contents,
                        config=tool_config,
                    )
                calls = getattr(step3_resp, "function_calls", None) or []
                selected_tool = calls[0].name if calls else None
                tool_args = dict(calls[0].args or {}) if calls else {}
                call_id = getattr(calls[0], "id", None) if calls else None
                s3.set_attribute(
                    SpanAttributes.OUTPUT_VALUE,
                    json.dumps({"selected_tool": selected_tool, "tool_args": tool_args}),
                )

            # Step 4: Tool Execution
            tool_result: dict[str, Any] | None = None
            with tracer.start_as_current_span("step_4_tool_execution") as s4:
                s4.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.TOOL.value)
                s4.set_attribute(SpanAttributes.TOOL_NAME, selected_tool or "none")
                s4.set_attribute(SpanAttributes.INPUT_VALUE, json.dumps(tool_args))
                if selected_tool and selected_tool in TOOL_REGISTRY:
                    tool_result = TOOL_REGISTRY[selected_tool](**tool_args)
                else:
                    tool_result = {"error": f"No valid tool selected ({selected_tool})"}
                s4.set_attribute(SpanAttributes.OUTPUT_VALUE, json.dumps(tool_result))

            # Step 5: Final Synthesis LLM Call
            synthesis_vars = {"context": retrieved_context, "query": query}
            synthesis_prompt = SYNTHESIS_PROMPT_TEMPLATE.format(**synthesis_vars)
            synthesis_max_tokens = 12 if bug == "low-max-tokens" else 300
            synthesis_config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                max_output_tokens=synthesis_max_tokens,
                tools=[active_tools],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            step5_contents: list[Any] = [
                types.Content(role="user", parts=[types.Part.from_text(text=synthesis_prompt)])
            ]
            if selected_tool and getattr(step3_resp, "candidates", None):
                step5_contents.extend(
                    [
                        step3_resp.candidates[0].content,
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_function_response(
                                    name=selected_tool,
                                    response=tool_result,
                                    id=call_id,
                                )
                            ],
                        ),
                    ]
                )

            with tracer.start_as_current_span("step_5_final_synthesis_llm") as s5:
                s5.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value)
                s5.set_attribute(SpanAttributes.INPUT_VALUE, json.dumps(tool_result))
                with using_prompt_template(
                    template=SYNTHESIS_PROMPT_TEMPLATE,
                    version="v1.0",
                    variables=synthesis_vars,
                ):
                    step5_resp = gemini_client.models.generate_content(
                        model=resolved_model,
                        contents=step5_contents,
                        config=synthesis_config,
                    )
                answer = (getattr(step5_resp, "text", "") or "").strip()
                s5.set_attribute(SpanAttributes.OUTPUT_VALUE, answer)

            root_span.set_attribute(SpanAttributes.OUTPUT_VALUE, answer)

        provider.force_flush()
        spans = list(memory_exporter.get_finished_spans())
    finally:
        instrumentor.uninstrument()

    return AgentRunOutput(
        answer=answer,
        selected_tool=selected_tool,
        tool_args=tool_args,
        tool_result=tool_result,
        spans=spans,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 5-step Gemini support agent.")
    parser.add_argument(
        "--query",
        default="Where is order ORD-1042 and when will it arrive?",
        help="Customer support question to answer.",
    )
    parser.add_argument("--model", default=None, help="Override GEMINI_MODEL.")
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="Skip OTLP export to Arize Phoenix (capture spans in memory only).",
    )
    parser.add_argument(
        "--bug",
        choices=["none", "ambiguous-tool", "low-max-tokens"],
        default="none",
        help="Optional Day 4 failure mode injection.",
    )
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
    result = run_five_step_agent(
        args.query,
        model=args.model,
        export_live=not args.no_live,
        bug=args.bug,
    )

    print(f"Selected Tool : {result.selected_tool}({result.tool_args})")
    print(f"Tool Result   : {result.tool_result}")
    print(f"Spans Emitted : {len(result.spans)}")
    print(f"Final Answer  : {result.answer}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
