"""Day 4: Simulate & debug a failure mode on the 5-step Gemini agent.

Runs a Before (broken) trace and an After (fixed) trace, prints both span
waterfalls, and isolates the exact offending span and root-cause attributes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

from agent import AgentRunOutput, run_five_step_agent


def _span_duration_ms(span: Any) -> float:
    if span.start_time is None or span.end_time is None:
        return 0.0
    return round((span.end_time - span.start_time) / 1_000_000, 2)


def _build_depth_map(spans: list[Any]) -> dict[int, int]:
    parent_by_id = {
        s.context.span_id: (s.parent.span_id if s.parent else None)
        for s in spans
    }
    depths: dict[int, int] = {}

    def get_depth(span_id: int) -> int:
        if span_id in depths:
            return depths[span_id]
        pid = parent_by_id.get(span_id)
        depth = 0 if (pid is None or pid not in parent_by_id) else get_depth(pid) + 1
        depths[span_id] = depth
        return depth

    for sid in parent_by_id:
        get_depth(sid)
    return depths


def print_waterfall(label: str, result: AgentRunOutput) -> None:
    """Print an ordered trace waterfall with key OpenInference debugging fields."""
    print(f"\n{label}")
    print("=" * 72)
    ordered = sorted(result.spans, key=lambda s: s.start_time or 0)
    depths = _build_depth_map(ordered)

    for span in ordered:
        attrs = dict(span.attributes or {})
        kind = attrs.get("openinference.span.kind", "SPAN")
        dur = _span_duration_ms(span)
        indent = "  " * depths.get(span.context.span_id, 0)
        extras: list[str] = []

        if kind == "LLM":
            if finish := attrs.get("llm.finish_reason"):
                extras.append(f"finish_reason={finish}")
            if inv_raw := attrs.get("llm.invocation_parameters"):
                try:
                    inv = json.loads(inv_raw) if isinstance(inv_raw, str) else inv_raw
                    if "max_output_tokens" in inv:
                        extras.append(f"max_output_tokens={inv['max_output_tokens']}")
                except Exception:
                    pass
            if tool_name := attrs.get("llm.output_messages.0.message.tool_calls.0.tool_call.function.name"):
                extras.append(f"tool_call={tool_name}")
        elif kind == "TOOL":
            extras.append(f"tool={attrs.get('tool.name')}")
            extras.append(f"output={attrs.get('output.value')}")

        extra_str = f" | {' | '.join(extras)}" if extras else ""
        print(f"{indent}- {span.name} [{kind}] ({dur} ms){extra_str}")

    print(f"Selected Tool : {result.selected_tool}({result.tool_args})")
    print(f"Final Answer  : {result.answer}")


def isolate_root_cause(broken: AgentRunOutput, fixed: AgentRunOutput, bug: str) -> None:
    """Compare broken vs. fixed spans and highlight the isolated root-cause span."""
    print("\nRoot-Cause Isolation Summary")
    print("=" * 72)

    if bug == "ambiguous-tool":
        print(
            "Bad Span      : step_3_tool_selection_llm -> GenerateContent [LLM]\n"
            "Symptom Span  : step_4_tool_execution [TOOL]\n"
            f"Before        : Selected `{broken.selected_tool}` -> {broken.tool_result}\n"
            f"After         : Selected `{fixed.selected_tool}` -> {fixed.tool_result}\n"
            "Root Cause    : Overlapping tool descriptions in `llm.tools.*.tool.json_schema` "
            "steered Gemini to pick `issue_shipping_credit` instead of `lookup_order_status`."
        )
    elif bug == "low-max-tokens":
        bad_llm = next(
            (
                s
                for s in reversed(sorted(broken.spans, key=lambda sp: sp.start_time or 0))
                if (s.attributes or {}).get("openinference.span.kind") == "LLM"
            ),
            None,
        )
        finish_reason = (bad_llm.attributes or {}).get("llm.finish_reason") if bad_llm else None
        print(
            "Bad Span      : step_5_final_synthesis_llm -> GenerateContent [LLM]\n"
            f"Before        : finish_reason={finish_reason}, answer={broken.answer!r}\n"
            f"After         : answer={fixed.answer!r}\n"
            "Root Cause    : `llm.invocation_parameters.max_output_tokens=12` truncated "
            "the synthesis completion prematurely."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Day 4 before-and-after failure debugging.")
    parser.add_argument(
        "--bug",
        choices=["ambiguous-tool", "low-max-tokens"],
        default="ambiguous-tool",
        help="Failure mode to inject in Step 3/4 or Step 5.",
    )
    parser.add_argument(
        "--query",
        default="Where is order ORD-1042 and when will it arrive?",
        help="Customer support question to test.",
    )
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="Skip OTLP export to Arize Phoenix (capture spans in memory only).",
    )
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

    broken = run_five_step_agent(
        args.query,
        project_name="prompt-debugging-day4",
        export_live=not args.no_live,
        bug=args.bug,
    )
    fixed = run_five_step_agent(
        args.query,
        project_name="prompt-debugging-day4",
        export_live=not args.no_live,
        bug="none",
    )

    print_waterfall(f"BEFORE (bug={args.bug})", broken)
    print_waterfall("AFTER (bug=none / fixed)", fixed)
    isolate_root_cause(broken, fixed, args.bug)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
