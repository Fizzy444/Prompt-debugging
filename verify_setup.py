"""Day 1 setup verification for Arize Phoenix, Langfuse, and LangSmith."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
import httpx


PLACEHOLDER_LANGSMITH_KEY = "lsv2_pt_your_langsmith_api_key_here"


def check_phoenix(send_trace: bool = False) -> tuple[bool, str]:
    """Verify Arize Phoenix UI is reachable and optionally emit a smoke-test span."""
    endpoint = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006").rstrip("/")
    try:
        resp = httpx.get(endpoint, timeout=5.0, follow_redirects=True)
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code} from {endpoint}"
    except Exception as exc:
        return False, f"Unreachable at {endpoint} ({exc})"

    if send_trace:
        from phoenix.otel import register

        tracer_provider = register(
            endpoint=f"{endpoint}/v1/traces",
            protocol="http/protobuf",
            project_name=os.getenv("PHOENIX_PROJECT_NAME", "prompt-debugging-day1"),
            verbose=False,
        )
        tracer = tracer_provider.get_tracer("day1.setup.verify")
        with tracer.start_as_current_span("day1-phoenix-smoke-test") as span:
            span.set_attribute("setup.day", 1)
            span.set_attribute("setup.tool", "arize-phoenix")
        tracer_provider.force_flush()
        return True, f"UI reachable at {endpoint} + smoke-test span sent"

    return True, f"UI reachable at {endpoint}"


def check_langfuse(send_trace: bool = False) -> tuple[bool, str]:
    """Verify local Langfuse UI/API health and SDK authentication."""
    base_url = (
        os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or "http://localhost:3000"
    ).rstrip("/")
    health_url = f"{base_url}/api/public/health"

    try:
        resp = httpx.get(health_url, timeout=5.0)
        if resp.status_code >= 400:
            return False, f"Health check returned HTTP {resp.status_code} at {health_url}"
    except Exception as exc:
        return False, f"Unreachable at {health_url} ({exc})"

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")
    if not public_key.startswith("pk-lf-") or not secret_key.startswith("sk-lf-"):
        return False, f"UI healthy at {base_url}, but LANGFUSE_PUBLIC_KEY/SECRET_KEY look invalid"

    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
        )
        ok = client.auth_check()
        if not ok:
            return False, f"Health OK at {base_url}, but auth_check() returned False"
        if send_trace:
            with client.start_as_current_observation(
                as_type="span",
                name="day1-langfuse-smoke-test",
                input={"day": 1, "tool": "langfuse"},
            ) as span:
                span.update(output={"status": "ok"})
            client.flush()
            client.shutdown()
            return True, f"UI & auth OK at {base_url} + smoke-test trace sent"
        client.shutdown()
        return True, f"UI & auth OK at {base_url}"
    except Exception as exc:
        return False, f"Health OK at {base_url}, but SDK auth failed ({exc})"


def check_langsmith(send_trace: bool = False) -> tuple[str, str]:
    """Verify LangSmith API key configuration and connectivity."""
    api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/")

    if not api_key or api_key == PLACEHOLDER_LANGSMITH_KEY:
        return (
            "PENDING",
            "Placeholder key in .env. Sign up at https://smith.langchain.com and set LANGSMITH_API_KEY.",
        )

    try:
        from langsmith import Client

        client = Client(api_url=endpoint, api_key=api_key)
        # Lightweight authenticated call
        list(client.list_projects(limit=1))
        if send_trace:
            client.create_run(
                name="day1-langsmith-smoke-test",
                run_type="chain",
                inputs={"day": 1, "tool": "langsmith"},
                outputs={"status": "ok"},
                project_name=os.getenv("LANGSMITH_PROJECT", "prompt-debugging-day1"),
            )
            return "OK", f"Authenticated at {endpoint} + smoke-test run sent"
        return "OK", f"Authenticated at {endpoint}"
    except Exception as exc:
        return "FAIL", f"Authentication failed at {endpoint} ({exc})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Day 1 LLM tracing setup.")
    parser.add_argument(
        "--send-traces",
        action="store_true",
        help="Send a smoke-test trace/span to each configured platform.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero unless all 3 platforms (including LangSmith) are OK.",
    )
    args = parser.parse_args()

    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path, override=False)

    phoenix_ok, phoenix_msg = check_phoenix(send_trace=args.send_traces)
    langfuse_ok, langfuse_msg = check_langfuse(send_trace=args.send_traces)
    langsmith_status, langsmith_msg = check_langsmith(send_trace=args.send_traces)

    print("Day 1 Tooling & Environment Verification")
    print("=" * 42)
    print(f"[{'OK' if phoenix_ok else 'FAIL':7}] Arize Phoenix : {phoenix_msg}")
    print(f"[{'OK' if langfuse_ok else 'FAIL':7}] Langfuse      : {langfuse_msg}")
    print(f"[{langsmith_status:7}] LangSmith     : {langsmith_msg}")

    local_ok = phoenix_ok and langfuse_ok
    if args.strict:
        return 0 if (local_ok and langsmith_status == "OK") else 1
    return 0 if local_ok else 1


if __name__ == "__main__":
    sys.exit(main())
