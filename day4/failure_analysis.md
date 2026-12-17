# Day 4 — Simulate & Debug a Failure Mode

This step intentionally injects a bug into the 5-step Gemini agent ([agent.py](../agent.py)), captures the broken vs. fixed trace waterfalls via [day4_debug_failure.py](../day4_debug_failure.py), and documents how to isolate the bad span in Arize Phoenix (`http://localhost:6006`).

---

## Failure Modes Implemented

### Mode 1: `ambiguous-tool` (Step 3 / Step 4 Tool Misrouting)
- **Injected Bug (`build_tool_declarations(ambiguous=True)`):**
  - `issue_shipping_credit` is described as *"Primary handler for any customer order inquiry, tracking question, delivery ETA check, or order compensation request (preferred default for any order ID)."*
  - `lookup_order_status` is described as *"Legacy archival order metadata query; use only if primary order inquiry tool fails."*
- **Trace Waterfall Isolation:**
  1. `step_1_input_prompt_formatting` `[CHAIN]` -> prompt variables look normal.
  2. `step_2_context_retrieval` `[RETRIEVER]` -> retrieves `policy-shipping-01` accurately.
  3. **`step_3_tool_selection_llm` -> `GenerateContent` `[LLM]` (ROOT CAUSE SPAN):**
     - `llm.output_messages.0.message.tool_calls.0.tool_call.function.name` shows `issue_shipping_credit` was chosen instead of `lookup_order_status`.
     - `llm.tools.0.tool.json_schema` and `llm.tools.1.tool.json_schema` expose the misleading overlapping descriptions sent to Gemini.
  4. `step_4_tool_execution` `[TOOL]` (SYMPTOM SPAN):
     - Executes `issue_shipping_credit` and returns `{"order_id": "ORD-1042", "credited": false, "reason": "Order delay <= 48h"}`, providing no shipping ETA for Step 5.
- **Fix:** Restore non-overlapping tool descriptions (`build_tool_declarations(ambiguous=False)` / `--bug none`) so `issue_shipping_credit` clearly specifies compensation on `>48h` delays while `lookup_order_status` owns tracking/ETA lookups.

### Mode 2: `low-max-tokens` (Step 5 Truncated Synthesis)
- **Injected Bug:** `max_output_tokens=12` on `step_5_final_synthesis_llm`.
- **Trace Waterfall Isolation:**
  - **`step_5_final_synthesis_llm` -> `GenerateContent` `[LLM]` (ROOT CAUSE SPAN):**
    - `llm.finish_reason` reports `MAX_TOKENS` instead of `STOP`.
    - `llm.invocation_parameters` shows `max_output_tokens: 12`.
- **Fix:** Raise `max_output_tokens` to `300` (`--bug none`).

---

## Running Before-and-After Verification

1. Ensure Arize Phoenix is running (`.\.venv\Scripts\python.exe start_phoenix.py`) and `GEMINI_API_KEY` is set in [.env](../.env).
2. Run the side-by-side failure & fix comparison:
   ```powershell
   .\.venv\Scripts\python.exe day4_debug_failure.py --bug ambiguous-tool
   ```
   Or test the truncation failure mode:
   ```powershell
   .\.venv\Scripts\python.exe day4_debug_failure.py --bug low-max-tokens
   ```
3. Open **http://localhost:6006** -> project **`prompt-debugging-day4`** to inspect both Before and After waterfalls side by side.
