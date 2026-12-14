# Day 2 — Core Research & Feature Mapping: What Each Tool Shows vs. Hides

Draft comparison matrix based on inspecting the installed SDKs (`arize-phoenix==23.0.0` / `openinference-instrumentation-openai==0.1.80`, `langfuse==5.3.0`, `langsmith==0.16.12`) and capturing live default trace payloads via [day2_payload_inspector.py](../day2_payload_inspector.py) (raw samples in [captured_payloads.json](captured_payloads.json)).

---

## 1. High-Level "What Each Tool Shows vs. Hides" Matrix

| Dimension | Arize Phoenix (`openinference` OTel) | Langfuse (`langfuse` v5 OTel) | LangSmith (`langsmith` RunTree) |
|---|---|---|---|
| **Wire Format & Identity** | Standard OTLP spans (`trace_id`, `span_id`, `parent_span_id`, `openinference.span.kind`) with flattened dot-indexed attributes. | OTLP spans (`langfuse.observation.type`, `langfuse.internal.is_app_root`) carrying JSON-encoded observation fields. | `POST /runs/multipart` (`post.<id>`, `patch.<id>`, `.inputs`, `.outputs`, `.extra`, `.serialized`) with `dotted_order`, `trace_id`, `parent_run_id`, `run_type`. |
| **Prompt Variables & Templates** | **Hides by default.** Raw OpenAI instrumentation logs only rendered strings (`llm.input_messages.*` and `input.value`). Requires explicit `using_prompt_template(...)` to populate `llm.prompt_template.{template, variables, version}`. | **Hides by default.** Raw `langfuse.openai` logs only rendered messages in `langfuse.observation.input`. Requires linking a managed prompt (`langfuse_prompt=...`) to emit `langfuse.observation.prompt.{name, version}`. | **Hides template/variables on LLM runs; partial on `@traceable` chains.** `ChatOpenAI` `inputs.messages` contains rendered text only; parent `@traceable` chain `inputs` captures Python function arguments (which can preserve raw variables if passed explicitly). |
| **Model Hyperparameters** | **Shows** `llm.model_name` on span summary; **hides** `temperature`, `max_tokens`, `top_p`, `tool_choice` inside JSON string `llm.invocation_parameters` in the Attributes panel (`messages` & `tools` stripped). | **Shows** `langfuse.observation.model.name` and `langfuse.observation.model.parameters` in the Generation panel. **Quirk:** `langfuse.openai` fills unset params with defaults (`temperature=1`, `top_p=1`, `max_tokens=inf`). | **Shows** `ls_model_name` & `ls_temperature` via `extra.metadata`; **hides** other allowlisted params (`top_p`, `seed`, `reasoning_effort`, etc.) in `extra.metadata.ls_invocation_params` on the Metadata tab. Raw kwargs also remain in `inputs`. |
| **Tool Schemas (`tools=[...]`)** | **Captured separately, hidden in main chat bubble.** Extracted out of `llm.invocation_parameters` into `llm.tools.{i}.tool.json_schema` (and `input.value`), viewable in the Attributes panel. | **Embedded in `input` JSON.** When `tools` are passed, `_extract_chat_prompt` changes `langfuse.observation.input` from `[messages]` to `{"tools": [...], "messages": [...]}`. | **Embedded in `inputs.tools` on every LLM turn** (repeated across turns); collapsed inside raw `Inputs` JSON rather than a dedicated Tools tab. |
| **Tool Calls & Tool Spans** | **Shows prominently.** Assistant tool calls map to `llm.output_messages.0.message.tool_calls.{j}.tool_call.*`, tool responses to `llm.input_messages.{i}.message.tool_call_id`, and child execution to `openinference.span.kind="TOOL"`. | **Shows prominently.** Captured in `langfuse.observation.output.tool_calls` and child observations with `langfuse.observation.type="tool"`. | **Shows prominently.** Captured in `outputs.choices[0].message.tool_calls` and child runs with `run_type="tool"`. |
| **Token Usage & Breakdown** | **Shows** flattened OTel ints: `llm.token_count.{prompt, completion, total}`, `prompt_details.cache_read`, `completion_details.reasoning`. | **Shows** JSON map in `langfuse.observation.usage_details` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`). | **Shows** normalized `outputs.usage_metadata` (and duplicated in `extra.metadata.usage_metadata`): `input_tokens`, `output_tokens`, `total_tokens`, `input_token_details.cache_read`, `output_token_details.reasoning`. Raw `outputs.usage` is popped. |
| **Cost** | **Hidden in default SDK payload** unless `llm.cost.*` is emitted; computed server-side in Phoenix UI when model pricing matches. | **Hidden in default SDK payload** unless `langfuse.observation.cost_details` is supplied; computed server-side by Langfuse model definitions. | **Hidden in SDK payload** (`usage_metadata` only); computed server-side by LangSmith pricing tables from `ls_model_name`. |
| **Span-Level Latency** | **Shows** OTel `start_time_ns` / `end_time_ns` per span in waterfall view; non-streaming TTFT is not separated. | **Shows** OTel `start_time_ns` / `end_time_ns` plus `langfuse.observation.completion_start_time` (TTFT when streaming). | **Shows** ISO-8601 `start_time` / `end_time` per run (`post` + `patch` two-phase updates) in waterfall view; background queue latency is hidden from span duration. |

---

## 2. Exact Field Mapping Across Captured Default Payloads

The table below maps the exact JSON/attribute paths observed in [captured_payloads.json](captured_payloads.json) for the shared 2-turn tool-calling scenario (`model="gpt-4o-mini"`, `temperature=0.2`, `max_tokens=256`, `top_p=0.9`, `tools=[lookup_order_status]`, `prompt_tokens=142`, `cached_tokens=32`, `completion_tokens=24`, `reasoning_tokens=8`):

| Concept | Arize Phoenix Span Attribute Path | Langfuse Span Attribute Path | LangSmith Run JSON Path |
|---|---|---|---|
| **Span / Run Kind** | `attributes["openinference.span.kind"]` (`"CHAIN"`, `"LLM"`, `"TOOL"`) | `attributes["langfuse.observation.type"]` (`"span"`, `"generation"`, `"tool"`) | `run_type` (`"chain"`, `"llm"`, `"tool"`) |
| **System / User Prompt (Rendered)** | `attributes["llm.input_messages.0.message.content"]`, `attributes["llm.input_messages.1.message.content"]` (plus raw `attributes["input.value"]`) | `attributes["langfuse.observation.input"]["messages"][0..1]["content"]` | `inputs["messages"][0..1]["content"]` |
| **Prompt Template & Variables (Default)** | *Absent* (only opt-in `llm.prompt_template.*` via `using_prompt_template`) | *Absent* (only opt-in `langfuse.observation.prompt.{name, version}` via `langfuse_prompt`) | *Absent on LLM run* (parent `@traceable` captures function args in `inputs`) |
| **Model Name** | `attributes["llm.model_name"]` | `attributes["langfuse.observation.model.name"]` | `inputs["model"]` and `extra["metadata"]["ls_model_name"]` |
| **`temperature` / `max_tokens` / `top_p`** | `attributes["llm.invocation_parameters"]` (`{"model": ..., "max_tokens": 256, "temperature": 0.2, "tool_choice": "auto", "top_p": 0.9}`) | `attributes["langfuse.observation.model.parameters"]` (`{"temperature": 0.2, "max_tokens": 256, "top_p": 0.9, "frequency_penalty": 0, "presence_penalty": 0}`) | `extra["metadata"]["ls_temperature"]`, `extra["metadata"]["ls_max_tokens"]`, `extra["metadata"]["ls_invocation_params"]["top_p"]` (plus raw `inputs`) |
| **Tool Schemas** | `attributes["llm.tools.0.tool.json_schema"]` (and `attributes["input.value"]["tools"]`) | `attributes["langfuse.observation.input"]["tools"]` | `inputs["tools"]` |
| **Assistant Tool Call** | `attributes["llm.output_messages.0.message.tool_calls.0.tool_call.{id, function.name, function.arguments}"]` | `attributes["langfuse.observation.output"]["tool_calls"][0]` | `outputs["choices"][0]["message"]["tool_calls"][0]` |
| **Tool Result Message (Turn 2)** | `attributes["llm.input_messages.3.message.{role, tool_call_id, content}"]` | `attributes["langfuse.observation.input"]["messages"][3]` | `inputs["messages"][3]` |
| **Token Usage** | `attributes["llm.token_count.{prompt, completion, total}"]`, `prompt_details.cache_read`, `completion_details.reasoning` | `attributes["langfuse.observation.usage_details"]` | `outputs["usage_metadata"]` and `extra["metadata"]["usage_metadata"]` |
| **Span Timing / Latency** | `start_time_ns`, `end_time_ns` (OTel nanoseconds) | `start_time_ns`, `end_time_ns` (+ `completion_start_time` on stream) | `start_time`, `end_time` (ISO-8601 UTC) + `dotted_order` |

---

## 3. Key Prompt-Debugging Gotchas Found in SDK Source Inspection

1. **None of the three tools capture prompt template variables automatically from Python string formatting (`.format()` / f-strings).**
   - Default auto-instrumentation only sees the final rendered `messages` array sent over HTTP. To debug template vs. variable regressions, you must explicitly use `using_prompt_template(...)` (Phoenix), `langfuse_prompt=...` (Langfuse), or LangChain/Hub prompts / `@traceable` inputs (LangSmith).
2. **Langfuse synthesizes default hyperparameters when omitted.**
   - In `langfuse/openai.py` (`_get_langfuse_data_from_kwargs`), leaving `temperature`, `max_tokens`, or `top_p` unset records `temperature: 1`, `max_tokens: Infinity`, `top_p: 1`, `frequency_penalty: 0`, `presence_penalty: 0` in `langfuse.observation.model.parameters`, which can mask whether a caller relied on provider defaults vs. explicit values.
3. **LangSmith filters `ls_invocation_params` through a strict allowlist.**
   - In `langsmith/wrappers/_openai.py` (`_infer_invocation_params`), `tool_choice` is not in `allowed_invocation_keys`, so `tool_choice="auto"` appears in `inputs` (and Phoenix's `llm.invocation_parameters`), but is omitted from `extra.metadata.ls_invocation_params` (and from Langfuse's `model_parameters`).
4. **LangSmith pops raw `usage` from `outputs` and normalizes it.**
   - `_process_chat_completion` removes `usage` and writes `usage_metadata` (`input_tokens`, `output_tokens`, `input_token_details.cache_read`, `output_token_details.reasoning`), duplicating it into `extra.metadata.usage_metadata`.
5. **Tool schemas bloat payloads on multi-turn tool loops.**
   - Every tool-calling turn re-transmits the full `tools` JSON schema inside `llm.tools.*` / `input.value` (Phoenix), `langfuse.observation.input.tools` (Langfuse), and `inputs.tools` (LangSmith).
