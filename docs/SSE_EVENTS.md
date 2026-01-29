# Custom SSE Events

This project streams Server-Sent Events (SSE) where each SSE frame is a JSON object encoded as:

```text
data: {"type": "...", ...}

```

Unless stated otherwise, events may include:

- `transient`: `true | false`
  - When `true`, the event is intended for UI progress/telemetry and does not represent a persisted chat message.

## Event table

| `type` | When emitted | Payload fields | Notes |
| --- | --- | --- | --- |
| `data-graph-status` | Node lifecycle + graph lifecycle | `data.node`, `data.phase`, optional `data.route`, optional `data.status` | `phase` is typically `start`/`end`. `status` is used on some `end` events: `ok`/`skipped`/`error`. |
| `data-node-result` | After a node produces a result or skip/error detail | `data.node` plus node-specific fields | Used for higher-level observability beyond lifecycle. |
| `text-delta` | While the agent is streaming tokens | `id`, `delta` | Token stream deltas for the assistant output. |
| `final` | After graph completes | `text` | Ensures a final message exists even if token streaming is disabled. |
| `error` | If the request errors | `error` | Emitted by the FastAPI server wrapper. |
| `data-retrieval-round` | At start of each retrieval round in Build Context | `data.round`, `data.query` | Round index is 1-based. |
| `data-retrieval-overviews` | After overview-first retrieval (summary-first) | `data.query`, `data.limit`, `data.documents[]` | `documents[]` includes `document_id`, `document_name`, `score`, `summary` preview. |
| `data-retrieval-params` | Before calling KB search in each Build Context round | `data.round`, `data.top_n_parents`, `data.top_k_chunks_per_parent`, `data.ai_context_budget` | Shows parameter-tuning behavior per round. |
| `data-retrieval-plan` | After the LLM next-step planner runs | `data.round`, `data.action`, `data.next_query`, `data.focus_topics`, `data.deepen`, `data.fetch_portions` | Planner proposes next query + whether to deepen/portion-fetch. |
| `data-retrieval-coverage` | After the coverage-based sufficiency judge runs | `data.round`, `data.is_sufficient`, `data.missing_topics`, `data.next_query`, `data.coverage[]` | `coverage[]` includes `topic`, `covered`, `evidence`. |
| `data-retrieval-verdict` | After the sufficiency planner decides | `data.round`, `data.is_sufficient`, `data.next_query`, optional `data.stop_reason` | `stop_reason` is included for the max-rounds terminal verdict. |
| `data-retrieval-focus` | Before deepening around top docs | `data.docs[]`, `data.query` | `docs[]` contains `document_id` and `document_name`. |
| `data-retrieval-deepen` | After deepening a specific doc | `data.document`, `data.document_id`, `data.added_chunks` | Chunks may include additional adjacent expansion. |
| `data-retrieval-portion` | After fetching a targeted excerpt from a doc | `data.document`, `data.document_id`, `data.portion_spec`, `data.token_count` | Portion spec is typically `percentage:X-Y` derived from within-doc hit position. |

## Node-result payloads

### `data-node-result` — `Input Safeguard`

Common fields:

- `data.node`: `"Input Safeguard"`
- `data.blocked`: `bool`
- `data.action`: string-like (guard action)
- `data.reason`: string
- `data.state_after`: snapshot

### `data-node-result` — `Decide RAG`

Common fields:

- `data.node`: `"Decide RAG"`
- `data.rag_enabled`: `bool`
- `data.decider_enabled`: `bool` (if applicable)
- `data.need_rag`: `bool`
- `data.confidence`: `number` (0-1, if applicable)
- `data.rationale`: `string` (if applicable)
- `data.suggested_queries`: `string[]` (if applicable)
- `data.query_override`: `string` (if applicable)
- `data.route`: `"BuildContextNode" | "AgentStepNode"`
- `data.state_after`: snapshot

### `data-node-result` — `Build Context`

Common fields:

- `data.node`: `"Build Context"`
- `data.rag_skipped`: `bool`
- `data.skip_reason`: string (only if skipped)
- `data.error_message`: string (only if error)
- `data.query_used`: string
- `data.queries_used`: `string[]`
- `data.stop_reason`: string
- `data.parents_count`: `int`
- `data.chunks_count`: `int`
- `data.documents`: `string[]`
- `data.dropped_documents`: `string[]`
- `data.deepened_documents`: `string[]`
- `data.deepened_chunks_added`: `int`
- `data.deepened_adjacent_added`: `int`
- `data.portion_fetches`: `object[]`
- `data.overview_documents`: `object[]`
- `data.plan_used`: `object | null`
- `data.coverage_verdict`: `object | null`
- `data.retrieval_params`: object with `round1`/`later` tuning
- `data.context_preview`: string
- `data.context_len`: `int`
- `data.state_after`: snapshot

### `data-node-result` — `Output Safeguard`

Common fields:

- `data.node`: `"Output Safeguard"`
- `data.action`: string-like
- `data.reason`: string
- `data.rewrite_feedback`: string (if rewrite)
- `data.hallucination_spans`: list (if available)
- `data.state_after`: snapshot
