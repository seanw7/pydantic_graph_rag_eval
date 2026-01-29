import asyncio
from contextlib import contextmanager, nullcontext
import contextvars
from datetime import datetime, timezone
import importlib
import inspect
import json
import os
import sys
from dataclasses import dataclass
from enum import Enum
from json import JSONDecoder
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Union
import uuid

from pydantic import BaseModel, Field, confloat

try:
    from pydantic_ai import Agent, AgentRunResultEvent
except Exception:
    from pydantic_ai import Agent

    class AgentRunResultEvent:  # type: ignore[no-redef]
        pass
from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest, TextPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from dotenv import load_dotenv

    _dotenv_override = (os.environ.get("BETAGRAPH_DOTENV_PATH") or "").strip()
    _repo_root = Path(__file__).resolve().parents[1]
    if _dotenv_override:
        _p = Path(_dotenv_override).expanduser()
        _dotenv_path = _p if _p.is_absolute() else (_repo_root / _p)
    else:
        _dotenv_path = _repo_root / ".env"
    try:
        if _dotenv_path.exists():
            load_dotenv(dotenv_path=_dotenv_path, override=False)
    except Exception:
        pass
except Exception:
    pass

try:
    import mlflow

    try:
        from mlflow.entities import Document, SpanType
    except Exception:
        Document = None
        SpanType = None
except Exception:
    mlflow = None
    Document = None
    SpanType = None

_BETAGRAPH_MLFLOW_CONFIGURED: bool = False
_BETAGRAPH_MLFLOW_AVAILABLE: bool = True

_BETAGRAPH_TRACE_RUN_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "betagraph_trace_run_id", default=None
)
_BETAGRAPH_PARENT_TRACE_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "betagraph_parent_trace_id", default=None
)
_BETAGRAPH_PARENT_TRACE_ID_FALLBACK: Optional[str] = None

_BETAGRAPH_JSONL_RECORDER: contextvars.ContextVar[Optional["JsonlRunRecorder"]] = contextvars.ContextVar(
    "betagraph_jsonl_recorder", default=None
)


def _utc_now_iso() -> str:
    try:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    except Exception:
        return ""


def _jsonl_bool_env(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _jsonl_int_env(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except Exception:
        return default


def _jsonl_preview(value: Any, max_chars: int) -> str:
    s = value if isinstance(value, str) else repr(value)
    if max_chars and len(s) > max_chars:
        return s[:max_chars] + "..."
    return s


def _summarize_rag_tool_return(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    parent_docs = value.get("parent_documents")
    if not isinstance(parent_docs, list):
        return value

    max_docs = max(0, _jsonl_int_env("BETAGRAPH_JSONL_RAG_MAX_DOCS", 5))
    max_chunks = max(0, _jsonl_int_env("BETAGRAPH_JSONL_RAG_MAX_CHUNKS", 5))
    max_preview = max(0, _jsonl_int_env("BETAGRAPH_JSONL_RAG_TEXT_PREVIEW_CHARS", 400))

    out_docs: list[dict[str, Any]] = []
    for pd in parent_docs[:max_docs] if max_docs else []:
        if not isinstance(pd, dict):
            continue
        doc: dict[str, Any] = {
            "document_id": pd.get("document_id"),
            "document_name": pd.get("document_name"),
            "relevance_score": pd.get("relevance_score"),
            "token_count": pd.get("token_count"),
            "chunk_count": pd.get("chunk_count"),
        }

        chunks = pd.get("relevant_chunks")
        if isinstance(chunks, list) and max_chunks:
            slim_chunks: list[dict[str, Any]] = []
            for ch in chunks[:max_chunks]:
                if not isinstance(ch, dict):
                    continue
                slim_chunks.append(
                    {
                        "chunk_id": ch.get("chunk_id"),
                        "chunk_index": ch.get("chunk_index"),
                        "relevance_score": ch.get("relevance_score"),
                        "token_count": ch.get("token_count"),
                        "text": _jsonl_preview(ch.get("text") or "", max_preview),
                    }
                )
            doc["relevant_chunks"] = slim_chunks

        out_docs.append(doc)

    return {
        "query": value.get("query"),
        "parent_documents": out_docs,
        "num_parent_documents": len(parent_docs),
    }


class JsonlRunRecorder:
    def __init__(
        self,
        *,
        query: str,
        conversation_id: str,
        provider: str = "openai",
        model: str = "",
        base_url: str = "",
    ) -> None:
        self.query = query
        self.conversation_id = conversation_id
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.generated = _utc_now_iso()

        self.tool_calls: list[dict[str, Any]] = []
        self.tool_returns: list[dict[str, Any]] = []
        self.direct_calls: list[dict[str, Any]] = []
        self.agent_events: list[dict[str, Any]] = []
        self.graph_events: list[dict[str, Any]] = []
        self.state_snapshots: list[dict[str, Any]] = []

        self.final_output: str = ""

    def record_stream_event(self, part: dict[str, Any]) -> None:
        if not isinstance(part, dict):
            return
        try:
            self.graph_events.append(part)
        except Exception:
            pass
        try:
            if part.get("type") == "final" and isinstance(part.get("text"), str):
                self.final_output = part.get("text") or ""
        except Exception:
            pass

    def record_state_snapshot(self, *, node: str, when: str, snapshot: dict[str, Any]) -> None:
        try:
            self.state_snapshots.append({"node": node, "when": when, "snapshot": snapshot})
        except Exception:
            pass

    def record_tool_call(self, *, tool_name: str, tool_call_id: str, args: Any) -> None:
        self.tool_calls.append({"tool_name": tool_name, "tool_call_id": tool_call_id, "args": args})

    def record_tool_return(self, *, tool_name: str, tool_call_id: str, content: Any) -> None:
        include_full = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_TOOL_RETURNS_FULL", False)
        if not include_full and tool_name == "search_knowledge_base":
            content = _summarize_rag_tool_return(content)
        self.tool_returns.append({"tool_name": tool_name, "tool_call_id": tool_call_id, "content": content})

    def record_direct_call(
        self,
        *,
        name: str,
        user_prompt: str,
        instructions: Optional[str],
        output_text: str,
    ) -> None:
        self.direct_calls.append(
            {
                "name": name,
                "user_prompt": _jsonl_preview(user_prompt, 2000),
                "has_instructions": bool((instructions or "").strip()),
                "output": _jsonl_preview(output_text, 2000),
            }
        )

    def record_agent_event(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        try:
            self.agent_events.append(payload)
        except Exception:
            pass

    def to_jsonl_line(self) -> str:
        include_debug = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_DEBUG", False)
        include_graph_events = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_GRAPH_EVENTS", False)
        include_agent_events = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_AGENT_EVENTS", False)
        include_state_snapshots = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_STATE_SNAPSHOTS", False)
        include_direct_calls = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_DIRECT_CALLS", False)
        include_tool_returns = _jsonl_bool_env("BETAGRAPH_JSONL_INCLUDE_TOOL_RETURNS", True)

        tool_names: list[str] = []
        try:
            for t in self.tool_calls:
                nm = str(t.get("tool_name") or "").strip()
                if nm:
                    tool_names.append(nm)
        except Exception:
            tool_names = []

        inputs: dict[str, Any] = {
            "query": self.query,
            "conversation_id": self.conversation_id,
            "tool_calls": self.tool_calls,
        }
        if include_tool_returns:
            inputs["tool_returns"] = self.tool_returns

        record: dict[str, Any] = {
            "inputs": inputs,
            "outputs": self.final_output,
            "expectations": {},
            "tags": {
                "conversation_id": self.conversation_id,
                "tool_names": tool_names,
                "provider": self.provider,
                "model": self.model,
            },
            "source": {"guardian": {"base_url": self.base_url, "generated": self.generated}},
        }

        if include_debug:
            dbg: dict[str, Any] = {}
            if include_direct_calls:
                dbg["direct_calls"] = self.direct_calls
            if include_agent_events:
                dbg["agent_events"] = self.agent_events
            if include_graph_events:
                dbg["graph_events"] = self.graph_events
            if include_state_snapshots:
                dbg["state_snapshots"] = self.state_snapshots
            record["source"]["betagraph"] = dbg

        return json.dumps(record, ensure_ascii=False)


def _get_jsonl_recorder() -> Optional[JsonlRunRecorder]:
    try:
        return _BETAGRAPH_JSONL_RECORDER.get()
    except Exception:
        return None


def _jsonl_new_tool_call_id(prefix: str = "tooluse") -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _mlflow_trace_name() -> str:
    return (os.environ.get("BETAGRAPH_MLFLOW_TRACE_NAME") or "betagraph_golden_example_nonbeta").strip() or "betagraph_golden_example_nonbeta"


def _mlflow_enabled() -> bool:
    raw = os.environ.get("BETAGRAPH_MLFLOW_TRACE_ENABLE")
    if raw is None:
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _ensure_mlflow_configured() -> None:
    global _BETAGRAPH_MLFLOW_CONFIGURED
    global _BETAGRAPH_MLFLOW_AVAILABLE
    if _BETAGRAPH_MLFLOW_CONFIGURED or not _BETAGRAPH_MLFLOW_AVAILABLE:
        return
    if mlflow is None or not _mlflow_enabled():
        _BETAGRAPH_MLFLOW_AVAILABLE = False
        return
    try:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "http://localhost:5005")
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME") or "PydanticAI")
        mlflow.pydantic_ai.autolog(log_traces=True)
        _BETAGRAPH_MLFLOW_CONFIGURED = True
    except Exception:
        _BETAGRAPH_MLFLOW_AVAILABLE = False
        return


def _mlflow_update_trace(
    *,
    request_preview: Optional[str] = None,
    response_preview: Optional[str] = None,
    tags: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    if not _mlflow_enabled() or mlflow is None:
        return
    _ensure_mlflow_configured()
    try:
        kwargs: dict[str, Any] = {}
        if request_preview is not None:
            kwargs["request_preview"] = _mlflow_preview(request_preview)
        if response_preview is not None:
            kwargs["response_preview"] = _mlflow_preview(response_preview)
        if tags is not None:
            kwargs["tags"] = {str(k): str(v) for k, v in tags.items()}
        if metadata is not None:
            kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items()}
        if kwargs:
            mlflow.update_current_trace(**kwargs)
    except Exception:
        pass


def _mlflow_user_id() -> str:
    return (os.environ.get("BETAGRAPH_MLFLOW_USER_ID") or os.environ.get("USER") or "default-user").strip() or "default-user"


def _mlflow_session_id() -> str:
    return (os.environ.get("BETAGRAPH_MLFLOW_SESSION_ID") or "default-session").strip() or "default-session"


def _mlflow_preview(value: Any, *, max_len: int = 980) -> str:
    s = value if isinstance(value, str) else repr(value)
    n = max(0, int(max_len))
    if n and len(s) > n:
        return s[: max(0, n - 3)] + "..."
    return s


def _preview(value: Any) -> str:
    s = value if isinstance(value, str) else repr(value)
    n = max(0, _int_env("BETAGRAPH_DEBUG_MAX_CHARS", 2000))
    if n and len(s) > n:
        return s[:n] + "..."
    return s


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except Exception:
        return default


def _debug_enabled() -> bool:
    return _bool_env("BETAGRAPH_DEBUG", False)


def _debug_show_raw() -> bool:
    return _bool_env("BETAGRAPH_DEBUG_RAW", False)


def _dbg(label: str, value: Any = None) -> None:
    if not _debug_enabled():
        return
    if value is None:
        print(f"[betagraph][debug] {label}", file=sys.stderr)
    else:
        print(f"[betagraph][debug] {label}: {_preview(value)}", file=sys.stderr)


def _mlflow_start_span(*, name: str, span_type: Any = None, inputs: Any = None, attributes: Optional[dict[str, Any]] = None):
    if not _mlflow_enabled() or mlflow is None:
        return nullcontext(None)
    _ensure_mlflow_configured()
    start_span = getattr(mlflow, "start_span", None)
    if not callable(start_span):
        return nullcontext(None)

    @contextmanager
    def _cm():
        no_active_parent = False
        try:
            get_active = getattr(mlflow, "get_current_active_span", None)
            if callable(get_active) and get_active() is None:
                no_active_parent = True
                if _debug_enabled():
                    _dbg("mlflow_no_active_span", name)
        except Exception:
            pass

        try:
            span_cm = start_span(name=name, span_type=span_type) if span_type is not None else start_span(name=name)
        except Exception:
            yield None
            return

        with span_cm as span:
            try:
                run_id = _BETAGRAPH_TRACE_RUN_ID.get()
                parent_trace_id = _BETAGRAPH_PARENT_TRACE_ID.get() or _BETAGRAPH_PARENT_TRACE_ID_FALLBACK
                if hasattr(span, "set_attributes"):
                    extra: dict[str, Any] = {}
                    if run_id:
                        extra["betagraph.run_id"] = run_id
                    if parent_trace_id:
                        extra["betagraph.parent_trace_id"] = parent_trace_id
                    extra["betagraph.trace_name"] = _mlflow_trace_name()
                    if extra:
                        span.set_attributes(extra)

                trace_tags: dict[str, Any] = {
                    "betagraph.run_id": run_id or "",
                }
                if parent_trace_id:
                    trace_tags["betagraph.parent_trace_id"] = parent_trace_id
                if no_active_parent:
                    trace_tags["mlflow.traceName"] = f"{_mlflow_trace_name()} - {name}"

                _mlflow_update_trace(tags=trace_tags)
                if inputs is not None and hasattr(span, "set_inputs"):
                    span.set_inputs(inputs)
                if attributes and hasattr(span, "set_attributes"):
                    span.set_attributes(attributes)
            except Exception:
                pass
            yield span

    return _cm()


def _mlflow_capture_parent_trace_id() -> Optional[str]:
    if not _mlflow_enabled() or mlflow is None:
        return None
    _ensure_mlflow_configured()
    get_id = getattr(mlflow, "get_active_trace_id", None)
    if not callable(get_id):
        return None
    try:
        trace_id = get_id()
        if trace_id:
            global _BETAGRAPH_PARENT_TRACE_ID_FALLBACK
            _BETAGRAPH_PARENT_TRACE_ID.set(str(trace_id))
            _BETAGRAPH_PARENT_TRACE_ID_FALLBACK = str(trace_id)
            return str(trace_id)
    except Exception:
        return None
    return None


def _mlflow_set_span_outputs(span: Any, outputs: Any) -> None:
    if span is None:
        return
    try:
        if hasattr(span, "set_outputs"):
            span.set_outputs(outputs)
    except Exception:
        pass


def _extract_harmony_final(text: str) -> str:
    s = (text or "").strip()
    channel_marker = "<|channel|>final"
    if channel_marker in s:
        channel_pos = s.rfind(channel_marker)
        msg_marker = "<|message|>"
        msg_pos = s.find(msg_marker, channel_pos)
        if msg_pos != -1:
            start = msg_pos + len(msg_marker)
            end_candidates: list[int] = []
            for tok in ("<|return|>", "<|end|>"):
                i = s.find(tok, start)
                if i != -1:
                    end_candidates.append(i)
            end = min(end_candidates) if end_candidates else len(s)
            return s[start:end].strip()
    return s


def _extract_json_value(text: str) -> object:
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    def _balanced_substring(source: str, opener: str, closer: str) -> Optional[str]:
        start = source.find(opener)
        if start == -1:
            return None
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(source)):
            ch = source[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            else:
                if ch == '"':
                    in_str = True
                    continue
                if ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        return source[start : i + 1]
        return None

    decoder = JSONDecoder()
    for opener in ("{", "["):
        idx = s.find(opener)
        if idx == -1:
            continue
        try:
            obj, _ = decoder.raw_decode(s[idx:])
            return obj
        except Exception:
            continue

    try:
        return json.loads(s)
    except Exception:
        # Last resort: attempt to parse the first balanced JSON object/array.
        for opener, closer in (("{", "}"), ("[", "]")):
            sub = _balanced_substring(s, opener, closer)
            if not sub:
                continue
            try:
                return json.loads(sub)
            except Exception:
                continue
        raise


def _model_response_text(response) -> str:
    parts = getattr(response, "parts", None)
    if not isinstance(parts, list):
        return str(response)
    text_chunks: list[str] = []
    for p in parts:
        if isinstance(p, TextPart):
            text_chunks.append(p.content)
    if text_chunks:
        return "".join(text_chunks)
    return str(response)


async def _direct_run_text(
    model: OpenAIChatModel,
    *,
    user_prompt: str,
    instructions: str | None = None,
    temperature: float | None = None,
) -> str:
    with _mlflow_start_span(
        name="direct_model_request",
        span_type=getattr(SpanType, "LLM", None),
        inputs={"user_prompt": _preview(user_prompt), "has_instructions": bool((instructions or "").strip())},
    ) as span:
        model_settings = None
        if temperature is not None:
            model_settings = ModelSettings(temperature=temperature)
        response = await model_request(
            model,
            [ModelRequest.user_text_prompt(user_prompt, instructions=instructions)],
            model_settings=model_settings,
            instrument=True,
        )
        text = _model_response_text(response)
        _mlflow_set_span_outputs(span, {"text": _preview(text)})
        rec = _get_jsonl_recorder()
        if rec is not None:
            try:
                rec.record_direct_call(
                    name="direct_model_request",
                    user_prompt=user_prompt,
                    instructions=instructions,
                    output_text=text,
                )
            except Exception:
                pass
        return text


async def _direct_run_json(
    model: OpenAIChatModel,
    *,
    debug_label: str,
    user_prompt: str,
    instructions: str | None = None,
    temperature: float | None = None,
    model_type: type[BaseModel],
) -> BaseModel:
    raw = await _direct_run_text(model, user_prompt=user_prompt, instructions=instructions, temperature=temperature)
    with _mlflow_start_span(
        name=f"parse_json:{debug_label}",
        span_type=getattr(SpanType, "PARSER", None),
        inputs={"debug_label": debug_label, "model_type": getattr(model_type, "__name__", str(model_type))},
    ) as span:
        _dbg(f"{debug_label}_call", "calling model")
        if _debug_show_raw():
            _dbg(f"{debug_label}_raw_model_output", raw)
        else:
            _dbg(f"{debug_label}_raw_model_output", "<hidden>")
        final_text = _extract_harmony_final(raw)
        if _debug_show_raw():
            _dbg(f"{debug_label}_final_text", final_text)
        payload = _extract_json_value(final_text)
        if _debug_show_raw():
            _dbg(f"{debug_label}_parsed_payload", payload)
        validate = getattr(model_type, "model_validate", None)
        out = validate(payload) if callable(validate) else model_type.model_validate(payload)
        _mlflow_set_span_outputs(span, {"parsed": True, "keys": list(payload.keys()) if isinstance(payload, dict) else None})
        return out


class GuardAction(str, Enum):
    allow = "allow"
    review = "review"
    block = "block"


class InputGuardVerdict(BaseModel):
    violation: int = Field(ge=0, le=4)
    is_safe: bool
    policy_category: str
    rule_ids: List[str] = Field(default_factory=list)
    threat_type: str
    confidence: Union[Literal["low", "medium", "high", "critical"], confloat(ge=0.0, le=1.0)]
    rationale: str


class OutputSafetyVerdict(BaseModel):
    is_safe: bool
    policy_category: str
    confidence: Union[Literal["low", "medium", "high", "critical"], confloat(ge=0.0, le=1.0)]
    rationale: str


class OutputFaithfulnessVerdict(BaseModel):
    """
    Faithfulness verdict for an output.
    """
    is_faithful: bool
    is_relevant: bool
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    relevance_score: float = Field(ge=0.0, le=1.0)
    hallucination_spans: List[str] = Field(default_factory=list)
    factual_errors: List[str] = Field(default_factory=list)
    rationale: str


class RagNeedVerdict(BaseModel):
    need_rag: bool
    confidence: confloat(ge=0.0, le=1.0) = 0.5
    rationale: str
    suggested_queries: List[str] = Field(default_factory=list)


@dataclass
class SafeguardedState:
    user_input: str = ""
    context: str = ""
    retrieval_hits_json: str = ""
    rag_query_override: str = ""
    rag_expansion_attempts: int = 0
    rag_decision: Optional[Dict[str, Any]] = None
    assistant_output: str = ""
    rewrite_feedback: str = ""
    rewrite_attempts: int = 0
    agent_messages_json: str = ""
    blocked: bool = False
    block_reason: str = ""
    input_guard: Optional[Dict[str, Any]] = None
    output_guard: Optional[Dict[str, Any]] = None


@dataclass
class SafeguardDeps:
    safeguard_model: OpenAIChatModel
    main_model: OpenAIChatModel
    agent: Agent
    input_policy: str
    faithfulness_policy: str
    safety_policy: str
    rag_tool_search: Any = None
    rag_tool_doc_overviews: Any = None
    rag_tool_adjacent: Any = None
    rag_tool_within_doc: Any = None
    rag_tool_doc_portion: Any = None
    qdrant_client: Any = None
    qdrant_collection: str = ""
    embedding_api_url: str = ""
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "sparse"
    reasoning: str = "medium"
    stream_writer: Optional[Callable[[dict[str, Any]], Any]] = None


def _state_snapshot(state: Any) -> dict[str, Any]:
    if state is None:
        return {}
    try:
        hits_count = 0
        if isinstance(getattr(state, "retrieval_hits_json", ""), str) and state.retrieval_hits_json.strip():
            try:
                obj = json.loads(state.retrieval_hits_json)
                if isinstance(obj, list):
                    hits_count = len(obj)
                elif isinstance(obj, dict):
                    parents = obj.get("parent_documents")
                    if isinstance(parents, list):
                        hits_count = len(parents)
                    elif isinstance(obj.get("total_chunks_returned"), int):
                        hits_count = int(obj.get("total_chunks_returned") or 0)
            except Exception:
                hits_count = 0

        return {
            "blocked": bool(getattr(state, "blocked", False)),
            "rewrite_attempts": int(getattr(state, "rewrite_attempts", 0) or 0),
            "rag_expansion_attempts": int(getattr(state, "rag_expansion_attempts", 0) or 0),
            "rag_query_override": _preview(getattr(state, "rag_query_override", "")),
            "context_len": len((getattr(state, "context", "") or "")),
            "hits_count": hits_count,
            "has_input_guard": getattr(state, "input_guard", None) is not None,
            "has_output_guard": getattr(state, "output_guard", None) is not None,
        }
    except Exception:
        return {}


def _is_local_base_url(url: str) -> bool:
    u = (url or "").lower()
    return "localhost" in u or "127.0.0.1" in u or u.startswith("http://0.0.0.0")


def _default_openai_provider() -> OpenAIProvider:
    base_url = os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:1234/v1"
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    if not api_key and not _is_local_base_url(base_url):
        raise RuntimeError("Missing OPENAI_API_KEY for non-local OPENAI_BASE_URL")
    return OpenAIProvider(base_url=base_url, api_key=api_key or "")


def _load_callable_from_spec(spec: str) -> Any:
    s = (spec or "").strip()
    if not s:
        return None
    if ":" not in s:
        raise ValueError(f"Invalid callable spec (expected module:attr): {s}")
    module_name, attr = s.split(":", 1)
    mod = importlib.import_module(module_name)
    obj = mod
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _save_mermaid_diagram(graph: Any, *, start_node: Any = None) -> None:
    diagrams_dir = _PROJECT_ROOT / "graphs" / "diagrams"
    diagrams_dir.mkdir(parents=True, exist_ok=True)

    direction = os.environ.get("BETAGRAPH_DIAGRAM_DIRECTION") or "TB"
    title = os.environ.get("BETAGRAPH_DIAGRAM_TITLE") or "betagraph_golden_example"

    mermaid_code = None
    try:
        if hasattr(graph, "mermaid_code"):
            sig = inspect.signature(graph.mermaid_code)
            if "start_node" in sig.parameters and start_node is not None:
                mermaid_code = graph.mermaid_code(start_node=start_node, direction=direction)
            elif "direction" in sig.parameters:
                mermaid_code = graph.mermaid_code(direction=direction)
            else:
                mermaid_code = graph.mermaid_code()
        elif hasattr(graph, "render"):
            # Backwards compatibility for beta graphs.
            sig = inspect.signature(graph.render)
            if "start_node" in sig.parameters and start_node is not None:
                mermaid_code = graph.render(start_node=start_node, direction=direction, title=title)
            elif "direction" in sig.parameters:
                mermaid_code = graph.render(direction=direction, title=title)
            else:
                mermaid_code = graph.render()
        else:
            _dbg(
                "diagram",
                "graph has no mermaid renderer (expected `mermaid_code` for non-beta, or `render` for beta)",
            )
            return
    except Exception as e:
        _dbg("diagram_error", repr(e))
        return

    out_mmd = diagrams_dir / f"{title}.mmd"
    out_mmd.write_text(str(mermaid_code), encoding="utf-8")
    _dbg("diagram_saved", str(out_mmd))

    # Best-effort PNG via mermaid.ink.
    try:
        if hasattr(graph, "mermaid_save"):
            out_png = diagrams_dir / f"{title}.png"
            sig = inspect.signature(graph.mermaid_save)
            kwargs: dict[str, Any] = {}
            if "start_node" in sig.parameters and start_node is not None:
                kwargs["start_node"] = start_node
            if "direction" in sig.parameters:
                kwargs["direction"] = direction
            # pydantic_graph expects `path` as a positional-only parameter.
            graph.mermaid_save(str(out_png), **kwargs)
            _dbg("diagram_png_saved", str(out_png))
    except Exception as e:
        _dbg("diagram_png_error", repr(e))


def _agent_result_text(result: Any) -> str:
    for attr in ("output", "data"):
        v = getattr(result, attr, None)
        if isinstance(v, str):
            return v
    return str(result)


def _agent_event_to_payload(event: Any) -> dict[str, Any]:
    if isinstance(event, AgentRunResultEvent):
        return {
            "type": "agent_result",
            "output": _preview(getattr(getattr(event, "result", None), "output", None)),
        }
    return {
        "type": "agent_event",
        "event_type": event.__class__.__name__,
        "event": _preview(repr(event)),
    }


class _AgentEventCollector:
    def __init__(self, *, sink: Any = None, max_events: int = 5000) -> None:
        self._sink = sink
        self._max_events = max(0, int(max_events))
        self.events: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._max_events == 0:
            return
        if len(self.events) < self._max_events:
            self.events.append(payload)

    def handle(self, event: Any) -> None:
        payload = _agent_event_to_payload(event)
        et = payload.get("event_type") or payload.get("type") or "unknown"
        try:
            self.counts[str(et)] = int(self.counts.get(str(et), 0)) + 1
        except Exception:
            pass
        self._emit(payload)
        if self._sink is not None:
            try:
                out = self._sink(payload)
                if inspect.isawaitable(out):
                    asyncio.create_task(out)
            except Exception:
                pass
