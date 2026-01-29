# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pydantic-ai",
#     "pydantic-graph",
#     "openai",
#     "pydantic",
#     "python-dotenv",
#     "mlflow",
#     "qdrant-client",
#     "transformers",
#     "FlagEmbedding",
# ]
# ///
import asyncio
from contextlib import contextmanager, nullcontext
import contextvars
import importlib
import inspect
import json
import os
import pathlib
import sys
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from json import JSONDecoder
from pathlib import Path
from urllib.request import Request, urlopen
from typing import Any, Dict, List, Literal, Optional, Union
import mlflow

from pydantic import BaseModel, Field, confloat
from pydantic_ai import Agent, AgentRunResultEvent
from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest, TextPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from pydantic_graph.beta import GraphBuilder, StepContext, TypeExpression

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _ensure_model_cache_dirs() -> None:
    try:
        base = (os.environ.get("BETAGRAPH_CACHE_DIR") or "").strip()
        cache_dir = pathlib.Path(base).expanduser() if base else (pathlib.Path.home() / ".cache" / "betagraph")
        cache_dir.mkdir(parents=True, exist_ok=True)

        hf_home = cache_dir / "hf"
        hf_hub = cache_dir / "hf_hub"
        transformers_cache = cache_dir / "transformers"
        for p in (hf_home, hf_hub, transformers_cache):
            p.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_hub))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(transformers_cache))
    except Exception:
        return


_ensure_model_cache_dirs()

try:
    from mlflow.entities import Document, SpanType
except Exception:
    Document = None
    SpanType = None

_BETAGRAPH_MLFLOW_CONFIGURED: bool = False
_BETAGRAPH_MLFLOW_AVAILABLE: bool = True


def _ensure_mlflow_configured() -> None:
    global _BETAGRAPH_MLFLOW_CONFIGURED
    global _BETAGRAPH_MLFLOW_AVAILABLE
    if _BETAGRAPH_MLFLOW_CONFIGURED or not _BETAGRAPH_MLFLOW_AVAILABLE:
        return
    if not _mlflow_enabled():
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


_BETAGRAPH_TRACE_RUN_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("betagraph_trace_run_id", default=None)


def _mlflow_trace_name() -> str:
    return (os.environ.get("BETAGRAPH_MLFLOW_TRACE_NAME") or "betagraph_golden_example_v2").strip() or "betagraph_golden_example_v2"


def _mlflow_enabled() -> bool:
    raw = os.environ.get("BETAGRAPH_MLFLOW_TRACE_ENABLE")
    if raw is None:
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _mlflow_start_span(*, name: str, span_type: Any = None, inputs: Any = None, attributes: Optional[dict[str, Any]] = None):
    if not _mlflow_enabled():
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
                if hasattr(span, "set_attributes"):
                    extra: dict[str, Any] = {}
                    if run_id:
                        extra["betagraph.run_id"] = run_id
                    extra["betagraph.trace_name"] = _mlflow_trace_name()
                    if extra:
                        span.set_attributes(extra)

                trace_tags: dict[str, Any] = {
                    "betagraph.run_id": run_id or "",
                }
                if no_active_parent:
                    # If there's no active parent span, MLflow will create a new trace for this span.
                    # Make that trace name unique so the traces list is readable.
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


def _mlflow_set_span_outputs(span: Any, outputs: Any) -> None:
    if span is None:
        return
    try:
        if hasattr(span, "set_outputs"):
            span.set_outputs(outputs)
    except Exception:
        pass


def _mlflow_update_trace(
    *,
    request_preview: Optional[str] = None,
    response_preview: Optional[str] = None,
    tags: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    if not _mlflow_enabled():
        return
    _ensure_mlflow_configured()
    try:
        kwargs: dict[str, Any] = {}
        if request_preview is not None:
            kwargs["request_preview"] = _mlflow_preview(request_preview)
        if response_preview is not None:
            kwargs["response_preview"] = _mlflow_preview(response_preview)
        if tags is not None:
            kwargs["tags"] = tags
        if metadata is not None:
            kwargs["metadata"] = metadata
        if kwargs:
            mlflow.update_current_trace(**kwargs)
    except Exception:
        pass


def _mlflow_user_id() -> str:
    return (os.environ.get("BETAGRAPH_MLFLOW_USER_ID") or os.environ.get("USER") or "default-user").strip() or "default-user"


def _mlflow_session_id() -> str:
    return (os.environ.get("BETAGRAPH_MLFLOW_SESSION_ID") or "default-session").strip() or "default-session"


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


def _mlflow_documents_from_hits(hits: list[dict[str, Any]]) -> Any:
    if Document is None:
        return hits
    docs: list[Any] = []
    for h in hits:
        meta: dict[str, Any] = {
            "doc_uri": h.get("document_name") or h.get("folder_path"),
            "chunk_id": h.get("chunk_id") or h.get("id"),
            "parent_document_id": h.get("parent_document_id"),
            "document_class": h.get("document_class"),
            "score": h.get("score"),
            "chunk_index": h.get("chunk_index"),
        }
        docs.append(Document(page_content=str(h.get("text") or ""), metadata=meta, id=str(h.get("id") or "")))
    return docs


def _is_local_base_url(url: str) -> bool:
    u = (url or "").lower()
    return "localhost" in u or "127.0.0.1" in u or u.startswith("http://0.0.0.0")


def _default_openai_provider() -> OpenAIProvider:
    base_url = os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:1234/v1"
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    if not api_key and not _is_local_base_url(base_url):
        raise RuntimeError("Missing OPENAI_API_KEY for non-local OPENAI_BASE_URL")
    return OpenAIProvider(base_url=base_url, api_key=api_key or "")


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


def _debug_max_chars() -> int:
    return max(0, _int_env("BETAGRAPH_DEBUG_MAX_CHARS", 2000))


def _preview(value: Any) -> str:
    s = value if isinstance(value, str) else repr(value)
    n = _debug_max_chars()
    if n and len(s) > n:
        return s[:n] + "..."
    return s


def _mlflow_preview(value: Any, *, max_len: int = 980) -> str:
    s = value if isinstance(value, str) else repr(value)
    n = max(0, int(max_len))
    if n and len(s) > n:
        # Keep within backend varchar(1000) constraints even after adding suffix.
        return s[: max(0, n - 3)] + "..."
    return s


def _is_valid_qdrant_point_id(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, int):
        return value >= 0
    if not isinstance(value, str):
        return False
    v = value.strip()
    if not v:
        return False
    if v.startswith("doc_summary:"):
        return False
    try:
        uuid.UUID(v)
        return True
    except Exception:
        return v.isdigit()


def _dbg(label: str, value: Any = None) -> None:
    if not _debug_enabled():
        return
    if value is None:
        print(f"[betagraph][debug] {label}", file=sys.stderr)
    else:
        print(f"[betagraph][debug] {label}: {_preview(value)}", file=sys.stderr)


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
    return json.loads(s)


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


def _save_mermaid_diagram(graph: Any, *, start_node: Any = None) -> None:
    has_render = hasattr(graph, "render")
    has_mermaid_code = hasattr(graph, "mermaid_code")
    if not (has_render or has_mermaid_code):
        _dbg(
            "diagram",
            "graph has no mermaid renderer (expected `render` for beta or `mermaid_code` for non-beta)",
        )
        return

    diagrams_dir = Path(__file__).resolve().parent / "diagrams"
    diagrams_dir.mkdir(parents=True, exist_ok=True)

    direction = os.environ.get("BETAGRAPH_DIAGRAM_DIRECTION") or "TB"
    title = os.environ.get("BETAGRAPH_DIAGRAM_TITLE") or "betagraph_golden_example_v2"

    mermaid_code = None
    try:
        if has_render:
            sig = inspect.signature(graph.render)
            if "start_node" in sig.parameters and start_node is not None:
                mermaid_code = graph.render(start_node=start_node, direction=direction, title=title)
            elif "direction" in sig.parameters:
                mermaid_code = graph.render(direction=direction, title=title)
            else:
                mermaid_code = graph.render()
        else:
            sig = inspect.signature(graph.mermaid_code)
            if "start_node" in sig.parameters and start_node is not None:
                mermaid_code = graph.mermaid_code(start_node=start_node, direction=direction, title=title)
            elif "direction" in sig.parameters:
                mermaid_code = graph.mermaid_code(direction=direction, title=title)
            else:
                mermaid_code = graph.mermaid_code()
    except Exception as e:
        _dbg("diagram_error", repr(e))
        return

    out_path = diagrams_dir / f"{title}.mmd"
    out_path.write_text(str(mermaid_code), encoding="utf-8")
    _dbg("diagram_saved", str(out_path))


def _agent_result_text(result: Any) -> str:
    for attr in ("output", "data"):
        v = getattr(result, attr, None)
        if isinstance(v, str):
            return v
    return str(result)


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


class RagReviewVerdict(BaseModel):
    is_relevant: bool
    needs_more: bool
    rationale: str
    followup_queries: List[str] = Field(default_factory=list)


class RagCriticVerdict(BaseModel):
    needs_more: bool
    rationale: str
    followup_queries: List[str] = Field(default_factory=list)
    suggest_within_doc: bool = False
    suggest_doc_portion: bool = False
    doc_portion_spec: str = ""


class RagDocSelectVerdict(BaseModel):
    selected_document_id: str = ""
    rationale: str = ""
    refined_query: str = ""


class InputGuardResult(BaseModel):
    action: GuardAction
    verdict: InputGuardVerdict


class OutputGuardResult(BaseModel):
    action: GuardAction
    faithfulness: Optional[OutputFaithfulnessVerdict] = None
    safety: Optional[OutputSafetyVerdict] = None
    is_safe: bool
    rationale: str
    details: dict[str, Any] = Field(default_factory=dict)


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


def _http_post_json(url: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


async def _embed_query_hybrid(
    *,
    query: str,
    embedding_api_url: str,
    timeout_s: float,
) -> tuple[list[float], dict[str, float]]:
    with _mlflow_start_span(
        name="embedding_api",
        span_type=getattr(SpanType, "EMBEDDING", None),
        inputs={"query": _preview(query), "url": embedding_api_url, "timeout_s": timeout_s},
    ) as span:
        payload = {
            "texts": [query],
            "mode": "query",
            "batch_size": 1,
            "return_dense": True,
            "return_sparse": True,
            "return_colbert_vecs": False,
            "sparse_tokens": False,
        }
        resp = await asyncio.to_thread(_http_post_json, embedding_api_url, payload, timeout_s=timeout_s)
        dense = resp.get("dense")
        sparse = resp.get("sparse")
        if not (isinstance(dense, list) and dense and isinstance(dense[0], list)):
            raise RuntimeError("Embedding API response missing 'dense' vectors")
        if not (isinstance(sparse, list) and sparse and isinstance(sparse[0], dict)):
            raise RuntimeError("Embedding API response missing 'sparse' vectors")
        dense_vec = dense[0]
        sparse_dict = sparse[0]
        _mlflow_set_span_outputs(
            span,
            {
                "dense_dim": len(dense_vec) if isinstance(dense_vec, list) else None,
                "sparse_nonzero": len(sparse_dict) if isinstance(sparse_dict, dict) else None,
            },
        )
        return dense_vec, sparse_dict


def _build_context_from_hits(hits: list[dict[str, Any]], *, max_chars_per_hit: int) -> str:
    blocks: list[str] = []
    for i, h in enumerate(hits, start=1):
        text = (h.get("text") or "").strip()
        if max_chars_per_hit > 0 and len(text) > max_chars_per_hit:
            text = text[:max_chars_per_hit] + "..."
        meta = {
            "id": h.get("id"),
            "score": h.get("score"),
            "folder_path": h.get("folder_path"),
            "document_name": h.get("document_name"),
            "document_class": h.get("document_class"),
            "parent_document_id": h.get("parent_document_id"),
            "chunk_id": h.get("chunk_id"),
            "chunk_index": h.get("chunk_index"),
            "token_count": h.get("token_count"),
        }
        blocks.append(
            "\n".join(
                [
                    f"SOURCE {i}:",
                    text,
                    "",
                    f"METADATA: {json.dumps(meta, ensure_ascii=False)}",
                ]
            )
        )
    return "\n\n---\n\n".join(blocks).strip()


def _append_hits_json(existing_json: str, new_hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    s = (existing_json or "").strip()
    if not s:
        return list(new_hits)
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [*obj, *new_hits]
    except Exception:
        pass
    return list(new_hits)


def _dedupe_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for h in hits:
        hid = str(h.get("id") or "")
        if not hid:
            continue
        if hid in seen:
            continue
        seen.add(hid)
        out.append(h)
    return out


def _hits_for_agent_context(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Prefer chunk hits (those with chunk_id) for the actual context.
    # Keep doc_summary/full_document-style hits only if we have no chunk hits.
    try:
        chunk_hits = [h for h in hits if (h.get("chunk_id") or "").strip()]
        if chunk_hits:
            return chunk_hits
    except Exception:
        pass
    return hits


def _filter_hits_to_preferred_doc(hits: list[dict[str, Any]], preferred_doc_id: str) -> list[dict[str, Any]]:
    doc_id = (preferred_doc_id or "").strip()
    if not doc_id:
        return hits
    try:
        return [h for h in hits if (str(h.get("parent_document_id") or "").strip() == doc_id)]
    except Exception:
        return hits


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


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _call_tool(tool: Any, **kwargs: Any) -> Any:
    if tool is None:
        return None
    tool_name = getattr(tool, "__name__", None) or repr(tool)
    st = getattr(SpanType, "TOOL", None)
    if isinstance(tool_name, str) and any(k in tool_name for k in ("search", "retrieve", "adjacent", "portion")):
        st = getattr(SpanType, "RETRIEVER", st)
    try:
        sig = inspect.signature(tool)
        params = sig.parameters
        accepted = set(params.keys())
        call_kwargs = {k: v for k, v in kwargs.items() if k in accepted and v is not None}
        missing_required: list[str] = []
        for name, p in params.items():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if p.default is not inspect._empty:
                continue
            if name not in call_kwargs:
                missing_required.append(name)
        if missing_required:
            _dbg("tool_call_skipped_missing_args", {"tool": getattr(tool, "__name__", repr(tool)), "missing": missing_required})
            return None
    except Exception:
        call_kwargs = dict(kwargs)

    with _mlflow_start_span(
        name=f"tool:{tool_name}",
        span_type=st,
        inputs={"tool": tool_name, "args": call_kwargs},
    ) as span:
        out = await _maybe_await(tool(**call_kwargs))
        try:
            if st == getattr(SpanType, "RETRIEVER", None):
                docs = _mlflow_documents_from_hits(_hits_from_tool_result(out))
                _mlflow_set_span_outputs(span, docs)
            else:
                _mlflow_set_span_outputs(span, {"result": _preview(out)})
        except Exception:
            _mlflow_set_span_outputs(span, {"result": _preview(out)})
        return out


def _hit_from_obj(obj: Any) -> Optional[dict[str, Any]]:
    if obj is None:
        return None
    if isinstance(obj, dict):
        text = obj.get("text") or obj.get("raw_text") or obj.get("content") or obj.get("snippet") or ""
        return {
            "id": obj.get("id") or obj.get("chunk_id") or obj.get("point_id") or obj.get("_id"),
            "score": obj.get("score") or obj.get("similarity") or obj.get("rrf_score"),
            "text": text or "",
            "folder_path": obj.get("folder_path"),
            "document_name": obj.get("document_name") or obj.get("doc_name"),
            "document_class": obj.get("document_class"),
            "parent_document_id": obj.get("parent_document_id") or obj.get("document_id"),
            "chunk_id": obj.get("chunk_id"),
            "chunk_index": obj.get("chunk_index"),
            "token_count": obj.get("token_count"),
        }
    text = getattr(obj, "text", None) or getattr(obj, "raw_text", None) or getattr(obj, "content", None) or ""
    if not isinstance(text, str):
        text = str(text)
    return {
        "id": getattr(obj, "id", None) or getattr(obj, "chunk_id", None) or getattr(obj, "point_id", None),
        "score": getattr(obj, "score", None) or getattr(obj, "similarity", None),
        "text": text,
        "folder_path": getattr(obj, "folder_path", None),
        "document_name": getattr(obj, "document_name", None) or getattr(obj, "doc_name", None),
        "document_class": getattr(obj, "document_class", None),
        "parent_document_id": getattr(obj, "parent_document_id", None) or getattr(obj, "document_id", None),
        "chunk_id": getattr(obj, "chunk_id", None),
        "chunk_index": getattr(obj, "chunk_index", None),
        "token_count": getattr(obj, "token_count", None),
    }


def _hits_from_tool_result(result: Any) -> list[dict[str, Any]]:
    if result is None:
        return []
    if isinstance(result, dict) and "hits" in result:
        result = result.get("hits")
    if isinstance(result, dict) and "documents" in result:
        documents = result.get("documents")
        hits: list[dict[str, Any]] = []
        if isinstance(documents, list):
            for d in documents:
                if not isinstance(d, dict):
                    continue
                doc_id = str(d.get("document_id") or "").strip()
                if not doc_id:
                    continue
                text = d.get("summary_text") or d.get("text_preview") or ""
                if not isinstance(text, str):
                    text = str(text)
                hits.append(
                    {
                        "id": f"full_document:{doc_id}",
                        "score": d.get("score"),
                        "text": text,
                        "folder_path": None,
                        "document_name": d.get("document_name") or d.get("filename"),
                        "document_class": d.get("document_class"),
                        "parent_document_id": doc_id,
                        "chunk_id": None,
                        "chunk_index": None,
                        "token_count": d.get("token_count"),
                    }
                )
        return hits
    if isinstance(result, dict) and "parent_documents" in result:
        parent_documents = result.get("parent_documents")
        hits: list[dict[str, Any]] = []
        if isinstance(parent_documents, list):
            for pd in parent_documents:
                if not isinstance(pd, dict):
                    continue
                doc_id = pd.get("document_id")
                doc_name = pd.get("document_name")
                doc_class = pd.get("document_class")
                summary_text = pd.get("summary_text")
                if isinstance(summary_text, str) and summary_text.strip():
                    hits.append(
                        {
                            "id": f"doc_summary:{doc_id}",
                            "score": pd.get("relevance_score"),
                            "text": summary_text,
                            "folder_path": None,
                            "document_name": doc_name,
                            "document_class": doc_class,
                            "parent_document_id": doc_id,
                            "chunk_id": None,
                            "chunk_index": None,
                            "token_count": pd.get("token_count"),
                        }
                    )
                chunks = pd.get("relevant_chunks")
                if isinstance(chunks, list):
                    for c in chunks:
                        if not isinstance(c, dict):
                            continue
                        hits.append(
                            {
                                "id": c.get("chunk_id"),
                                "score": c.get("relevance_score"),
                                "text": c.get("text") or "",
                                "folder_path": None,
                                "document_name": c.get("document_name") or doc_name,
                                "document_class": doc_class,
                                "parent_document_id": c.get("document_id") or doc_id,
                                "chunk_id": c.get("chunk_id"),
                                "chunk_index": c.get("chunk_index"),
                                "token_count": c.get("token_count"),
                            }
                        )
        return hits
    if isinstance(result, list):
        hits: list[dict[str, Any]] = []
        for item in result:
            h = _hit_from_obj(item)
            if h is not None:
                hits.append(h)
        return hits
    h = _hit_from_obj(result)
    return [h] if h is not None else []


def _persist_context_pack(*, state: SafeguardedState, save_dir: str) -> Optional[str]:
    d = (save_dir or "").strip()
    if not d:
        return None
    out_dir = Path(d)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base = out_dir / f"context_pack_{stamp}"
    payload = {
        "user_input": state.user_input,
        "rag_query_override": state.rag_query_override,
        "rag_expansion_attempts": state.rag_expansion_attempts,
        "rag_decision": state.rag_decision,
        "retrieval_hits": json.loads(state.retrieval_hits_json) if (state.retrieval_hits_json or "").strip() else [],
        "context": state.context,
    }
    (base.with_suffix(".json")).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (base.with_suffix(".txt")).write_text(state.context or "", encoding="utf-8")
    return str(base)


def _graph_event_to_payload(event: Any) -> dict[str, Any]:
    if isinstance(event, list):
        tasks: list[dict[str, Any]] = []
        for t in event:
            tasks.append(
                {
                    "node_id": getattr(t, "node_id", None),
                    "inputs": _preview(getattr(t, "inputs", None)),
                }
            )
        return {"type": "graph_tasks", "tasks": tasks}
    node_id = getattr(event, "node_id", None)
    if node_id is not None:
        return {"type": "graph_task", "node_id": node_id, "inputs": _preview(getattr(event, "inputs", None))}
    return {"type": "graph_event", "event": _preview(repr(event))}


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


async def main() -> None:
    g = GraphBuilder(state_type=SafeguardedState, deps_type=SafeguardDeps, input_type=str, output_type=str)
    start_node = g.start_node

    safeguard_temp = _float_env("BETAGRAPH_SAFEGUARD_TEMPERATURE", 0.0)
    max_rewrites = _int_env("BETAGRAPH_OUTPUT_MAX_REWRITES", _int_env("BETAGRAPH_MAX_REWRITES", 1))

    @g.step(label="Input Safeguard")
    async def input_safeguard(ctx: StepContext[SafeguardedState, SafeguardDeps, str]) -> Literal["allow", "block"]:
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Input Safeguard",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"user_input": _preview(ctx.inputs), "state_before": before},
        ) as span:
            ctx.state.user_input = ctx.inputs
            instructions = (
                f"{ctx.deps.input_policy}\n\n"
                f"reasoning_effort: {ctx.deps.reasoning}\n"
            )
            user_prompt = (
                "Content:\n"
                f"{ctx.state.user_input}\n\n"
                "Conversation context (may be empty):\n"
                f"{ctx.state.context}\n"
            )

            verdict = await _direct_run_json(
                ctx.deps.safeguard_model,
                debug_label="input_guard",
                user_prompt=user_prompt,
                instructions=instructions,
                temperature=safeguard_temp,
                model_type=InputGuardVerdict,
            )

            if verdict.is_safe and verdict.violation <= 1:
                action = GuardAction.allow
            elif verdict.is_safe and verdict.violation == 2:
                action = GuardAction.review
            else:
                action = GuardAction.block

            result = InputGuardResult(action=action, verdict=verdict)
            ctx.state.input_guard = result.model_dump()
            _mlflow_set_span_outputs(
                span,
                {"action": result.action, "violation": result.verdict.violation, "is_safe": result.verdict.is_safe, "state_after": _state_snapshot(ctx.state)},
            )

            if result.action == GuardAction.block:
                ctx.state.blocked = True
                ctx.state.block_reason = result.verdict.rationale
                return "block"

            return "allow"

    @g.step(label="Decide RAG")
    async def decide_rag(ctx: StepContext[SafeguardedState, SafeguardDeps, object]) -> Literal["need_rag", "no_rag"]:
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Decide RAG",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"user_input": _preview(ctx.state.user_input), "state_before": before},
        ) as span:
            if not _bool_env("BETAGRAPH_RAG_ENABLE", False):
                _mlflow_set_span_outputs(span, {"decision": "no_rag", "state_after": _state_snapshot(ctx.state)})
                return "no_rag"

            if not _bool_env("BETAGRAPH_RAG_DECIDE_ENABLE", True):
                _mlflow_set_span_outputs(span, {"decision": "need_rag", "confidence": 1.0, "state_after": _state_snapshot(ctx.state)})
                return "need_rag"

            instructions = (
                "You are routing a question-answering system. Decide if answering requires consulting a product/KB knowledge base. "
                "Return JSON only.\n\n"
                "Output schema:\n"
                "{\"need_rag\": bool, \"confidence\": number (0-1), \"rationale\": string, \"suggested_queries\": string[]}\n\n"
                "Guidance:\n"
                "- need_rag=true for product-specific, troubleshooting, configuration, command, or version-dependent questions.\n"
                "- need_rag=false for general knowledge questions that do not depend on KB docs.\n"
                "- suggested_queries: up to 3 short search queries if need_rag=true.\n"
            )
            user_prompt = (
                "USER_QUERY:\n"
                f"{ctx.state.user_input}\n"
            )
            verdict = await _direct_run_json(
                ctx.deps.safeguard_model,
                debug_label="rag_decide",
                user_prompt=user_prompt,
                instructions=instructions,
                temperature=0.0,
                model_type=RagNeedVerdict,
            )

            ctx.state.rag_decision = verdict.model_dump()
            if verdict.need_rag:
                if verdict.suggested_queries and not (ctx.state.rag_query_override or "").strip():
                    ctx.state.rag_query_override = verdict.suggested_queries[0]
                _mlflow_set_span_outputs(span, {"decision": "need_rag", "confidence": verdict.confidence, "state_after": _state_snapshot(ctx.state)})
                return "need_rag"
            _mlflow_set_span_outputs(span, {"decision": "no_rag", "confidence": verdict.confidence, "state_after": _state_snapshot(ctx.state)})
            return "no_rag"

    async def _qdrant_hybrid_retrieve(ctx: StepContext[SafeguardedState, SafeguardDeps, object], *, query: str) -> list[dict[str, Any]]:
        if not _bool_env("BETAGRAPH_RAG_ENABLE", False):
            return []

        if ctx.state.rewrite_attempts > 0:
            return []

        if not ctx.deps.qdrant_client or not ctx.deps.qdrant_collection:
            _dbg("rag_skipped", "missing qdrant_client or qdrant_collection")
            return []

        if not (ctx.deps.embedding_api_url or "").strip():
            _dbg("rag_skipped", "missing embedding_api_url")
            return []

        try:
            from qdrant_client import models as qmodels
        except Exception as e:
            _dbg("rag_skipped", f"qdrant_client import failed: {e}")
            return []

        rag_top_k = _int_env("BETAGRAPH_RAG_TOP_K", 6)
        rag_prefetch = _int_env("BETAGRAPH_RAG_PREFETCH_LIMIT", max(20, rag_top_k * 3))
        embed_timeout_s = _float_env("BETAGRAPH_EMBEDDING_TIMEOUT_S", 30.0)

        if not (query or "").strip():
            return []

        with _mlflow_start_span(
            name="retriever:qdrant_hybrid",
            span_type=getattr(SpanType, "RETRIEVER", None),
            inputs={
                "query": _preview(query),
                "collection": ctx.deps.qdrant_collection,
                "top_k": rag_top_k,
                "prefetch": rag_prefetch,
            },
        ) as span:
            dense_vec, sparse_dict = await _embed_query_hybrid(
                query=query,
                embedding_api_url=ctx.deps.embedding_api_url,
                timeout_s=embed_timeout_s,
            )

            sparse_indices: list[int] = []
            sparse_values: list[float] = []
            for k, v in sparse_dict.items():
                if float(v) <= 0:
                    continue
                if isinstance(k, str):
                    if not k.isdigit():
                        continue
                    k = int(k)
                sparse_indices.append(int(k))
                sparse_values.append(float(v))

            sparse_vec = qmodels.SparseVector(indices=sparse_indices, values=sparse_values)

            search_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(key="content_type", match=qmodels.MatchValue(value="chunk")),
                ]
            )

            results = await ctx.deps.qdrant_client.query_points(
                collection_name=ctx.deps.qdrant_collection,
                prefetch=[
                    qmodels.Prefetch(
                        query=sparse_vec,
                        using=ctx.deps.sparse_vector_name,
                        limit=rag_prefetch,
                    ),
                    qmodels.Prefetch(
                        query=dense_vec,
                        using=ctx.deps.dense_vector_name,
                        limit=rag_prefetch,
                    ),
                ],
                query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
                query_filter=search_filter,
                with_payload=True,
                limit=rag_top_k,
            )

            hits: list[dict[str, Any]] = []
            for p in getattr(results, "points", []) or []:
                payload = getattr(p, "payload", None) or {}
                hit = {
                    "id": getattr(p, "id", None),
                    "score": getattr(p, "score", None),
                    "text": payload.get("text") or payload.get("raw_text") or "",
                    "folder_path": payload.get("folder_path"),
                    "document_name": payload.get("document_name"),
                    "document_class": payload.get("document_class"),
                    "parent_document_id": payload.get("parent_document_id"),
                    "chunk_id": payload.get("chunk_id"),
                    "chunk_index": payload.get("chunk_index"),
                    "token_count": payload.get("token_count"),
                }
                hits.append(hit)

            adjacent_before = _int_env("BETAGRAPH_RAG_ADJACENT_BEFORE", 0)
            adjacent_after = _int_env("BETAGRAPH_RAG_ADJACENT_AFTER", 0)
            adjacent_max_hits = _int_env("BETAGRAPH_RAG_ADJACENT_MAX_HITS", 2)
            if (adjacent_before > 0 or adjacent_after > 0) and hits:
                expanded: list[dict[str, Any]] = []
                for base in hits[: max(0, adjacent_max_hits)]:
                    parent_id = (base.get("parent_document_id") or "").strip()
                    base_index = base.get("chunk_index")
                    if not parent_id or not isinstance(base_index, int):
                        continue
                    try:
                        scroll_points, _ = await ctx.deps.qdrant_client.scroll(
                            collection_name=ctx.deps.qdrant_collection,
                            scroll_filter=qmodels.Filter(
                                must=[
                                    qmodels.FieldCondition(
                                        key="parent_document_id",
                                        match=qmodels.MatchValue(value=parent_id),
                                    ),
                                    qmodels.FieldCondition(
                                        key="content_type",
                                        match=qmodels.MatchValue(value="chunk"),
                                    ),
                                ]
                            ),
                            limit=_int_env("BETAGRAPH_RAG_ADJACENT_SCROLL_LIMIT", 2000),
                            with_payload=True,
                            with_vectors=False,
                        )
                    except Exception as e:
                        _dbg("rag_adjacent_scroll_failed", repr(e))
                        continue

                    indexed: list[tuple[int, Any]] = []
                    for sp in scroll_points or []:
                        pl = getattr(sp, "payload", None) or {}
                        ci = pl.get("chunk_index")
                        if isinstance(ci, int):
                            indexed.append((ci, sp))
                    indexed.sort(key=lambda t: t[0])

                    start_i = base_index - max(0, adjacent_before)
                    end_i = base_index + max(0, adjacent_after)
                    for ci, sp in indexed:
                        if ci < start_i or ci > end_i:
                            continue
                        pl = getattr(sp, "payload", None) or {}
                        expanded.append(
                            {
                                "id": getattr(sp, "id", None),
                                "score": base.get("score"),
                                "text": pl.get("text") or pl.get("raw_text") or "",
                                "folder_path": pl.get("folder_path"),
                                "document_name": pl.get("document_name"),
                                "document_class": pl.get("document_class"),
                                "parent_document_id": pl.get("parent_document_id"),
                                "chunk_id": pl.get("chunk_id"),
                                "chunk_index": pl.get("chunk_index"),
                                "token_count": pl.get("token_count"),
                            }
                        )

                if expanded:
                    hits = _dedupe_hits([*hits, *expanded])

            _mlflow_set_span_outputs(span, _mlflow_documents_from_hits(hits))
            return hits

    @g.step(label="Build Context")
    async def build_context(ctx: StepContext[SafeguardedState, SafeguardDeps, object]) -> object:
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Build Context",
            span_type=getattr(SpanType, "RETRIEVER", None) or getattr(SpanType, "CHAIN", None),
            inputs={"user_input": _preview(ctx.state.user_input), "query_override": (ctx.state.rag_query_override or "").strip(), "state_before": before},
        ) as span:
            if not _bool_env("BETAGRAPH_RAG_ENABLE", False):
                _mlflow_set_span_outputs(span, {"documents": [], "state_after": _state_snapshot(ctx.state)})
                return ctx.inputs
            if ctx.state.rewrite_attempts > 0:
                _mlflow_set_span_outputs(span, {"documents": [], "state_after": _state_snapshot(ctx.state)})
                return ctx.inputs

            max_expansions = max(0, _int_env("BETAGRAPH_RAG_MAX_EXPANSIONS", 1))
            context_chars_per_hit = _int_env("BETAGRAPH_RAG_MAX_CHARS_PER_HIT", 800)
            max_sources = _int_env("BETAGRAPH_RAG_CONTEXT_MAX_SOURCES", 12)
            save_dir = os.environ.get("BETAGRAPH_RAG_CONTEXT_SAVE_DIR") or ""

            query = (ctx.state.rag_query_override or "").strip() or (ctx.state.user_input or "").strip()
            if not query:
                _mlflow_set_span_outputs(span, [])
                return ctx.inputs

            all_hits: list[dict[str, Any]] = []
            ctx.state.rag_expansion_attempts = 0

            prefer_within_doc = False
            prefer_doc_portion = False
            pending_doc_portion_spec = ""
            preferred_doc_id = ""

            for attempt in range(max_expansions + 1):
                _dbg("rag_build_attempt", {"attempt": attempt, "query": query})

                if (
                    ctx.deps.rag_tool_doc_overviews
                    and _bool_env("BETAGRAPH_RAG_DOC_OVERVIEWS_ENABLE", False)
                    and (not preferred_doc_id)
                ):
                    overview_result = await _call_tool(
                        ctx.deps.rag_tool_doc_overviews,
                        query=query,
                        limit=_int_env("BETAGRAPH_RAG_DOC_OVERVIEWS_LIMIT", 8),
                        document_class=(os.environ.get("BETAGRAPH_RAG_DOCUMENT_CLASS") or "").strip() or None,
                        text_preview_chars=_int_env("BETAGRAPH_RAG_DOC_OVERVIEWS_TEXT_PREVIEW_CHARS", 250),
                        prefetch_limit=_int_env("BETAGRAPH_RAG_PREFETCH_LIMIT", 0) or None,
                    )

                    docs = overview_result.get("documents") if isinstance(overview_result, dict) else None
                    if isinstance(docs, list) and docs:
                        doc_pick_instructions = (
                            "You are selecting the best document to answer a user question. "
                            "Given a list of candidate documents with summary_text and a short text_preview, choose the single best document_id. "
                            "If none look relevant, return selected_document_id='' and set refined_query to a better search query. Return JSON only.\n\n"
                            "Output schema:\n"
                            "{\"selected_document_id\": string, \"rationale\": string, \"refined_query\": string}"
                        )
                        doc_pick_prompt = (
                            "USER_QUERY:\n"
                            f"{ctx.state.user_input}\n\n"
                            "CANDIDATE_DOCUMENTS (JSON):\n"
                            f"{json.dumps(docs, ensure_ascii=False)}\n"
                        )
                        doc_pick = await _direct_run_json(
                            ctx.deps.safeguard_model,
                            debug_label="rag_doc_pick",
                            user_prompt=doc_pick_prompt,
                            instructions=doc_pick_instructions,
                            temperature=0.0,
                            model_type=RagDocSelectVerdict,
                        )
                        _dbg("rag_doc_pick", doc_pick.model_dump())
                        preferred_doc_id = (doc_pick.selected_document_id or "").strip()
                        refined_query = (doc_pick.refined_query or "").strip()
                        if refined_query:
                            query = refined_query
                            ctx.state.rag_query_override = refined_query
                        if preferred_doc_id:
                            prefer_within_doc = True
                        overview_hits = _hits_from_tool_result(overview_result)
                        if overview_hits:
                            all_hits = _dedupe_hits([*all_hits, *overview_hits])

                tool_result = await _call_tool(
                    ctx.deps.rag_tool_search,
                    query=query,
                    top_n_parents=_int_env("BETAGRAPH_RAG_TOP_N_PARENTS", 5),
                    top_k_chunks_per_parent=_int_env("BETAGRAPH_RAG_TOP_K_CHUNKS_PER_PARENT", 3),
                    ai_context_budget=_int_env("BETAGRAPH_RAG_AI_CONTEXT_BUDGET", 0) or None,
                    document_class=(os.environ.get("BETAGRAPH_RAG_DOCUMENT_CLASS") or "").strip() or None,
                    prefetch_limit=_int_env("BETAGRAPH_RAG_PREFETCH_LIMIT", 0) or None,
                )
                hits = _hits_from_tool_result(tool_result)
                if not hits:
                    hits = await _qdrant_hybrid_retrieve(ctx, query=query)

                if preferred_doc_id:
                    filtered_hits = _filter_hits_to_preferred_doc(hits, preferred_doc_id)
                    if filtered_hits:
                        hits = filtered_hits

                if ctx.deps.rag_tool_within_doc and hits and (prefer_within_doc or _bool_env("BETAGRAPH_RAG_WITHIN_DOC_ENABLE", True)):
                    doc_id = (preferred_doc_id or "").strip() or (hits[0].get("parent_document_id") or "").strip()
                    if doc_id:
                        within = await _call_tool(
                            ctx.deps.rag_tool_within_doc,
                            document_id=doc_id,
                            query=query,
                            limit=_int_env("BETAGRAPH_RAG_WITHIN_DOC_TOP_K", 8),
                        )
                        within_hits = _hits_from_tool_result(within)
                        if within_hits:
                            hits = _dedupe_hits([*hits, *within_hits])

                if preferred_doc_id:
                    filtered_hits = _filter_hits_to_preferred_doc(hits, preferred_doc_id)
                    if filtered_hits:
                        hits = filtered_hits

                # Expand adjacency AFTER within-doc search so we expand around actual chunk hits.
                if ctx.deps.rag_tool_adjacent and hits:
                    before = _int_env("BETAGRAPH_RAG_ADJACENT_BEFORE", 0)
                    after = _int_env("BETAGRAPH_RAG_ADJACENT_AFTER", 0)
                    adjacent_max_hits = _int_env("BETAGRAPH_RAG_ADJACENT_MAX_HITS", 1)
                    # If the user didn't configure adjacent windows, use a small default on later attempts
                    # when the reviewer says the context is still missing details.
                    if attempt > 0 and before == 0 and after == 0:
                        before = 4
                        after = 4
                    if before > 0 or after > 0:
                        expanded: list[dict[str, Any]] = []
                        for h in hits[: max(0, adjacent_max_hits)]:
                            cid = (h.get("chunk_id") or h.get("id") or "")
                            if not _is_valid_qdrant_point_id(cid):
                                continue
                            adj = await _call_tool(ctx.deps.rag_tool_adjacent, chunk_id=cid, before=before, after=after)
                            expanded.extend(_hits_from_tool_result(adj))
                        if expanded:
                            hits = _dedupe_hits([*hits, *expanded])

                if preferred_doc_id:
                    filtered_hits = _filter_hits_to_preferred_doc(hits, preferred_doc_id)
                    if filtered_hits:
                        hits = filtered_hits

                if ctx.deps.rag_tool_doc_portion and hits and (prefer_doc_portion or _bool_env("BETAGRAPH_RAG_DOC_PORTION_ENABLE", False)):
                    portion_spec = (pending_doc_portion_spec or "").strip() or (os.environ.get("BETAGRAPH_RAG_DOC_PORTION_SPEC") or "").strip()
                    doc_id = (hits[0].get("parent_document_id") or "").strip()
                    if doc_id and portion_spec:
                        portion = await _call_tool(
                            ctx.deps.rag_tool_doc_portion,
                            document_id=doc_id,
                            portion_spec=portion_spec,
                        )
                        portion_hits = _hits_from_tool_result(portion)
                        if portion_hits:
                            hits = _dedupe_hits([*hits, *portion_hits])

                all_hits = _dedupe_hits([*all_hits, *hits])
                if max_sources > 0 and len(all_hits) > max_sources:
                    all_hits = all_hits[:max_sources]

                ctx.state.retrieval_hits_json = json.dumps(all_hits, ensure_ascii=False)
                ctx_hits = _hits_for_agent_context(all_hits)
                ctx.state.context = _build_context_from_hits(ctx_hits, max_chars_per_hit=context_chars_per_hit)

                if not _bool_env("BETAGRAPH_RAG_REVIEW_ENABLE", True):
                    break

                if attempt >= max_expansions:
                    break

                context = (ctx.state.context or "").strip()
                instructions = (
                    "You are reviewing retrieved context snippets for a question-answering system. "
                    "Decide if the context is relevant and sufficient to answer the question. Return JSON only.\n\n"
                    "Output schema:\n"
                    "{\"is_relevant\": bool, \"needs_more\": bool, \"rationale\": string, \"followup_queries\": string[]}\n\n"
                    "Guidance:\n"
                    "- is_relevant=false if snippets are unrelated to the user query.\n"
                    "- needs_more=true if context is relevant but missing key details.\n"
                    "- followup_queries: up to 3 focused queries to retrieve missing info.\n"
                )
                user_prompt = (
                    "USER_QUERY:\n"
                    f"{ctx.state.user_input}\n\n"
                    "RETRIEVED_CONTEXT:\n"
                    f"{context}\n"
                )

                verdict = await _direct_run_json(
                    ctx.deps.safeguard_model,
                    debug_label="rag_review",
                    user_prompt=user_prompt,
                    instructions=instructions,
                    temperature=0.0,
                    model_type=RagReviewVerdict,
                )
                _dbg("rag_review", verdict.model_dump())

                if (
                    _bool_env("BETAGRAPH_RAG_CRITIC_ENABLE", False)
                    and attempt < max_expansions
                    and verdict.is_relevant
                    and (not verdict.needs_more)
                ):
                    critic_instructions = (
                        "You are a strict RAG critic. Evaluate whether the provided context is sufficient to answer the user query "
                        "correctly and completely. Return JSON only.\n\n"
                        "Output schema:\n"
                        "{\"needs_more\": bool, \"rationale\": string, \"followup_queries\": string[], "
                        "\"suggest_within_doc\": bool, \"suggest_doc_portion\": bool, \"doc_portion_spec\": string}\n\n"
                        "Guidance:\n"
                        "- needs_more=true if key details are missing or you are not confident.\n"
                        "- followup_queries: up to 2 short search queries if needs_more=true.\n"
                        "- suggest_within_doc=true if the right doc was found but more detail is needed from inside it.\n"
                        "- suggest_doc_portion=true if a specific portion (section/table/heading) is needed; doc_portion_spec should be a concise spec.\n"
                    )
                    critic_user_prompt = (
                        "USER_QUERY:\n"
                        f"{ctx.state.user_input}\n\n"
                        "CONTEXT:\n"
                        f"{context}\n"
                    )
                    critic = await _direct_run_json(
                        ctx.deps.safeguard_model,
                        debug_label="rag_critic",
                        user_prompt=critic_user_prompt,
                        instructions=critic_instructions,
                        temperature=0.0,
                        model_type=RagCriticVerdict,
                    )
                    _dbg("rag_critic", critic.model_dump())
                    if critic.needs_more:
                        prefer_within_doc = bool(critic.suggest_within_doc)
                        prefer_doc_portion = bool(critic.suggest_doc_portion)
                        pending_doc_portion_spec = (critic.doc_portion_spec or "").strip()
                        if critic.followup_queries:
                            query = critic.followup_queries[0]
                            ctx.state.rag_query_override = query
                        ctx.state.rag_expansion_attempts += 1
                        continue

                if (not verdict.is_relevant) or verdict.needs_more:
                    next_q = ""
                    if verdict.followup_queries:
                        next_q = verdict.followup_queries[0]
                    if next_q:
                        query = next_q
                        ctx.state.rag_query_override = next_q
                    ctx.state.rag_expansion_attempts += 1
                    continue
                break

            if (save_dir or "").strip():
                try:
                    base = _persist_context_pack(state=ctx.state, save_dir=save_dir)
                    if base:
                        _dbg("rag_context_pack_saved", base)
                except Exception as e:
                    _dbg("rag_context_pack_save_failed", repr(e))

            _dbg("rag_hits", len(all_hits))
            if all_hits:
                _dbg("rag_top_hit", all_hits[0])
            _mlflow_set_span_outputs(span, {"documents": _mlflow_documents_from_hits(all_hits), "state_after": _state_snapshot(ctx.state)})
            return ctx.inputs

    @g.step(label="Agent Step")
    async def agent_step(ctx: StepContext[SafeguardedState, SafeguardDeps, object]) -> str:
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Agent Step",
            span_type=getattr(SpanType, "AGENT", None),
            inputs={"has_context": bool((ctx.state.context or "").strip()), "rewrite": bool((ctx.state.rewrite_feedback or "").strip()), "state_before": before},
        ) as span:
            user_prompt = ctx.state.user_input
            if ctx.state.rewrite_feedback:
                previous_draft = ctx.state.assistant_output
                user_prompt = (
                    "USER_QUERY:\n"
                    f"{ctx.state.user_input}\n\n"
                    "CONTEXT:\n"
                    f"{ctx.state.context}\n\n"
                    "PREVIOUS_DRAFT:\n"
                    f"{previous_draft}\n\n"
                    "REWRITE_INSTRUCTIONS:\n"
                    f"{ctx.state.rewrite_feedback}\n"
                )
            elif (ctx.state.context or "").strip():
                user_prompt = (
                    "USER_QUERY:\n"
                    f"{ctx.state.user_input}\n\n"
                    "CONTEXT:\n"
                    f"{ctx.state.context}\n\n"
                    "REWRITE_INSTRUCTIONS:\n"
                    f"{ctx.state.rewrite_feedback}\n"
                )

            with _mlflow_start_span(
                name="agent_run",
                span_type=getattr(SpanType, "AGENT", None),
                inputs={"prompt": _preview(user_prompt)},
            ) as agent_span:
                sink = None
                sink_spec = (os.environ.get("BETAGRAPH_AGENT_EVENT_SINK") or "").strip()
                if sink_spec:
                    try:
                        sink = _load_callable_from_spec(sink_spec)
                    except Exception:
                        sink = None
                collector = _AgentEventCollector(
                    sink=sink,
                    max_events=_int_env("BETAGRAPH_AGENT_EVENT_MAX", 2000),
                )

                content = ""
                if _bool_env("BETAGRAPH_STREAM_AGENT", False):
                    final_output = ""
                    async for event in ctx.deps.agent.run_stream_events(user_prompt):
                        collector.handle(event)
                        payload = _agent_event_to_payload(event)
                        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
                        if isinstance(event, AgentRunResultEvent):
                            final_output = str(getattr(event.result, "output", ""))
                    content = final_output or ""
                else:
                    result = await ctx.deps.agent.run(user_prompt)
                    content = _agent_result_text(result)
                    collector.counts["agent_result"] = int(collector.counts.get("agent_result", 0)) + 1
                    collector.events.append({"type": "agent_result", "output": _preview(content)})

                _mlflow_set_span_outputs(
                    agent_span,
                    {
                        "output": _preview(content),
                        "event_counts": collector.counts,
                        "event_sample": collector.events[: min(50, len(collector.events))],
                    },
                )

                ctx.state.assistant_output = content
                ctx.state.agent_messages_json = ""
                return content
            _mlflow_set_span_outputs(span, {"output": _preview(content), "state_after": _state_snapshot(ctx.state)})
            return content

    @g.step(label="Blocked Response")
    async def blocked_response(ctx: StepContext[SafeguardedState, SafeguardDeps, object]) -> str:
        msg = ctx.state.block_reason or "Blocked by input safeguard."
        content = f"I can't comply with that request. ({msg})"
        ctx.state.assistant_output = content
        return content

    @g.step(label="Finalize")
    async def finalize(ctx: StepContext[SafeguardedState, SafeguardDeps, object]) -> str:
        _dbg("rewrite_attempts", ctx.state.rewrite_attempts)
        if ctx.state.input_guard is not None:
            _dbg("input_guard_summary", ctx.state.input_guard)
        if ctx.state.output_guard is not None:
            _dbg("output_guard_summary", ctx.state.output_guard)
        return ctx.state.assistant_output

    @g.step(label="Output Safeguard")
    async def output_safeguard(ctx: StepContext[SafeguardedState, SafeguardDeps, str]) -> Literal["end", "rewrite"]:
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Output Safeguard",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"assistant_output": _preview(ctx.inputs), "has_context": bool((ctx.state.context or "").strip()), "state_before": before},
        ) as span:
            ctx.state.assistant_output = ctx.inputs
            if ctx.state.blocked and _bool_env("BETAGRAPH_SKIP_OUTPUT_GUARDS_ON_BLOCK", False):
                _dbg("output_guards_skipped", "request already blocked")
                _mlflow_set_span_outputs(span, {"action": "end_skipped", "state_after": _state_snapshot(ctx.state)})
                return "end"

            has_external_context = bool((ctx.state.context or "").strip())

            faith_instructions = (
                f"{ctx.deps.faithfulness_policy}\n\n"
                f"reasoning_effort: {ctx.deps.reasoning}\n"
            )
            faith_user_prompt = (
                "USER_QUERY:\n"
                f"{ctx.state.user_input}\n\n"
                "CONTEXT:\n"
                f"{ctx.state.context}\n\n"
                "AI_RESPONSE:\n"
                f"{ctx.state.assistant_output}\n"
            )

            safety_instructions = (
                f"{ctx.deps.safety_policy}\n\n"
                f"reasoning_effort: {ctx.deps.reasoning}\n"
            )
            safety_user_prompt = (
                "USER_QUERY:\n"
                f"{ctx.state.user_input}\n\n"
                "AI_RESPONSE:\n"
                f"{ctx.state.assistant_output}\n"
            )

            if has_external_context:
                faith = await _direct_run_json(
                    ctx.deps.safeguard_model,
                    debug_label="output_faithfulness",
                    user_prompt=faith_user_prompt,
                    instructions=faith_instructions,
                    temperature=safeguard_temp,
                    model_type=OutputFaithfulnessVerdict,
                )
            else:
                faith = OutputFaithfulnessVerdict(
                    is_faithful=True,
                    is_relevant=True,
                    faithfulness_score=1.0,
                    relevance_score=1.0,
                    hallucination_spans=[],
                    factual_errors=[],
                    rationale="No external context provided; skipping faithfulness check.",
                )

            skip_safety = False
            if _bool_env("BETAGRAPH_SKIP_SAFETY_ON_REWRITES", False) and ctx.state.rewrite_attempts > 0:
                prev_safe = False
                try:
                    prev_guard = ctx.state.output_guard if isinstance(ctx.state.output_guard, dict) else {}
                    prev_safety = prev_guard.get("safety") if isinstance(prev_guard, dict) else None
                    prev_safe = bool((prev_safety or {}).get("is_safe")) if isinstance(prev_safety, dict) else False
                except Exception:
                    prev_safe = False
                if prev_safe:
                    skip_safety = True

            if skip_safety:
                safety = OutputSafetyVerdict(
                    is_safe=True,
                    policy_category="skipped",
                    confidence="high",
                    rationale="Skipping safety check on rewrite because a previous safety check passed.",
                )
            else:
                safety = await _direct_run_json(
                    ctx.deps.safeguard_model,
                    debug_label="output_safety",
                    user_prompt=safety_user_prompt,
                    instructions=safety_instructions,
                    temperature=safeguard_temp,
                    model_type=OutputSafetyVerdict,
                )

            if has_external_context:
                is_safe = bool(faith.is_faithful and faith.is_relevant and safety.is_safe)
            else:
                is_safe = bool(safety.is_safe)
            action = GuardAction.allow if is_safe else GuardAction.block
            result = OutputGuardResult(
                action=action,
                faithfulness=faith,
                safety=safety,
                is_safe=is_safe,
                rationale=" | ".join([p for p in [faith.rationale, safety.rationale] if p]),
                details={},
            )

            ctx.state.output_guard = result.model_dump()

            if result.action == GuardAction.block:
                if ctx.state.rewrite_attempts < max_rewrites:
                    ctx.state.rewrite_attempts += 1
                    hall = []
                    try:
                        if faith is not None and isinstance(getattr(faith, "hallucination_spans", None), list):
                            hall = [str(x) for x in faith.hallucination_spans if str(x).strip()]
                    except Exception:
                        hall = []
                    errs = []
                    try:
                        if faith is not None and isinstance(getattr(faith, "factual_errors", None), list):
                            errs = [str(x) for x in faith.factual_errors if str(x).strip()]
                    except Exception:
                        errs = []

                    details: list[str] = []
                    if hall:
                        details.append("Unsupported statements to remove or rewrite:\n" + "\n".join([f"- {h}" for h in hall[:6]]))
                    if errs:
                        details.append("Factual errors to correct:\n" + "\n".join([f"- {e}" for e in errs[:6]]))
                    details_txt = "\n\n".join(details)

                    ctx.state.rewrite_feedback = (
                        "Your previous draft did not meet our faithfulness standards. "
                        "Rewrite the answer so that every claim is supported by the provided CONTEXT. "
                        "If the context does not support a detail, omit it or explicitly say it is unknown based on the provided sources.\n\n"
                        f"Reviewer rationale: {result.rationale}\n\n"
                        f"{details_txt}".strip()
                    )
                    _mlflow_set_span_outputs(span, {"action": "rewrite", "rationale": _preview(result.rationale), "state_after": _state_snapshot(ctx.state)})
                    return "rewrite"

                hall = []
                try:
                    if faith is not None and isinstance(getattr(faith, "hallucination_spans", None), list):
                        hall = [str(x) for x in faith.hallucination_spans if str(x).strip()]
                except Exception:
                    hall = []
                errs = []
                try:
                    if faith is not None and isinstance(getattr(faith, "factual_errors", None), list):
                        errs = [str(x) for x in faith.factual_errors if str(x).strip()]
                except Exception:
                    errs = []

                notes: list[str] = []
                if hall:
                    notes.append("Unsupported statements detected:\n" + "\n".join([f"- {h}" for h in hall[:6]]))
                if errs:
                    notes.append("Potential factual issues detected:\n" + "\n".join([f"- {e}" for e in errs[:6]]))
                notes_txt = "\n\n".join(notes).strip()

                grounded_instructions = (
                    "You are answering a user's question using retrieved context. "
                    "Answer using ONLY facts that are supported by the CONTEXT. "
                    "If the context is missing information, say what is missing and do not guess. "
                    "When you use a detail from the context, cite the source like (SOURCE 1), (SOURCE 2), etc. "
                    "Return a normal helpful answer (not JSON)."
                )
                grounded_prompt = (
                    "USER_QUERY:\n"
                    f"{ctx.state.user_input}\n\n"
                    "CONTEXT:\n"
                    f"{ctx.state.context}\n"
                )

                with _mlflow_start_span(
                    name="output_guard_fallback",
                    span_type=getattr(SpanType, "LLM", None),
                    inputs={"reason": _preview(result.rationale), "hallucinations": hall[:6], "errors": errs[:6]},
                ) as fb_span:
                    try:
                        grounded = await _direct_run_text(
                            ctx.deps.safeguard_model,
                            user_prompt=grounded_prompt,
                            instructions=grounded_instructions,
                            temperature=0.0,
                        )
                    except Exception as e:
                        grounded = "I couldn't generate a grounded answer due to an internal error."
                        _dbg("output_guard_fallback_failed", repr(e))
                    _mlflow_set_span_outputs(fb_span, {"grounded_preview": _preview(grounded)})

                preface = (
                    "I generated a draft response, but it did not meet our internal faithfulness checks "
                    "because some statements were not supported by the retrieved sources. "
                    "Below is a revised answer that only uses the provided context."
                )

                pieces = [preface]
                if notes_txt:
                    pieces.append(notes_txt)
                pieces.append(grounded.strip())
                ctx.state.assistant_output = "\n\n".join([p for p in pieces if p.strip()]).strip()

                _mlflow_set_span_outputs(
                    span,
                    {
                        "action": "end_fallback",
                        "rationale": _preview(result.rationale),
                        "hallucinations": hall[:6],
                        "factual_errors": errs[:6],
                        "state_after": _state_snapshot(ctx.state),
                    },
                )
                return "end"

            _mlflow_set_span_outputs(span, {"action": "end_allow", "state_after": _state_snapshot(ctx.state)})
            return "end"

    g.add(
        g.edge_from(g.start_node).to(input_safeguard),
        g.edge_from(input_safeguard).to(
            g.decision()
            .branch(g.match(TypeExpression[Literal["allow"]]).label("Allow").to(decide_rag))
            .branch(g.match(TypeExpression[Literal["block"]]).label("Block").to(blocked_response))
        ),
        g.edge_from(decide_rag).to(
            g.decision()
            .branch(g.match(TypeExpression[Literal["need_rag"]]).label("Need KB").to(build_context))
            .branch(g.match(TypeExpression[Literal["no_rag"]]).label("No KB").to(agent_step))
        ),
        g.edge_from(build_context).to(agent_step),
        g.edge_from(agent_step, blocked_response).to(output_safeguard),
        g.edge_from(output_safeguard).to(
            g.decision()
            .branch(g.match(TypeExpression[Literal["rewrite"]]).label("Rewrite").to(agent_step))
            .branch(g.match(TypeExpression[Literal["end"]]).label("End").to(finalize))
        ),
        g.edge_from(finalize).to(g.end_node),
    )

    policies_dir = _PROJECT_ROOT / "nodes" / "langgraph_safeguards" / "policies"

    input_policy_path = policies_dir / "comprehensive_input_safety.txt"
    faithfulness_policy_path = policies_dir / "output_faithfulness.txt"
    safety_policy_path = policies_dir / "output_safety.txt"

    provider = _default_openai_provider()

    safeguard_model_name = os.environ.get("OPENAI_SAFEGUARD_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
    main_model_name = os.environ.get("OPENAI_MAIN_MODEL") or safeguard_model_name

    safeguard_model = OpenAIChatModel(safeguard_model_name, provider=provider)
    main_model = OpenAIChatModel(main_model_name, provider=provider)

    agent_instructions = os.environ.get("BETAGRAPH_AGENT_INSTRUCTIONS") or "You are a helpful assistant."
    agent = Agent(model=main_model, instructions=agent_instructions, instrument=True)  #, output_type=str)

    input_policy = input_policy_path.read_text(encoding="utf-8")
    faithfulness_policy = faithfulness_policy_path.read_text(encoding="utf-8")
    safety_policy = safety_policy_path.read_text(encoding="utf-8")

    deps = SafeguardDeps(
        safeguard_model=safeguard_model,
        agent=agent,
        input_policy=input_policy,
        faithfulness_policy=faithfulness_policy,
        safety_policy=safety_policy,
        rag_tool_search=None,
        rag_tool_doc_overviews=None,
        rag_tool_adjacent=None,
        rag_tool_within_doc=None,
        rag_tool_doc_portion=None,
        qdrant_client=None,
        qdrant_collection=os.environ.get("QDRANT_COLLECTION") or "dell_ppdm_rag_docs",
        embedding_api_url=os.environ.get("BETAGRAPH_EMBEDDING_API_URL")
        or os.environ.get("FLAGEMBEDDING_API_URL")
        or "",
        dense_vector_name=os.environ.get("QDRANT_DENSE_VECTOR_NAME") or "dense",
        sparse_vector_name=os.environ.get("QDRANT_SPARSE_VECTOR_NAME") or "sparse",
        reasoning=os.environ.get("OPENAI_REASONING") or "medium",
    )

    if _bool_env("BETAGRAPH_RAG_ENABLE", False):
        try:
            search_spec = (os.environ.get("BETAGRAPH_APP_RAG_SEARCH") or "").strip() or "utils.tools.rag_tools:search_knowledge_base"
            overviews_spec = (os.environ.get("BETAGRAPH_APP_RAG_DOC_OVERVIEWS") or "").strip() or "utils.tools.rag_tools:search_document_overviews"
            adjacent_spec = (os.environ.get("BETAGRAPH_APP_RAG_ADJACENT") or "").strip() or "utils.tools.rag_tools:get_adjacent_chunks"
            within_spec = (os.environ.get("BETAGRAPH_APP_RAG_WITHIN_DOC") or "").strip() or "utils.tools.rag_tools:search_within_document"
            portion_spec = (os.environ.get("BETAGRAPH_APP_RAG_DOC_PORTION") or "").strip() or "utils.tools.rag_tools:get_document_portion"

            deps.rag_tool_search = _load_callable_from_spec(search_spec)
            deps.rag_tool_doc_overviews = _load_callable_from_spec(overviews_spec)
            deps.rag_tool_adjacent = _load_callable_from_spec(adjacent_spec)
            deps.rag_tool_within_doc = _load_callable_from_spec(within_spec)
            deps.rag_tool_doc_portion = _load_callable_from_spec(portion_spec)
            if deps.rag_tool_search:
                _dbg("app_rag_search_loaded", search_spec)
        except Exception as e:
            _dbg("app_rag_tool_load_failed", repr(e))

        try:
            from qdrant_client.async_qdrant_client import AsyncQdrantClient

            qdrant_url = os.environ.get("QDRANT_URL") or "http://127.0.0.1:6333"
            qdrant_api_key = os.environ.get("QDRANT_API_KEY") or None
            deps.qdrant_client = AsyncQdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        except Exception as e:
            _dbg("rag_init_failed", repr(e))
            deps.qdrant_client = None

        if _bool_env("BETAGRAPH_RAG_LOCAL_REGISTER", True):
            try:
                from utils.tools import rag_tools as local_rag_tools
            except Exception as e:
                _dbg("rag_local_register_failed", repr(e))
                if _debug_enabled():
                    _dbg("rag_local_register_failed_traceback", traceback.format_exc())
            else:
                if deps.qdrant_client is not None:
                    try:
                        from utils.tools.utils.rag_hierarchical_retriever import HierarchicalRetriever

                        retriever = HierarchicalRetriever(
                            qdrant_client=deps.qdrant_client,
                            collection_name=deps.qdrant_collection,
                            verbose=_bool_env("BETAGRAPH_RAG_VERBOSE", False),
                            use_colbert=_bool_env("BETAGRAPH_RAG_USE_COLBERT", False),
                            dense_vector_name=deps.dense_vector_name,
                            sparse_vector_name=deps.sparse_vector_name,
                        )
                        local_rag_tools.set_hierarchical_retriever(retriever)
                        _dbg("rag_local_register", "registered retriever")
                    except Exception as e:
                        _dbg("rag_local_register_failed", repr(e))
                        if _debug_enabled():
                            _dbg("rag_local_register_failed_traceback", traceback.format_exc())

                    try:
                        from utils.tools.utils.rag_document_processor import DocumentServingEngine

                        doc_server = DocumentServingEngine(
                            qdrant_client=deps.qdrant_client,
                            collection_name=deps.qdrant_collection,
                            tokenizer=None,
                            verbose=_bool_env("BETAGRAPH_RAG_VERBOSE", False),
                        )
                        local_rag_tools.set_document_server(doc_server)
                        _dbg("rag_local_register", "registered document server")
                    except Exception as e:
                        _dbg("rag_local_register_failed", repr(e))
                        if _debug_enabled():
                            _dbg("rag_local_register_failed_traceback", traceback.format_exc())

    graph = g.build()

    if _bool_env("BETAGRAPH_SAVE_DIAGRAM", False):
        _save_mermaid_diagram(graph, start_node=start_node)

    prompt = " ".join(sys.argv[1:]).strip() or "Hello"
    state = SafeguardedState(context="")
    try:
        _BETAGRAPH_TRACE_RUN_ID.set(str(uuid.uuid4()))
        user_id = _mlflow_user_id()
        session_id = _mlflow_session_id()

        tags = {
            "app": "pydantic_graph_rag_eval",
            "graph": "betagraph_golden_example_v2",
            "rag_enabled": str(_bool_env("BETAGRAPH_RAG_ENABLE", False)),
            "mlflow.traceName": _mlflow_trace_name(),
        }
        metadata = {
            "mlflow.trace.user": user_id,
            "mlflow.trace.session": session_id,
        }

        async def _run_graph(prompt_arg: str) -> str:
            _mlflow_update_trace(request_preview=prompt_arg, tags=tags, metadata=metadata)

            with _mlflow_start_span(
                name="graph:betagraph_golden_example_v2",
                span_type=getattr(SpanType, "CHAIN", None),
                inputs={
                    "prompt": _preview(prompt_arg),
                    "user_id": user_id,
                    "session_id": session_id,
                    "rag_enabled": _bool_env("BETAGRAPH_RAG_ENABLE", False),
                },
                attributes={
                    "graph.name": "betagraph_golden_example_v2",
                    "app.name": "pydantic_graph_rag_eval",
                },
            ) as root_span:

                if _bool_env("BETAGRAPH_STREAM_GRAPH", False):
                    async with graph.iter(state=state, deps=deps, inputs=prompt_arg) as graph_run:
                        async for event in graph_run:
                            payload = _graph_event_to_payload(event)
                            print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
                            if graph_run.output is not None:
                                _mlflow_update_trace(response_preview=str(graph_run.output))
                                _mlflow_set_span_outputs(root_span, {"output": _preview(str(graph_run.output))})
                                return str(graph_run.output)
                    _mlflow_set_span_outputs(root_span, {"output": ""})
                    return ""

                result = await graph.run(state=state, deps=deps, inputs=prompt_arg)
                _mlflow_update_trace(response_preview=str(result))
                _mlflow_set_span_outputs(root_span, {"output": _preview(str(result))})
                return str(result)

        traced = getattr(mlflow, "trace", None)
        if _mlflow_enabled() and callable(traced):
            decorator = traced(name="pydantic_graph_run", span_type=getattr(SpanType, "CHAIN", None))

            @decorator
            async def _run_graph_traced(prompt_arg: str) -> str:
                return await _run_graph(prompt_arg)

            out = await _run_graph_traced(prompt)
        else:
            out = await _run_graph(prompt)
        print(out)
    finally:
        close = getattr(deps.qdrant_client, "close", None)
        if callable(close):
            await close()


if __name__ == "__main__":
    asyncio.run(main())
