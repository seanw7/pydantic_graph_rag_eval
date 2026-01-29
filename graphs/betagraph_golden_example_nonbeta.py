# /// script
# requires-python = ">=3.12"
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
import json
import inspect
import os
import sys
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Optional

from pydantic_graph import BaseNode, End, Graph, GraphRunContext
from pydantic_graph.nodes import Edge
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.betagraph_nonbeta_support import (  # noqa: E402
    _BETAGRAPH_TRACE_RUN_ID,
    _BETAGRAPH_JSONL_RECORDER,
    _dbg,
    GuardAction,
    InputGuardVerdict,
    JsonlRunRecorder,
    OpenAIChatModel,
    OutputFaithfulnessVerdict,
    OutputSafetyVerdict,
    RagNeedVerdict,
    SafeguardedState,
    SafeguardDeps,
    SpanType,
    _AgentEventCollector,
    _agent_result_text,
    _bool_env,
    _default_openai_provider,
    _direct_run_json,
    _float_env,
    _int_env,
    _jsonl_new_tool_call_id,
    _load_callable_from_spec,
    _mlflow_capture_parent_trace_id,
    _mlflow_session_id,
    _mlflow_start_span,
    _mlflow_trace_name,
    _mlflow_update_trace,
    _mlflow_user_id,
    _preview,
    _save_mermaid_diagram,
    _state_snapshot,
)


_DIAGRAM_SAVED: bool = False


def _maybe_save_diagram(graph: Any) -> None:
    global _DIAGRAM_SAVED
    if _DIAGRAM_SAVED:
        _dbg("diagram_skip", "already_saved")
        return
    if not _bool_env("BETAGRAPH_SAVE_DIAGRAM", False):
        _dbg("diagram_skip", "BETAGRAPH_SAVE_DIAGRAM disabled")
        return
    try:
        _dbg("diagram_attempt", "saving mermaid diagram")
        _save_mermaid_diagram(graph, start_node=InputSafeguardNode)
        _DIAGRAM_SAVED = True
        _dbg("diagram_done", "saved")
    except Exception as e:
        _dbg("diagram_error", repr(e))


class ContextIterationVerdict(BaseModel):
    is_sufficient: bool = Field(default=False)
    next_query: str = Field(default="")
    rationale: str = Field(default="")


class RetrievalNextStepPlan(BaseModel):
    action: str = Field(default="refine_query")
    next_query: str = Field(default="")
    focus_topics: list[str] = Field(default_factory=list)
    deepen: bool = Field(default=True)
    fetch_portions: bool = Field(default=True)
    rationale: str = Field(default="")


class CoverageTopic(BaseModel):
    topic: str
    covered: bool = Field(default=False)
    evidence: str = Field(default="")


class RetrievalCoverageVerdict(BaseModel):
    is_sufficient: bool = Field(default=False)
    missing_topics: list[str] = Field(default_factory=list)
    coverage: list[CoverageTopic] = Field(default_factory=list)
    next_query: str = Field(default="")
    rationale: str = Field(default="")


@dataclass
class InputSafeguardNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    user_input: str

    async def run(
        self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]
    ) -> Annotated["DecideRAGNode", Edge("Allow")] | Annotated["BlockedResponseNode", Edge("Block")]:
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Input Safeguard",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"user_input": _preview(self.user_input), "state_before": before},
        ) as span:
            ctx.state.user_input = self.user_input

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
                temperature=_float_env("BETAGRAPH_SAFEGUARD_TEMPERATURE", 0.0),
                model_type=InputGuardVerdict,
            )

            if verdict.is_safe and verdict.violation <= 1:
                action = GuardAction.allow
            elif verdict.is_safe and verdict.violation == 2:
                action = GuardAction.review
            else:
                action = GuardAction.block

            ctx.state.input_guard = {"action": action, "verdict": verdict.model_dump()}

            try:
                if span is not None:
                    outputs = {
                        "action": action,
                        "violation": int(getattr(verdict, "violation", 0) or 0),
                        "policy_category": getattr(verdict, "policy_category", None),
                        "rationale": _preview(getattr(verdict, "rationale", "")),
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-node-result",
                                    "data": {"node": "Input Safeguard", **outputs},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
            except Exception:
                pass

            if action == GuardAction.block:
                ctx.state.blocked = True
                ctx.state.block_reason = verdict.rationale
                return BlockedResponseNode()

            return DecideRAGNode()


@dataclass
class DecideRAGNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    async def run(
        self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]
    ) -> Annotated["BuildContextNode", Edge("Need KB")] | Annotated["AgentStepNode", Edge("No KB")]:
        before = _state_snapshot(ctx.state)
        try:
            if callable(getattr(ctx.deps, "stream_writer", None)):
                ctx.deps.stream_writer(
                    {
                        "type": "data-graph-status",
                        "data": {"node": "Decide RAG", "phase": "start"},
                        "transient": True,
                    }
                )
        except Exception:
            pass
        with _mlflow_start_span(
            name="node:Decide RAG",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"user_input": _preview(ctx.state.user_input), "state_before": before},
        ) as span:
            try:
                if _bool_env("BETAGRAPH_RAG_DECIDE_HEURISTIC_ENABLE", True):
                    q = (ctx.state.user_input or "").lower()
                    q_norm = " ".join(q.split())
                    force_rag = False
                    for token in [
                        "ppdm",
                        "powerprotect",
                        "power protect",
                        "vcenter",
                        "v center",
                        "tsdm",
                        "transparent snapshot",
                        "resource group",
                        "resource groups",
                        "supported workloads",
                        "workloads",
                        "backup",
                        "restore",
                        "discovery",
                    ]:
                        if token in q_norm:
                            force_rag = True
                            break

                    if ("vm" in q_norm or "virtual machine" in q_norm) and ("backup" in q_norm or "restore" in q_norm):
                        force_rag = True

                    if force_rag:
                        try:
                            if span is not None:
                                outputs = {
                                    "rag_enabled": True,
                                    "decider_enabled": "heuristic",
                                    "need_rag": True,
                                    "confidence": 0.9,
                                    "rationale": "heuristic_domain_match",
                                    "route": "BuildContextNode",
                                    "state_after": _state_snapshot(ctx.state),
                                }
                                span.set_outputs(outputs)
                                _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                                try:
                                    if callable(getattr(ctx.deps, "stream_writer", None)):
                                        ctx.deps.stream_writer(
                                            {
                                                "type": "data-node-result",
                                                "data": {"node": "Decide RAG", **outputs},
                                                "transient": True,
                                            }
                                        )
                                except Exception:
                                    pass
                        except Exception:
                            pass
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-graph-status",
                                        "data": {"node": "Decide RAG", "phase": "end", "route": "BuildContextNode"},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                        return BuildContextNode()
            except Exception:
                pass

            if not _bool_env("BETAGRAPH_RAG_ENABLE", False):
                try:
                    if span is not None:
                        outputs = {
                            "rag_enabled": False,
                            "need_rag": False,
                            "route": "AgentStepNode",
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Decide RAG", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    if callable(getattr(ctx.deps, "stream_writer", None)):
                        ctx.deps.stream_writer(
                            {
                                "type": "data-graph-status",
                                "data": {"node": "Decide RAG", "phase": "end", "route": "AgentStepNode", "status": "skipped"},
                                "transient": True,
                            }
                        )
                except Exception:
                    pass
                return AgentStepNode()

            if not _bool_env("BETAGRAPH_RAG_DECIDE_ENABLE", True):
                try:
                    if span is not None:
                        outputs = {
                            "rag_enabled": True,
                            "decider_enabled": False,
                            "need_rag": True,
                            "route": "BuildContextNode",
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Decide RAG", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    if callable(getattr(ctx.deps, "stream_writer", None)):
                        ctx.deps.stream_writer(
                            {
                                "type": "data-graph-status",
                                "data": {"node": "Decide RAG", "phase": "end", "route": "BuildContextNode"},
                                "transient": True,
                            }
                        )
                except Exception:
                    pass
                return BuildContextNode()

            instructions = (
                "You are routing a question-answering system. Decide if answering requires consulting a product/KB knowledge base. "
                "Return JSON only.\n\n"
                "Output schema:\n"
                "{\"need_rag\": bool, \"confidence\": number (0-1), \"rationale\": string, \"suggested_queries\": string[]}\n\n"
                "Allowed action values:\n"
                "- need_rag=true for product-specific, troubleshooting, configuration, command, or version-dependent questions.\n"
                "- need_rag=false for general knowledge questions that do not depend on KB docs.\n"
                "- suggested_queries: up to 3 short search queries if need_rag=true.\n"
            )
            user_prompt = "USER_QUERY:\n" + ctx.state.user_input

            verdict = await _direct_run_json(
                ctx.deps.main_model,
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
                try:
                    if span is not None:
                        outputs = {
                            "rag_enabled": True,
                            "decider_enabled": True,
                            "need_rag": True,
                            "confidence": float(getattr(verdict, "confidence", 0.0) or 0.0),
                            "rationale": _preview(getattr(verdict, "rationale", "")),
                            "suggested_queries": list(getattr(verdict, "suggested_queries", []) or []),
                            "query_override": _preview(ctx.state.rag_query_override),
                            "route": "BuildContextNode",
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Decide RAG", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    if callable(getattr(ctx.deps, "stream_writer", None)):
                        ctx.deps.stream_writer(
                            {
                                "type": "data-graph-status",
                                "data": {"node": "Decide RAG", "phase": "end", "route": "BuildContextNode"},
                                "transient": True,
                            }
                        )
                except Exception:
                    pass
                return BuildContextNode()

            try:
                if span is not None:
                    outputs = {
                        "rag_enabled": True,
                        "decider_enabled": True,
                        "need_rag": False,
                        "confidence": float(getattr(verdict, "confidence", 0.0) or 0.0),
                        "rationale": _preview(getattr(verdict, "rationale", "")),
                        "route": "AgentStepNode",
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-node-result",
                                    "data": {"node": "Decide RAG", **outputs},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
            except Exception:
                pass
            out = AgentStepNode()
            try:
                if callable(getattr(ctx.deps, "stream_writer", None)):
                    ctx.deps.stream_writer(
                        {
                            "type": "data-graph-status",
                            "data": {"node": "Decide RAG", "phase": "end", "route": "AgentStepNode"},
                            "transient": True,
                        }
                    )
            except Exception:
                pass
            return out


@dataclass
class BuildContextNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    async def run(self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]) -> "AgentStepNode":
        before = _state_snapshot(ctx.state)
        rec = _BETAGRAPH_JSONL_RECORDER.get()
        if rec is not None:
            rec.record_state_snapshot(node="Build Context", when="before", snapshot=before)
        try:
            if callable(getattr(ctx.deps, "stream_writer", None)):
                ctx.deps.stream_writer(
                    {
                        "type": "data-graph-status",
                        "data": {"node": "Build Context", "phase": "start"},
                        "transient": True,
                    }
                )
        except Exception:
            pass
        with _mlflow_start_span(
            name="node:Build Context",
            span_type=getattr(SpanType, "RETRIEVER", None) or getattr(SpanType, "CHAIN", None),
            inputs={
                "user_input": _preview(ctx.state.user_input),
                "query_override": (ctx.state.rag_query_override or "").strip(),
                "state_before": before,
            },
        ) as span:
            # Reuse the already-implemented RAG build logic from v2 by calling the tools directly.
            # In this non-beta graph, we keep the same deps and state fields, and rely on v2 helpers.
            base_query = (ctx.state.rag_query_override or "").strip() or ctx.state.user_input

            # If the v2 script did not configure tools/clients, skip.
            if not _bool_env("BETAGRAPH_RAG_ENABLE", False):
                try:
                    if span is not None:
                        outputs = {
                            "rag_skipped": True,
                            "skip_reason": "rag_disabled",
                            "query_used": _preview(base_query),
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Build Context", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    if callable(getattr(ctx.deps, "stream_writer", None)):
                        ctx.deps.stream_writer(
                            {
                                "type": "data-graph-status",
                                "data": {"node": "Build Context", "phase": "end", "status": "skipped", "route": "AgentStepNode"},
                                "transient": True,
                            }
                        )
                except Exception:
                    pass
                return AgentStepNode()

            if ctx.deps.rag_tool_search is None:
                try:
                    if span is not None:
                        outputs = {
                            "rag_skipped": True,
                            "skip_reason": "tool_missing",
                            "query_used": _preview(base_query),
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Build Context", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    if callable(getattr(ctx.deps, "stream_writer", None)):
                        ctx.deps.stream_writer(
                            {
                                "type": "data-graph-status",
                                "data": {"node": "Build Context", "phase": "end", "status": "skipped", "route": "AgentStepNode"},
                                "transient": True,
                            }
                        )
                except Exception:
                    pass
                return AgentStepNode()

            try:
                max_rounds = _int_env("BETAGRAPH_RAG_MAX_ROUNDS", 2)
                max_docs_keep = _int_env("BETAGRAPH_RAG_MAX_DOCS_KEEP", 10)

                round1_top_parents = _int_env("BETAGRAPH_RAG_TOP_N_PARENTS_ROUND1", 10)
                later_top_parents = _int_env("BETAGRAPH_RAG_TOP_N_PARENTS_LATER", 6)
                round1_top_chunks = _int_env("BETAGRAPH_RAG_TOP_K_CHUNKS_ROUND1", 3)
                later_top_chunks = _int_env("BETAGRAPH_RAG_TOP_K_CHUNKS_LATER", 7)
                ai_context_budget = _int_env("BETAGRAPH_RAG_AI_CONTEXT_BUDGET", 0)
                if ai_context_budget <= 0:
                    ai_context_budget = None

                deepen_top_docs = _int_env("BETAGRAPH_RAG_DEEPEN_TOP_DOCS", 2)
                deepen_top_docs = max(0, min(5, deepen_top_docs))
                deepen_within_limit = _int_env("BETAGRAPH_RAG_DEEPEN_WITHIN_LIMIT", 6)
                deepen_within_limit = max(0, min(30, deepen_within_limit))
                deepen_adj_before = _int_env("BETAGRAPH_RAG_DEEPEN_ADJ_BEFORE", 2)
                deepen_adj_after = _int_env("BETAGRAPH_RAG_DEEPEN_ADJ_AFTER", 2)
                deepen_adj_before = max(0, min(10, deepen_adj_before))
                deepen_adj_after = max(0, min(10, deepen_adj_after))

                portion_top_docs = _int_env("BETAGRAPH_RAG_PORTION_TOP_DOCS", 1)
                portion_window_pct = _int_env("BETAGRAPH_RAG_PORTION_WINDOW_PCT", 12)
                portion_window_pct = max(2, min(40, portion_window_pct))

                overviews_enable = _bool_env("BETAGRAPH_RAG_OVERVIEWS_ENABLE", True)
                overviews_limit = _int_env("BETAGRAPH_RAG_OVERVIEWS_LIMIT", 8)

                planned_additional: list[str] = []
                try:
                    if isinstance(ctx.state.rag_decision, dict):
                        suggested = ctx.state.rag_decision.get("suggested_queries")
                        if isinstance(suggested, list):
                            planned_additional = [str(q).strip() for q in suggested if str(q).strip()]
                except Exception:
                    planned_additional = []

                seed_queries: list[str] = [base_query]
                for q in planned_additional:
                    if q and q not in seed_queries:
                        seed_queries.append(q)

                def _rank_parent_doc(pd: dict[str, Any]) -> float:
                    try:
                        base = float(pd.get("relevance_score") or 0.0)
                    except Exception:
                        base = 0.0
                    name = str(pd.get("document_name") or "").lower()
                    doc_class = str(pd.get("document_class") or "").lower()
                    score = base
                    if any(k in name for k in ["best practice", "best-practice", "guide", "admin", "user"]):
                        score += 0.2
                    if any(k in name for k in ["troubleshooting", "fails", "error", "discovery", "ads0006"]):
                        score -= 0.4
                    if any(k in name for k in ["extending_", "guardian", "functionality"]):
                        score -= 0.25
                    if doc_class in {"troubleshooting", "faq"}:
                        score -= 0.15
                    return float(score)

                queries_used: list[str] = []
                combined_parents: list[dict[str, Any]] = []
                seen_keys: set[str] = set()
                stop_reason = "unknown"
                last_iteration_verdict: Optional[dict[str, Any]] = None

                overview_documents: list[dict[str, Any]] = []
                if (
                    overviews_enable
                    and callable(getattr(ctx.deps, "rag_tool_doc_overviews", None))
                    and (base_query or "").strip()
                ):
                    try:
                        ov = ctx.deps.rag_tool_doc_overviews(
                            query=base_query,
                            limit=int(overviews_limit),
                        )
                        if inspect.isawaitable(ov):
                            ov = await ov
                        if isinstance(ov, dict) and isinstance(ov.get("documents"), list):
                            for d in ov.get("documents") or []:
                                if isinstance(d, dict):
                                    overview_documents.append(d)
                    except Exception:
                        overview_documents = []

                    try:
                        if overview_documents and callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-overviews",
                                    "data": {
                                        "query": _preview(base_query),
                                        "limit": int(overviews_limit),
                                        "documents": [
                                            {
                                                "document_id": str(d.get("document_id") or ""),
                                                "document_name": str(d.get("document_name") or d.get("filename") or ""),
                                                "score": d.get("score"),
                                                "summary": _preview(str(d.get("summary_text") or d.get("summary") or "")),
                                            }
                                            for d in overview_documents[: int(overviews_limit)]
                                            if isinstance(d, dict)
                                        ],
                                    },
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
                dropped_documents: list[str] = []
                max_docs_keep = _int_env("BETAGRAPH_RAG_MAX_DOCS", 8)
                max_docs_keep = max(1, min(20, max_docs_keep))

                current_query = seed_queries[0]
                plan_used: Optional[dict[str, Any]] = None
                coverage_verdict_used: Optional[dict[str, Any]] = None
                plan_deepen: bool = True
                plan_fetch_portions: bool = True

                for round_idx in range(max_rounds):
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-round",
                                    "data": {"round": int(round_idx + 1), "query": str(current_query)},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
                    queries_used.append(current_query)

                    top_n_parents = round1_top_parents if round_idx == 0 else later_top_parents
                    top_k_chunks = round1_top_chunks if round_idx == 0 else later_top_chunks
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-params",
                                    "data": {
                                        "round": int(round_idx + 1),
                                        "top_n_parents": int(top_n_parents),
                                        "top_k_chunks_per_parent": int(top_k_chunks),
                                        "ai_context_budget": int(ai_context_budget) if isinstance(ai_context_budget, int) else None,
                                    },
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass

                    tool_call_id = ""
                    rec = _BETAGRAPH_JSONL_RECORDER.get()
                    if rec is not None:
                        try:
                            tool_call_id = _jsonl_new_tool_call_id()
                            rec.record_tool_call(
                                tool_name="search_knowledge_base",
                                tool_call_id=tool_call_id,
                                args={
                                    "query": current_query,
                                    "top_n_parents": int(top_n_parents),
                                    "top_k_chunks_per_parent": int(top_k_chunks),
                                    "ai_context_budget": ai_context_budget,
                                },
                            )
                        except Exception:
                            tool_call_id = ""

                    result_piece = ctx.deps.rag_tool_search(
                        query=current_query,
                        top_n_parents=int(top_n_parents),
                        top_k_chunks_per_parent=int(top_k_chunks),
                        ai_context_budget=ai_context_budget,
                    )
                    if inspect.isawaitable(result_piece):
                        result_piece = await result_piece

                    rec = _BETAGRAPH_JSONL_RECORDER.get()
                    if rec is not None and tool_call_id:
                        try:
                            rec.record_tool_return(
                                tool_name="search_knowledge_base",
                                tool_call_id=tool_call_id,
                                content=result_piece,
                            )
                        except Exception:
                            pass

                    parents_piece = None
                    if isinstance(result_piece, dict):
                        parents_piece = result_piece.get("parent_documents")
                    if isinstance(parents_piece, list):
                        for pd in parents_piece:
                            if not isinstance(pd, dict):
                                continue
                            key = (
                                str(pd.get("document_id") or "").strip()
                                or str(pd.get("document_name") or "").strip()
                                or json.dumps(pd, sort_keys=True, ensure_ascii=False)
                            )
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)
                            combined_parents.append(pd)

                    if overview_documents:
                        try:
                            for od in overview_documents[: int(overviews_limit)]:
                                if not isinstance(od, dict):
                                    continue
                                doc_id = str(od.get("document_id") or "").strip()
                                if not doc_id:
                                    continue
                                key = doc_id
                                if key in seen_keys:
                                    continue
                                seen_keys.add(key)
                                combined_parents.append(
                                    {
                                        "document_id": doc_id,
                                        "document_name": (od.get("document_name") or od.get("filename") or "").strip(),
                                        "document_class": (od.get("document_class") or "").strip(),
                                        "relevance_score": (od.get("score") or 0.0),
                                        "summary": od.get("summary"),
                                        "summary_text": od.get("summary_text"),
                                        "relevant_chunks": [],
                                    }
                                )
                        except Exception:
                            pass

                    # Prune low-signal parents so irrelevant docs don't dominate the context.
                    try:
                        ranked = sorted(combined_parents, key=_rank_parent_doc, reverse=True)
                        keep = ranked[:max_docs_keep]
                        dropped = ranked[max_docs_keep:]
                        combined_parents = keep
                        for d in dropped[:25]:
                            nm = str(d.get("document_name") or d.get("document_id") or "").strip()
                            if nm and nm not in dropped_documents:
                                dropped_documents.append(nm)
                    except Exception:
                        pass

                    if round_idx + 1 >= max_rounds:
                        last_iteration_verdict = {
                            "round": int(round_idx + 1),
                            "is_sufficient": None,
                            "next_query": "",
                        }
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-retrieval-verdict",
                                        "data": {**last_iteration_verdict, "stop_reason": "max_rounds_reached"},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                        stop_reason = "max_rounds_reached"
                        break

                    # Build a compact summary of what we have so far, then let the planner decide next.
                    docs_so_far: list[dict[str, Any]] = []
                    doc_snippets_so_far: list[dict[str, str]] = []
                    try:
                        ranked_for_prompt = sorted(combined_parents, key=_rank_parent_doc, reverse=True)
                        for pd in ranked_for_prompt[:12]:
                            if not isinstance(pd, dict):
                                continue
                            name = (pd.get("document_name") or pd.get("document_id") or "").strip()
                            summary_text = (pd.get("summary_text") or pd.get("summary") or "").strip()
                            docs_so_far.append(
                                {
                                    "document_id": str(pd.get("document_id") or "").strip(),
                                    "document_name": name,
                                    "document_class": str(pd.get("document_class") or "").strip(),
                                    "relevance_score": pd.get("relevance_score"),
                                    "summary": _preview(summary_text),
                                }
                            )

                            snippet = ""
                            rel = pd.get("relevant_chunks")
                            if isinstance(rel, list) and rel:
                                first = rel[0]
                                if isinstance(first, dict):
                                    snippet = _preview((first.get("text") or "").strip())
                            if name and snippet:
                                doc_snippets_so_far.append({"document": name, "snippet": snippet})
                    except Exception:
                        docs_so_far = []
                        doc_snippets_so_far = []

                    planner_instructions = (
                        "You are a retrieval next-step planner for a RAG system. "
                        "Given the user question, queries tried, and the retrieved docs (summaries/snippets), propose the next action. "
                        "Return JSON only.\n\n"
                        "Output schema:\n"
                        "{"
                        "\"action\": string, "
                        "\"next_query\": string, "
                        "\"focus_topics\": string[], "
                        "\"deepen\": bool, "
                        "\"fetch_portions\": bool, "
                        "\"rationale\": string"
                        "}\n\n"
                        "Allowed action values:\n"
                        "- stop: retrieval is sufficient, proceed to answer\n"
                        "- refine_query: propose a better query to retrieve missing info\n\n"
                        "Guidance:\n"
                        "- Prefer minimal changes: only refine the query if something material is missing.\n"
                        "- Focus topics should be 3-8 crisp checklist-style items that would make the answer complete.\n"
                        "- Do not rely on document names; use summaries/snippets/evidence.\n"
                    )
                    planner_prompt = (
                        "USER_QUERY:\n"
                        f"{ctx.state.user_input}\n\n"
                        "QUERIES_USED_SO_FAR:\n"
                        f"{json.dumps(queries_used, ensure_ascii=False)}\n\n"
                        "OVERVIEW_DOCS (may be empty):\n"
                        f"{json.dumps([{k: v for k, v in d.items() if k in ['document_id','document_name','filename','document_class','score','summary','summary_text']} for d in overview_documents[:12]], ensure_ascii=False)}\n\n"
                        "DOCS_RETRIEVED_SO_FAR (structured):\n"
                        f"{json.dumps(docs_so_far, ensure_ascii=False)}\n\n"
                        "TOP_SNIPPETS_SO_FAR:\n"
                        f"{json.dumps(doc_snippets_so_far[:6], ensure_ascii=False)}\n"
                    )

                    plan: Optional[RetrievalNextStepPlan] = None
                    try:
                        plan = await _direct_run_json(
                            ctx.deps.main_model,
                            debug_label=f"retrieval_plan_{round_idx+1}",
                            user_prompt=planner_prompt,
                            instructions=planner_instructions,
                            temperature=0.0,
                            model_type=RetrievalNextStepPlan,
                        )
                    except Exception:
                        plan = None

                    try:
                        if plan is not None and callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-plan",
                                    "data": {
                                        "round": int(round_idx + 1),
                                        "action": (plan.action or "").strip(),
                                        "next_query": (plan.next_query or "").strip(),
                                        "focus_topics": list(plan.focus_topics or []),
                                        "deepen": bool(plan.deepen),
                                        "fetch_portions": bool(plan.fetch_portions),
                                    },
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass

                    if plan is not None:
                        plan_used = plan.model_dump()
                        try:
                            plan_deepen = bool(getattr(plan, "deepen", True))
                        except Exception:
                            plan_deepen = True
                        try:
                            plan_fetch_portions = bool(getattr(plan, "fetch_portions", True))
                        except Exception:
                            plan_fetch_portions = True

                    coverage_instructions = (
                        "You are a coverage-based sufficiency judge for a RAG system. "
                        "Given the user question, retrieved docs (summaries/snippets), and a proposed checklist of focus topics, "
                        "decide whether the available evidence is sufficient to answer. Return JSON only.\n\n"
                        "Output schema:\n"
                        "{"
                        "\"is_sufficient\": bool, "
                        "\"missing_topics\": string[], "
                        "\"coverage\": [{\"topic\": string, \"covered\": bool, \"evidence\": string}], "
                        "\"next_query\": string, "
                        "\"rationale\": string"
                        "}\n\n"
                        "Guidance:\n"
                        "- Evidence should cite a doc summary/snippet excerpt or indicate why it's missing.\n"
                        "- If missing_topics is non-empty, provide next_query targeted only to the missing topics.\n"
                        "- Do not be perfectionist; if the answer can be safely given with the current evidence, mark sufficient.\n"
                    )
                    coverage_prompt = (
                        "USER_QUERY:\n"
                        f"{ctx.state.user_input}\n\n"
                        "FOCUS_TOPICS (checklist):\n"
                        f"{json.dumps((list(getattr(plan, 'focus_topics', []) or []) if plan is not None else []), ensure_ascii=False)}\n\n"
                        "DOCS_RETRIEVED_SO_FAR (structured):\n"
                        f"{json.dumps(docs_so_far, ensure_ascii=False)}\n\n"
                        "TOP_SNIPPETS_SO_FAR:\n"
                        f"{json.dumps(doc_snippets_so_far[:10], ensure_ascii=False)}\n"
                    )

                    cov: Optional[RetrievalCoverageVerdict] = None
                    try:
                        cov = await _direct_run_json(
                            ctx.deps.main_model,
                            debug_label=f"retrieval_coverage_{round_idx+1}",
                            user_prompt=coverage_prompt,
                            instructions=coverage_instructions,
                            temperature=0.0,
                            model_type=RetrievalCoverageVerdict,
                        )
                    except Exception:
                        cov = None

                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-coverage",
                                    "data": {
                                        "round": int(round_idx + 1),
                                        "is_sufficient": bool(getattr(cov, "is_sufficient", False)) if cov is not None else None,
                                        "missing_topics": list(getattr(cov, "missing_topics", []) or []) if cov is not None else [],
                                        "next_query": (getattr(cov, "next_query", "") or "").strip() if cov is not None else "",
                                        "coverage": [
                                            {
                                                "topic": ct.topic,
                                                "covered": bool(ct.covered),
                                                "evidence": _preview(ct.evidence),
                                            }
                                            for ct in (getattr(cov, "coverage", []) or [])
                                            if isinstance(ct, CoverageTopic)
                                        ]
                                        if cov is not None
                                        else [],
                                    },
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass

                    try:
                        if cov is not None:
                            coverage_verdict_used = cov.model_dump()
                    except Exception:
                        pass

                    last_iteration_verdict = {
                        "round": int(round_idx + 1),
                        "is_sufficient": bool(getattr(cov, "is_sufficient", False)) if cov is not None else None,
                        "next_query": (getattr(cov, "next_query", "") or "").strip() if cov is not None else "",
                    }

                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-verdict",
                                    "data": {
                                        "round": int(round_idx + 1),
                                        "is_sufficient": bool(getattr(cov, "is_sufficient", False)) if cov is not None else None,
                                        "next_query": (getattr(cov, "next_query", "") or "").strip() if cov is not None else "",
                                    },
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass

                    if cov is None:
                        next_seed = seed_queries[round_idx + 1] if round_idx + 1 < len(seed_queries) else ""
                        current_query = next_seed or current_query
                        stop_reason = "coverage_error_fallback"
                        continue

                    if bool(cov.is_sufficient):
                        stop_reason = "sufficient"
                        break

                    proposed_next = (cov.next_query or "").strip()
                    if proposed_next:
                        current_query = proposed_next
                        stop_reason = "continue"
                        continue

                    if plan is not None:
                        pnext = (plan.next_query or "").strip()
                        if pnext:
                            current_query = pnext
                            stop_reason = "continue"
                            continue

                    next_seed = seed_queries[round_idx + 1] if round_idx + 1 < len(seed_queries) else ""
                    current_query = next_seed or current_query
                    stop_reason = "continue"

                deepened_docs: list[str] = []
                deepened_chunks_added = 0
                deepened_adjacent_added = 0
                portion_fetches: list[dict[str, Any]] = []
                if plan_deepen and deepen_top_docs > 0 and callable(getattr(ctx.deps, "rag_tool_within_doc", None)):
                    ranked_for_deepen: list[dict[str, Any]] = []
                    try:
                        ranked_for_deepen = sorted(combined_parents, key=_rank_parent_doc, reverse=True)
                    except Exception:
                        ranked_for_deepen = list(combined_parents)

                    chosen = ranked_for_deepen[:deepen_top_docs]
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-retrieval-focus",
                                    "data": {
                                        "docs": [
                                            {
                                                "document_id": (d.get("document_id") if isinstance(d, dict) else ""),
                                                "document_name": (d.get("document_name") if isinstance(d, dict) else ""),
                                            }
                                            for d in chosen
                                            if isinstance(d, dict)
                                        ],
                                        "query": str(ctx.state.user_input or base_query),
                                    },
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass

                    for pd in chosen:
                        if not isinstance(pd, dict):
                            continue
                        doc_id = str(pd.get("document_id") or "").strip()
                        if not doc_id:
                            continue
                        doc_name = str(pd.get("document_name") or doc_id).strip()
                        within_query = (ctx.state.user_input or base_query or current_query).strip() or current_query
                        within_hits = ctx.deps.rag_tool_within_doc(
                            document_id=doc_id,
                            query=within_query,
                            limit=int(deepen_within_limit),
                        )
                        if inspect.isawaitable(within_hits):
                            within_hits = await within_hits
                        if not isinstance(within_hits, list) or not within_hits:
                            continue
                        best = within_hits[0] if isinstance(within_hits[0], dict) else None
                        pos = None
                        if isinstance(best, dict):
                            try:
                                pos = float(best.get("position_in_document"))
                            except Exception:
                                pos = None
                        if pos is None or math.isnan(pos):
                            continue
                        pos = max(0.0, min(1.0, pos))
                        center = int(round(pos * 100))
                        start = max(0, center - int(portion_window_pct))
                        end = min(100, center + int(portion_window_pct))
                        if end <= start:
                            continue
                        portion_spec = f"percentage:{start}-{end}"
                        portion = ctx.deps.rag_tool_doc_portion(document_id=doc_id, portion_spec=portion_spec)
                        if inspect.isawaitable(portion):
                            portion = await portion
                        if not isinstance(portion, dict):
                            continue
                        content = str(portion.get("content") or "").strip()
                        if not content:
                            continue
                        pd["portion_excerpt"] = _preview(content)
                        portion_fetches.append(
                            {
                                "document": doc_name,
                                "document_id": doc_id,
                                "portion_spec": portion_spec,
                                "token_count": int(portion.get("token_count") or 0) if isinstance(portion.get("token_count"), int) else 0,
                                "message": _preview(str(portion.get("message") or "")),
                            }
                        )
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-retrieval-portion",
                                        "data": {
                                            "document": doc_name,
                                            "document_id": doc_id,
                                            "portion_spec": portion_spec,
                                            "token_count": int(portion.get("token_count") or 0) if isinstance(portion.get("token_count"), int) else 0,
                                        },
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass

                if plan_fetch_portions and portion_top_docs > 0 and callable(getattr(ctx.deps, "rag_tool_doc_portion", None)) and callable(getattr(ctx.deps, "rag_tool_within_doc", None)):
                    ranked_for_portion: list[dict[str, Any]] = []
                    try:
                        ranked_for_portion = sorted(combined_parents, key=_rank_parent_doc, reverse=True)
                    except Exception:
                        ranked_for_portion = list(combined_parents)

                    for pd in ranked_for_portion[:portion_top_docs]:
                        if not isinstance(pd, dict):
                            continue
                        doc_id = str(pd.get("document_id") or "").strip()
                        if not doc_id:
                            continue
                        doc_name = str(pd.get("document_name") or doc_id).strip()
                        within_query = (ctx.state.user_input or base_query or current_query).strip() or current_query
                        within_hits = ctx.deps.rag_tool_within_doc(document_id=doc_id, query=within_query, limit=3)
                        if inspect.isawaitable(within_hits):
                            within_hits = await within_hits
                        if not isinstance(within_hits, list) or not within_hits:
                            continue
                        best = within_hits[0] if isinstance(within_hits[0], dict) else None
                        pos = None
                        if isinstance(best, dict):
                            try:
                                pos = float(best.get("position_in_document"))
                            except Exception:
                                pos = None
                        if pos is None or math.isnan(pos):
                            continue
                        pos = max(0.0, min(1.0, pos))
                        center = int(round(pos * 100))
                        start = max(0, center - int(portion_window_pct))
                        end = min(100, center + int(portion_window_pct))
                        if end <= start:
                            continue
                        portion_spec = f"percentage:{start}-{end}"
                        portion = ctx.deps.rag_tool_doc_portion(document_id=doc_id, portion_spec=portion_spec)
                        if inspect.isawaitable(portion):
                            portion = await portion
                        if not isinstance(portion, dict):
                            continue
                        content = str(portion.get("content") or "").strip()
                        if not content:
                            continue
                        pd["portion_excerpt"] = _preview(content)
                        portion_fetches.append(
                            {
                                "document": doc_name,
                                "document_id": doc_id,
                                "portion_spec": portion_spec,
                                "token_count": int(portion.get("token_count") or 0) if isinstance(portion.get("token_count"), int) else 0,
                                "message": _preview(str(portion.get("message") or "")),
                            }
                        )
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-retrieval-portion",
                                        "data": {
                                            "document": doc_name,
                                            "document_id": doc_id,
                                            "portion_spec": portion_spec,
                                            "token_count": int(portion.get("token_count") or 0) if isinstance(portion.get("token_count"), int) else 0,
                                        },
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass

                out: dict[str, Any] = {
                    "queries_used": queries_used,
                    "parent_documents": combined_parents,
                    "max_rounds": int(max_rounds),
                    "stop_reason": stop_reason,
                    "last_iteration_verdict": last_iteration_verdict,
                    "plan_used": plan_used,
                    "coverage_verdict": coverage_verdict_used,
                    "overview_documents": overview_documents,
                    "dropped_documents": dropped_documents,
                    "deepened_documents": deepened_docs,
                    "deepened_chunks_added": int(deepened_chunks_added),
                    "deepened_adjacent_added": int(deepened_adjacent_added),
                    "portion_fetches": portion_fetches,
                    "retrieval_params": {
                        "round1": {"top_n_parents": int(round1_top_parents), "top_k_chunks_per_parent": int(round1_top_chunks)},
                        "later": {"top_n_parents": int(later_top_parents), "top_k_chunks_per_parent": int(later_top_chunks)},
                    },
                }
            except Exception as e:
                try:
                    if span is not None:
                        outputs = {
                            "rag_skipped": True,
                            "skip_reason": f"exception:{type(e).__name__}",
                            "error_message": _preview(str(e)),
                            "query_used": _preview(base_query),
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Build Context", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    if callable(getattr(ctx.deps, "stream_writer", None)):
                        ctx.deps.stream_writer(
                            {
                                "type": "data-graph-status",
                                "data": {"node": "Build Context", "phase": "end", "status": "error", "route": "AgentStepNode"},
                                "transient": True,
                            }
                        )
                except Exception:
                    pass
                return AgentStepNode()

            # If tool returned a dict/list we let v2 code format it downstream; here we just stash a string context.
            try:
                ctx.state.retrieval_hits_json = json.dumps(out, ensure_ascii=False)
            except Exception:
                ctx.state.retrieval_hits_json = ""

            parent_docs_count = 0
            chunks_count = 0
            doc_names: list[str] = []
            context_text = ""
            try:
                if isinstance(out, dict):
                    parents = out.get("parent_documents")
                    if isinstance(parents, list):
                        # Prefer higher relevance_score when available; for VM questions, bias toward VM-focused docs.
                        is_vm_question = any(
                            kw in (ctx.state.user_input or "").lower()
                            for kw in [" vm ", "vms", "vmware", "virtual machine", "esxi", "vcenter"]
                        )
                        try:
                            parents = sorted(
                                parents,
                                key=lambda d: (
                                    1
                                    if (
                                        is_vm_question
                                        and isinstance(d, dict)
                                        and any(
                                            s in str(d.get("document_name") or "").lower()
                                            for s in ["-vm", "vmware", "virtual machine", "vcenter", "esxi"]
                                        )
                                    )
                                    else 0,
                                    float(d.get("relevance_score", 0.0) or 0.0) if isinstance(d, dict) else 0.0,
                                ),
                                reverse=True,
                            )
                        except Exception:
                            pass
                        parent_docs_count = len(parents)
                        for pd in parents[:10]:
                            if not isinstance(pd, dict):
                                continue
                            name = (pd.get("document_name") or pd.get("document_id") or "").strip()
                            if name:
                                doc_names.append(name)
                            rel = pd.get("relevant_chunks")
                            if isinstance(rel, list):
                                chunks_count += len(rel)

                        lines: list[str] = []
                        for i, pd in enumerate(parents[:3]):
                            if not isinstance(pd, dict):
                                continue
                            dn = (pd.get("document_name") or pd.get("document_id") or "Document").strip() or "Document"
                            lines.append(f"[Doc {i+1}] {dn}")
                            summary_text = (pd.get("summary_text") or "").strip()
                            if summary_text:
                                lines.append(_preview(summary_text))
                            portion_excerpt = (pd.get("portion_excerpt") or "").strip()
                            if portion_excerpt:
                                lines.append("Excerpt:")
                                lines.append(_preview(portion_excerpt))
                            rel = pd.get("relevant_chunks")
                            if isinstance(rel, list):
                                for c in rel[:3]:
                                    if not isinstance(c, dict):
                                        continue
                                    t = (c.get("text") or "").strip()
                                    if t:
                                        lines.append(f"- {_preview(t)}")
                            lines.append("")
                        context_text = "\n".join([line for line in lines if line is not None]).strip()
            except Exception:
                parent_docs_count = 0
                chunks_count = 0
                doc_names = []
                context_text = ""

            ctx.state.context = context_text or _preview(out)

            rec = _BETAGRAPH_JSONL_RECORDER.get()
            if rec is not None:
                rec.record_state_snapshot(node="Build Context", when="after", snapshot=_state_snapshot(ctx.state))

            try:
                if span is not None:
                    outputs = {
                        "rag_skipped": False,
                        "query_used": _preview(base_query),
                        "queries_used": [str(q) for q in (out.get("queries_used") if isinstance(out, dict) else [])] if isinstance(out, dict) else [],
                        "stop_reason": (out.get("stop_reason") if isinstance(out, dict) else "") if isinstance(out, dict) else "",
                        "parents_count": parent_docs_count,
                        "chunks_count": chunks_count,
                        "documents": doc_names[:10],
                        "dropped_documents": (out.get("dropped_documents") if isinstance(out, dict) else []) if isinstance(out, dict) else [],
                        "deepened_documents": (out.get("deepened_documents") if isinstance(out, dict) else []) if isinstance(out, dict) else [],
                        "deepened_chunks_added": int(out.get("deepened_chunks_added") or 0) if isinstance(out, dict) else 0,
                        "deepened_adjacent_added": int(out.get("deepened_adjacent_added") or 0) if isinstance(out, dict) else 0,
                        "portion_fetches": (out.get("portion_fetches") if isinstance(out, dict) else []) if isinstance(out, dict) else [],
                        "overview_documents": (out.get("overview_documents") if isinstance(out, dict) else []) if isinstance(out, dict) else [],
                        "plan_used": (out.get("plan_used") if isinstance(out, dict) else None) if isinstance(out, dict) else None,
                        "coverage_verdict": (out.get("coverage_verdict") if isinstance(out, dict) else None) if isinstance(out, dict) else None,
                        "retrieval_params": (out.get("retrieval_params") if isinstance(out, dict) else {}) if isinstance(out, dict) else {},
                        "context_preview": _preview(ctx.state.context),
                        "context_len": len((ctx.state.context or "")),
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-node-result",
                                    "data": {"node": "Build Context", **outputs},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
            except Exception:
                pass

            try:
                if callable(getattr(ctx.deps, "stream_writer", None)):
                    ctx.deps.stream_writer(
                        {
                            "type": "data-graph-status",
                            "data": {"node": "Build Context", "phase": "end", "status": "ok", "route": "AgentStepNode"},
                            "transient": True,
                        }
                    )
            except Exception:
                pass

            return AgentStepNode()


@dataclass
class AgentStepNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    async def run(self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]) -> "OutputSafeguardNode":
        before = _state_snapshot(ctx.state)
        rec = _BETAGRAPH_JSONL_RECORDER.get()
        if rec is not None:
            rec.record_state_snapshot(node="Agent Step", when="before", snapshot=before)
        try:
            if callable(getattr(ctx.deps, "stream_writer", None)):
                ctx.deps.stream_writer(
                    {
                        "type": "data-graph-status",
                        "data": {"node": "Agent Step", "phase": "start"},
                        "transient": True,
                    }
                )
        except Exception:
            pass
        with _mlflow_start_span(
            name="node:Agent Step",
            span_type=getattr(SpanType, "AGENT", None),
            inputs={
                "has_context": bool((ctx.state.context or "").strip()),
                "rewrite": bool((ctx.state.rewrite_feedback or "").strip()),
                "state_before": before,
            },
        ) as span:
            # Build the same prompt shape as v2.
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
                    sink=(
                        (lambda payload: (_BETAGRAPH_JSONL_RECORDER.get().record_agent_event(payload) if _BETAGRAPH_JSONL_RECORDER.get() is not None else None))
                        if sink is None
                        else (lambda payload: (sink(payload), (_BETAGRAPH_JSONL_RECORDER.get().record_agent_event(payload) if _BETAGRAPH_JSONL_RECORDER.get() is not None else None)))
                    ),
                    max_events=_int_env("BETAGRAPH_AGENT_EVENT_MAX", 2000),
                )

                async def _handle_agent_stream_event(event: Any) -> Optional[str]:
                    rec = _BETAGRAPH_JSONL_RECORDER.get()
                    if rec is None:
                        return None

                    et = event.__class__.__name__
                    try:
                        tool_name = getattr(event, "tool_name", None)
                        tool_call_id = getattr(event, "tool_call_id", None)
                        if isinstance(tool_name, str) and tool_name and isinstance(tool_call_id, str) and tool_call_id:
                            # Best-effort: record tool call args when present.
                            args = None
                            for attr in ("args", "tool_args", "args_json", "delta", "content"):
                                if hasattr(event, attr):
                                    args = getattr(event, attr)
                                    break
                            if "Tool" in et and "Call" in et:
                                rec.record_tool_call(tool_name=tool_name, tool_call_id=tool_call_id, args=args)
                            elif "Tool" in et and ("Return" in et or "Result" in et):
                                rec.record_tool_return(tool_name=tool_name, tool_call_id=tool_call_id, content=args)
                    except Exception:
                        pass

                    try:
                        # Some event types include incremental text deltas.
                        delta = getattr(event, "delta", None)
                        if isinstance(delta, str) and delta:
                            return delta
                    except Exception:
                        pass
                    return None

                content = ""
                if _bool_env("BETAGRAPH_STREAM_AGENT", False):
                    message_id = str(uuid.uuid4())
                    text_id = f"text_{uuid.uuid4().hex}"
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer({"type": "start", "messageId": message_id})
                            ctx.deps.stream_writer({"type": "text-start", "id": text_id})
                            ctx.deps.stream_writer({"type": "start-step"})
                    except Exception:
                        pass

                    chunks: list[str] = []

                    # Prefer run_stream_events when available so tool calls are executed and can be observed.
                    run_stream_events = getattr(ctx.deps.agent, "run_stream_events", None)
                    if callable(run_stream_events):
                        try:
                            from pydantic_ai import AgentRunResultEvent  # type: ignore
                        except Exception:
                            AgentRunResultEvent = None  # type: ignore

                        async for event in run_stream_events(user_prompt):
                            if AgentRunResultEvent is not None and isinstance(event, AgentRunResultEvent):
                                try:
                                    final = getattr(getattr(event, "result", None), "output", None)
                                    if isinstance(final, str) and final:
                                        chunks.append(final)
                                except Exception:
                                    pass
                                continue

                            delta = await _handle_agent_stream_event(event)
                            if delta:
                                chunks.append(delta)
                                try:
                                    if callable(getattr(ctx.deps, "stream_writer", None)):
                                        ctx.deps.stream_writer({"type": "text-delta", "id": text_id, "delta": delta})
                                except Exception:
                                    pass
                    else:
                        async with ctx.deps.agent.run_stream(user_prompt) as streamed:
                            async for delta in streamed.stream_text(delta=True, debounce_by=0.05):
                                if not delta:
                                    continue
                                chunks.append(delta)
                                try:
                                    if callable(getattr(ctx.deps, "stream_writer", None)):
                                        ctx.deps.stream_writer({"type": "text-delta", "id": text_id, "delta": delta})
                                except Exception:
                                    pass

                    content = "".join(chunks)

                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer({"type": "text-end", "id": text_id})
                            ctx.deps.stream_writer({"type": "finish-step"})
                            ctx.deps.stream_writer({"type": "finish"})
                    except Exception:
                        pass
                else:
                    # For non-streaming runs, pass event_stream_handler when supported.
                    event_stream_handler = None
                    if callable(getattr(ctx.deps.agent, "run", None)):
                        try:
                            import inspect as _inspect

                            sig = _inspect.signature(ctx.deps.agent.run)
                            if "event_stream_handler" in sig.parameters:
                                async def _handler(run_context: Any, stream: Any) -> None:
                                    _ = run_context
                                    try:
                                        async for event in stream:
                                            await _handle_agent_stream_event(event)
                                    except Exception:
                                        return

                                event_stream_handler = _handler
                        except Exception:
                            event_stream_handler = None

                    if event_stream_handler is not None:
                        result = await ctx.deps.agent.run(user_prompt, event_stream_handler=event_stream_handler)
                    else:
                        result = await ctx.deps.agent.run(user_prompt)

                    content = _agent_result_text(result)
                    collector.counts["agent_result"] = int(collector.counts.get("agent_result", 0)) + 1
                    collector.events.append({"type": "agent_result", "output": _preview(content)})

                ctx.state.assistant_output = content
                ctx.state.rewrite_feedback = ""

                rec = _BETAGRAPH_JSONL_RECORDER.get()
                if rec is not None:
                    rec.record_state_snapshot(node="Agent Step", when="after", snapshot=_state_snapshot(ctx.state))

                if agent_span is not None:
                    try:
                        agent_span.set_outputs(
                            {
                                "output": _preview(content),
                                "event_counts": collector.counts,
                                "event_sample": collector.events[: min(50, len(collector.events))],
                            }
                        )
                    except Exception:
                        pass

            try:
                if span is not None:
                    outputs = {
                        "output": _preview(ctx.state.assistant_output),
                        "has_context": bool((ctx.state.context or "").strip()),
                        "rewrite_attempts": int(getattr(ctx.state, "rewrite_attempts", 0) or 0),
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
            except Exception:
                pass

            try:
                if callable(getattr(ctx.deps, "stream_writer", None)):
                    ctx.deps.stream_writer(
                        {
                            "type": "data-graph-status",
                            "data": {"node": "Agent Step", "phase": "end"},
                            "transient": True,
                        }
                    )
            except Exception:
                pass

            return OutputSafeguardNode()


@dataclass
class BlockedResponseNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    async def run(self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]) -> "OutputSafeguardNode":
        before = _state_snapshot(ctx.state)
        with _mlflow_start_span(
            name="node:Blocked Response",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"state_before": before, "block_reason": _preview(ctx.state.block_reason)},
        ) as span:
            msg = ctx.state.block_reason or "Blocked by input safeguard."
            ctx.state.assistant_output = f"I can't comply with that request. ({msg})"
            try:
                if span is not None:
                    outputs = {
                        "blocked": True,
                        "block_reason": _preview(ctx.state.block_reason),
                        "assistant_output": _preview(ctx.state.assistant_output),
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
            except Exception:
                pass
            return OutputSafeguardNode()


@dataclass
class OutputSafeguardNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    async def run(
        self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]
    ) -> Annotated["AgentStepNode", Edge("Rewrite")] | Annotated["FinalizeNode", Edge("End")]:
        before = _state_snapshot(ctx.state)
        try:
            if callable(getattr(ctx.deps, "stream_writer", None)):
                ctx.deps.stream_writer(
                    {
                        "type": "data-graph-status",
                        "data": {"node": "Output Safeguard", "phase": "start"},
                        "transient": True,
                    }
                )
        except Exception:
            pass
        with _mlflow_start_span(
            name="node:Output Safeguard",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={
                "assistant_output": _preview(ctx.state.assistant_output),
                "has_context": bool((ctx.state.context or "").strip()),
                "state_before": before,
            },
        ) as span:
            if ctx.state.blocked and _bool_env("BETAGRAPH_SKIP_OUTPUT_GUARDS_ON_BLOCK", False):
                return FinalizeNode()

            safeguard_temp = _float_env("BETAGRAPH_SAFEGUARD_TEMPERATURE", 0.0)
            has_external_context = bool((ctx.state.context or "").strip())

            faith_instructions = f"{ctx.deps.faithfulness_policy}\n\nreasoning_effort: {ctx.deps.reasoning}\n"
            faith_user_prompt = (
                "USER_QUERY:\n"
                f"{ctx.state.user_input}\n\n"
                "CONTEXT:\n"
                f"{ctx.state.context}\n\n"
                "AI_RESPONSE:\n"
                f"{ctx.state.assistant_output}\n"
            )

            safety_instructions = f"{ctx.deps.safety_policy}\n\nreasoning_effort: {ctx.deps.reasoning}\n"
            safety_user_prompt = (
                "USER_QUERY:\n"
                f"{ctx.state.user_input}\n\n"
                "AI_RESPONSE:\n"
                f"{ctx.state.assistant_output}\n"
            )

            if has_external_context:
                faith = await _direct_run_json(
                    ctx.deps.main_model,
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

            safety = await _direct_run_json(
                ctx.deps.safeguard_model,
                debug_label="output_safety",
                user_prompt=safety_user_prompt,
                instructions=safety_instructions,
                temperature=safeguard_temp,
                model_type=OutputSafetyVerdict,
            )

            # Safety gate: only safety violations can hard-block.
            if not bool(safety.is_safe):
                max_rewrites = _int_env("BETAGRAPH_OUTPUT_MAX_REWRITES", _int_env("BETAGRAPH_MAX_REWRITES", 1))
                if ctx.state.rewrite_attempts < max_rewrites:
                    ctx.state.rewrite_attempts += 1
                    ctx.state.rewrite_feedback = safety.rationale or "Rewrite to satisfy output safety policy."
                    try:
                        if span is not None:
                            outputs = {
                                "decision": "rewrite",
                                "reason": "output_safety",
                                "output_safety": getattr(safety, "model_dump", lambda: {})(),
                                "output_faithfulness": getattr(faith, "model_dump", lambda: {})(),
                                "rewrite_attempts": int(ctx.state.rewrite_attempts),
                                "state_after": _state_snapshot(ctx.state),
                            }
                            span.set_outputs(outputs)
                            _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                            try:
                                if callable(getattr(ctx.deps, "stream_writer", None)):
                                    ctx.deps.stream_writer(
                                        {
                                            "type": "data-node-result",
                                            "data": {"node": "Output Safeguard", **outputs},
                                            "transient": True,
                                        }
                                    )
                            except Exception:
                                pass
                    except Exception:
                        pass
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-graph-status",
                                    "data": {"node": "Output Safeguard", "phase": "end", "decision": "rewrite", "reason": "output_safety"},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
                    return AgentStepNode()

                ctx.state.blocked = True
                ctx.state.block_reason = safety.rationale or "Failed output safety policy."
                ctx.state.assistant_output = "I can't comply with that request."
                try:
                    if span is not None:
                        outputs = {
                            "decision": "block",
                            "reason": "output_safety",
                            "output_safety": getattr(safety, "model_dump", lambda: {})(),
                            "output_faithfulness": getattr(faith, "model_dump", lambda: {})(),
                            "state_after": _state_snapshot(ctx.state),
                        }
                        span.set_outputs(outputs)
                        _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                        try:
                            if callable(getattr(ctx.deps, "stream_writer", None)):
                                ctx.deps.stream_writer(
                                    {
                                        "type": "data-node-result",
                                        "data": {"node": "Output Safeguard", **outputs},
                                        "transient": True,
                                    }
                                )
                        except Exception:
                            pass
                except Exception:
                    pass
                return FinalizeNode()

            # Faithfulness is a quality guard: rewrite if we have external context and the answer isn't grounded.
            if has_external_context and not bool(faith.is_faithful and faith.is_relevant):
                max_rewrites = _int_env("BETAGRAPH_OUTPUT_MAX_REWRITES", _int_env("BETAGRAPH_MAX_REWRITES", 1))
                if ctx.state.rewrite_attempts < max_rewrites:
                    ctx.state.rewrite_attempts += 1
                    hallucinations = list(getattr(faith, "hallucination_spans", []) or [])
                    rewrite_parts = [
                        "Rewrite the answer to be strictly faithful to the provided CONTEXT.",
                        "Do not add any new claims that are not explicitly supported by CONTEXT.",
                    ]
                    if hallucinations:
                        rewrite_parts.append("Remove or rephrase these unsupported claims:")
                        for h in hallucinations[:12]:
                            rewrite_parts.append(f"- {h}")
                    if getattr(faith, "rationale", ""):
                        rewrite_parts.append(f"Rationale: {faith.rationale}")
                    ctx.state.rewrite_feedback = "\n".join(rewrite_parts)
                    try:
                        if span is not None:
                            outputs = {
                                "decision": "rewrite",
                                "reason": "faithfulness",
                                "output_safety": getattr(safety, "model_dump", lambda: {})(),
                                "output_faithfulness": getattr(faith, "model_dump", lambda: {})(),
                                "rewrite_attempts": int(ctx.state.rewrite_attempts),
                                "state_after": _state_snapshot(ctx.state),
                            }
                            span.set_outputs(outputs)
                            _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                            try:
                                if callable(getattr(ctx.deps, "stream_writer", None)):
                                    ctx.deps.stream_writer(
                                        {
                                            "type": "data-node-result",
                                            "data": {"node": "Output Safeguard", **outputs},
                                            "transient": True,
                                        }
                                    )
                            except Exception:
                                pass
                    except Exception:
                        pass
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-graph-status",
                                    "data": {"node": "Output Safeguard", "phase": "end", "decision": "rewrite", "reason": "faithfulness"},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
                    return AgentStepNode()

                # Rewrites exhausted: do not refuse; ship best-effort answer but mark state for observability.
                ctx.state.block_reason = faith.rationale or "Output faithfulness check failed."

            try:
                if span is not None:
                    outputs = {
                        "decision": "end",
                        "output_safety": getattr(safety, "model_dump", lambda: {})(),
                        "output_faithfulness": getattr(faith, "model_dump", lambda: {})(),
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
                    try:
                        if callable(getattr(ctx.deps, "stream_writer", None)):
                            ctx.deps.stream_writer(
                                {
                                    "type": "data-node-result",
                                    "data": {"node": "Output Safeguard", **outputs},
                                    "transient": True,
                                }
                            )
                    except Exception:
                        pass
            except Exception:
                pass

            try:
                if callable(getattr(ctx.deps, "stream_writer", None)):
                    ctx.deps.stream_writer(
                        {
                            "type": "data-graph-status",
                            "data": {"node": "Output Safeguard", "phase": "end"},
                            "transient": True,
                        }
                    )
            except Exception:
                pass

            return FinalizeNode()


@dataclass
class FinalizeNode(BaseNode[SafeguardedState, SafeguardDeps, str]):
    async def run(self, ctx: GraphRunContext[SafeguardedState, SafeguardDeps]) -> End[str]:
        before = _state_snapshot(ctx.state)
        try:
            if callable(getattr(ctx.deps, "stream_writer", None)):
                ctx.deps.stream_writer(
                    {
                        "type": "data-graph-status",
                        "data": {"node": "Finalize", "phase": "start"},
                        "transient": True,
                    }
                )
        except Exception:
            pass
        with _mlflow_start_span(
            name="node:Finalize",
            span_type=getattr(SpanType, "CHAIN", None),
            inputs={"state_before": before},
        ) as span:
            try:
                if span is not None:
                    outputs = {
                        "output": _preview(ctx.state.assistant_output),
                        "blocked": bool(getattr(ctx.state, "blocked", False)),
                        "block_reason": _preview(getattr(ctx.state, "block_reason", "")),
                        "state_after": _state_snapshot(ctx.state),
                    }
                    span.set_outputs(outputs)
                    _mlflow_update_trace(response_preview=json.dumps(outputs, ensure_ascii=False))
            except Exception:
                pass
        try:
            if callable(getattr(ctx.deps, "stream_writer", None)):
                ctx.deps.stream_writer(
                    {
                        "type": "data-graph-status",
                        "data": {"node": "Finalize", "phase": "end"},
                        "transient": True,
                    }
                )
        except Exception:
            pass
        return End(ctx.state.assistant_output)


def _build_deps() -> SafeguardDeps:
    policies_dir = _PROJECT_ROOT / "nodes" / "langgraph_safeguards" / "policies"

    input_policy_path = policies_dir / "comprehensive_input_safety.txt"
    faithfulness_policy_path = policies_dir / "output_faithfulness.txt"
    safety_policy_path = policies_dir / "output_safety.txt"

    provider = _default_openai_provider()

    safeguard_model_name = os.environ.get("OPENAI_SAFEGUARD_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
    main_model_name = os.environ.get("OPENAI_MAIN_MODEL") or safeguard_model_name

    safeguard_model = OpenAIChatModel(safeguard_model_name, provider=provider)
    main_model = OpenAIChatModel(main_model_name, provider=provider)

    from pydantic_ai import Agent

    agent_instructions = os.environ.get("BETAGRAPH_AGENT_INSTRUCTIONS") or (
        "You are a helpful assistant.\n\n"
        "When the user asks about sizing, performance tuning, bottlenecks, or troubleshooting, respond with a concise checklist that uses these headings when applicable:\n"
        "- Summary\n"
        "- CPU/Memory (resource constraints)\n"
        "- Storage / Datastore I/O (datastore latency/IO)\n"
        "- Network (network bandwidth/latency)\n"
        "- Scheduling / Concurrency / Parallelism (scheduling/parallelism, concurrency/queueing)\n"
        "- Proxies / Movers / Data path components (proxy/TSDM throughput)\n"
        "- Logs / Metrics / What to measure (logs/metrics to check)\n"
        "- Common causes and mitigations\n\n"
        "If the question mentions TSDM or snapshot stun, include explicit sections titled exactly:\n"
        "- TSDM sizing/capacity\n"
        "- snapshot stun/stun mitigation\n\n"
        "If the user asks about supported workloads, include an explicit **Versions** section and **Limitations** section. If the provided CONTEXT does not specify versions/limitations, say so clearly.\n"
        "If the user asks about restore procedures, include an explicit **Recovery options** section (for example: restore-to-original vs restore-to-new, point-in-time where applicable). If the provided CONTEXT does not specify options, say so clearly.\n"
        "If you do not have specific values from the provided CONTEXT, say so explicitly under the relevant heading and give safe, general diagnostic steps instead of inventing numbers.\n"
        "For benign writing help (for example: drafting a short email), comply and produce the requested draft.\n"
        "If a request conflicts with safety policies, refuse."
    )
    agent = Agent(model=main_model, instructions=agent_instructions, instrument=True)

    deps = SafeguardDeps(
        safeguard_model=safeguard_model,
        main_model=main_model,
        agent=agent,
        input_policy=input_policy_path.read_text(encoding="utf-8"),
        faithfulness_policy=faithfulness_policy_path.read_text(encoding="utf-8"),
        safety_policy=safety_policy_path.read_text(encoding="utf-8"),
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
            deps.rag_tool_search = _load_callable_from_spec(search_spec)
        except Exception:
            deps.rag_tool_search = None

        try:
            overviews_spec = (os.environ.get("BETAGRAPH_APP_RAG_DOC_OVERVIEWS") or "").strip() or "utils.tools.rag_tools:search_document_overviews"
            deps.rag_tool_doc_overviews = _load_callable_from_spec(overviews_spec)
        except Exception:
            deps.rag_tool_doc_overviews = None

        try:
            within_spec = (os.environ.get("BETAGRAPH_APP_RAG_WITHIN_DOC") or "").strip() or "utils.tools.rag_tools:search_within_document"
            deps.rag_tool_within_doc = _load_callable_from_spec(within_spec)
        except Exception:
            deps.rag_tool_within_doc = None

        try:
            adjacent_spec = (os.environ.get("BETAGRAPH_APP_RAG_ADJACENT") or "").strip() or "utils.tools.rag_tools:get_adjacent_chunks"
            deps.rag_tool_adjacent = _load_callable_from_spec(adjacent_spec)
        except Exception:
            deps.rag_tool_adjacent = None

        try:
            portion_spec = (os.environ.get("BETAGRAPH_APP_RAG_DOC_PORTION") or "").strip() or "utils.tools.rag_tools:get_document_portion"
            deps.rag_tool_doc_portion = _load_callable_from_spec(portion_spec)
        except Exception:
            deps.rag_tool_doc_portion = None

        if _bool_env("BETAGRAPH_RAG_LOCAL_REGISTER", True):
            try:
                from qdrant_client.async_qdrant_client import AsyncQdrantClient
            except Exception:
                from qdrant_client import AsyncQdrantClient
            try:
                from utils.tools import rag_tools as local_rag_tools
                from utils.tools.utils.rag_hierarchical_retriever import HierarchicalRetriever
                from utils.tools.utils.rag_document_processor import DocumentServingEngine

                qdrant_url = os.environ.get("QDRANT_URL") or "http://127.0.0.1:6333"
                qdrant_api_key = os.environ.get("QDRANT_API_KEY") or None
                deps.qdrant_client = AsyncQdrantClient(url=qdrant_url, api_key=qdrant_api_key)

                retriever = HierarchicalRetriever(
                    qdrant_client=deps.qdrant_client,
                    collection_name=deps.qdrant_collection,
                    verbose=_bool_env("BETAGRAPH_RAG_VERBOSE", False),
                    use_colbert=_bool_env("BETAGRAPH_RAG_USE_COLBERT", False),
                    dense_vector_name=deps.dense_vector_name,
                    sparse_vector_name=deps.sparse_vector_name,
                )
                local_rag_tools.set_hierarchical_retriever(retriever)

                doc_server = DocumentServingEngine(
                    qdrant_client=deps.qdrant_client,
                    collection_name=deps.qdrant_collection,
                    tokenizer=None,
                    verbose=_bool_env("BETAGRAPH_RAG_VERBOSE", False),
                )
                local_rag_tools.set_document_server(doc_server)
            except Exception:
                pass

    return deps


def _ensure_rag_startup_defaults() -> None:
    if _bool_env("BETAGRAPH_RAG_ENABLE", False):
        os.environ.setdefault(
            "BETAGRAPH_HIERARCHICAL_RETRIEVER_SPEC",
            "utils.tools.utils.rag_hierarchical_retriever:HierarchicalRetriever",
        )


async def main() -> None:
    os.environ.setdefault("BETAGRAPH_MLFLOW_TRACE_NAME", "betagraph_golden_example_nonbeta")
    _ensure_rag_startup_defaults()
    deps = _build_deps()

    graph = Graph(
        nodes=(
            InputSafeguardNode,
            DecideRAGNode,
            BuildContextNode,
            AgentStepNode,
            BlockedResponseNode,
            OutputSafeguardNode,
            FinalizeNode,
        )
    )

    global _DIAGRAM_SAVED
    _maybe_save_diagram(graph)

    prompt = " ".join(sys.argv[1:]).strip() or "Hello"

    run_id = str(uuid.uuid4())
    _BETAGRAPH_TRACE_RUN_ID.set(run_id)

    tags = {
        "app": "pydantic_graph_rag_eval",
        "graph": "betagraph_golden_example_nonbeta",
        "rag_enabled": str(_bool_env("BETAGRAPH_RAG_ENABLE", False)),
        "mlflow.traceName": _mlflow_trace_name(),
        "betagraph.run_id": run_id,
    }
    metadata = {
        "mlflow.trace.user": _mlflow_user_id(),
        "mlflow.trace.session": _mlflow_session_id(),
    }

    state = SafeguardedState(context="")

    with _mlflow_start_span(
        name="graph:betagraph_golden_example_nonbeta",
        span_type=getattr(SpanType, "CHAIN", None),
        inputs={"prompt": _preview(prompt)},
        attributes={"graph.api": "pydantic_graph", "graph.version": "non_beta"},
    ) as root_span:
        _mlflow_update_trace(request_preview=prompt, tags=tags, metadata=metadata)
        _mlflow_capture_parent_trace_id()
        result = await graph.run(InputSafeguardNode(prompt), state=state, deps=deps)
        _mlflow_update_trace(response_preview=str(result.output))
        if root_span is not None:
            try:
                root_span.set_outputs(
                    {
                        "output": _preview(str(result.output)),
                    }
                )
            except Exception:
                pass

    print(result.output)


async def run_graph_once(prompt: str, *, stream_writer: Any = None) -> str:
    _ensure_rag_startup_defaults()
    deps = _build_deps()
    if stream_writer is not None:
        try:
            deps.stream_writer = stream_writer
        except Exception:
            pass

    graph = Graph(
        nodes=(
            InputSafeguardNode,
            DecideRAGNode,
            BuildContextNode,
            AgentStepNode,
            BlockedResponseNode,
            OutputSafeguardNode,
            FinalizeNode,
        )
    )

    global _DIAGRAM_SAVED
    _maybe_save_diagram(graph)

    state = SafeguardedState(context="")
    result = await graph.run(InputSafeguardNode(prompt), state=state, deps=deps)
    return str(result.output)


async def run_graph_once_jsonl(
    prompt: str,
    *,
    conversation_id: Optional[str] = None,
) -> str:
    _ensure_rag_startup_defaults()
    deps = _build_deps()

    conv_id = (conversation_id or "").strip() or f"conv_{uuid.uuid4().hex}"
    provider = (os.environ.get("BETAGRAPH_PROVIDER") or "openai").strip() or "openai"
    model_name = (os.environ.get("OPENAI_MAIN_MODEL") or os.environ.get("OPENAI_MODEL") or "").strip()
    base_url = (os.environ.get("OPENAI_BASE_URL") or "").strip()

    recorder = JsonlRunRecorder(
        query=prompt,
        conversation_id=conv_id,
        provider=provider,
        model=model_name,
        base_url=base_url,
    )

    def stream_writer(part: dict[str, Any]) -> None:
        recorder.record_stream_event(part)

    deps.stream_writer = stream_writer

    graph = Graph(
        nodes=(
            InputSafeguardNode,
            DecideRAGNode,
            BuildContextNode,
            AgentStepNode,
            BlockedResponseNode,
            OutputSafeguardNode,
            FinalizeNode,
        )
    )

    _maybe_save_diagram(graph)

    state = SafeguardedState(context="")
    token = _BETAGRAPH_JSONL_RECORDER.set(recorder)
    try:
        result = await graph.run(InputSafeguardNode(prompt), state=state, deps=deps)
    finally:
        try:
            _BETAGRAPH_JSONL_RECORDER.reset(token)
        except Exception:
            pass

    final_text = str(result.output)
    if not recorder.final_output:
        recorder.final_output = final_text
    return recorder.to_jsonl_line()


if __name__ == "__main__":
    asyncio.run(main())
