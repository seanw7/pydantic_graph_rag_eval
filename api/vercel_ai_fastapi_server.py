# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pydantic-ai",
#     "pydantic-graph",
#     "fastapi",
#     "uvicorn",
#     "python-dotenv",
#     "mlflow",
# ]
# ///
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import AliasChoices, BaseModel, Field

from graphs.betagraph_golden_example_nonbeta import run_graph_once, run_graph_once_jsonl


app = FastAPI()


class ChatMessage(BaseModel):
    role: str = Field(default="user")
    content: str = Field(default="")


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(default_factory=list)
    prompt: Optional[str] = Field(default=None)
    conversation_id: Optional[str] = Field(default=None, validation_alias=AliasChoices("conversation_id", "conversationId", "id"))


def _debug_enabled() -> bool:
    return (os.environ.get("BETAGRAPH_DEBUG") or "").strip().lower() in {"1", "true", "yes", "on"}


def _dbg(label: str, value: Any = None) -> None:
    if not _debug_enabled():
        return
    if value is None:
        print(f"[betagraph][debug] {label}", file=sys.stderr)
    else:
        print(f"[betagraph][debug] {label}: {value}", file=sys.stderr)


@app.on_event("startup")
async def _startup() -> None:
    try:
        from dotenv import load_dotenv

        repo_root = Path(__file__).resolve().parents[1]
        dotenv_path = repo_root / ".env"
        if dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)
    except Exception:
        _dbg("dotenv_load_error")

    os.environ.setdefault(
        "BETAGRAPH_HIERARCHICAL_RETRIEVER_SPEC",
        "utils.tools.utils.rag_hierarchical_retriever:HierarchicalRetriever",
    )


def _sse_encode(part: dict[str, Any]) -> str:
    return f"data: {json.dumps(part, ensure_ascii=False)}\n\n"


def _extract_user_prompt(payload: dict[str, Any]) -> str:
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    return "Hello"


def _extract_conversation_id(payload: dict[str, Any]) -> Optional[str]:
    for key in ("conversation_id", "conversationId", "id"):
        v = payload.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> StreamingResponse:
    data = payload.model_dump()
    prompt = _extract_user_prompt(data)

    # Ensure agent token streaming is enabled for this request.
    os.environ.setdefault("BETAGRAPH_STREAM_AGENT", "1")

    queue: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue()

    def stream_writer(part: dict[str, Any]) -> None:
        try:
            queue.put_nowait(part)
        except Exception:
            _dbg("sse_queue_put_error")

    async def run_graph_task() -> None:
        try:
            # This will stream intermediate events via deps.stream_writer.
            final_text = await run_graph_once(prompt, stream_writer=stream_writer)
            # Ensure there's always a final message in the stream even if token streaming is disabled.
            stream_writer({"type": "final", "text": final_text})
        except Exception as e:
            stream_writer({"type": "error", "error": str(e)})
        finally:
            try:
                queue.put_nowait(None)
            except Exception:
                _dbg("sse_queue_close_error")

    task = asyncio.create_task(run_graph_task())

    async def event_stream() -> AsyncIterator[str]:
        # Let the client know we're using the AI SDK UI message stream.
        yield _sse_encode({"type": "data-graph-status", "data": {"node": "graph", "phase": "start"}, "transient": True})
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield _sse_encode(item)
        finally:
            if not task.done():
                task.cancel()
            yield _sse_encode({"type": "data-graph-status", "data": {"node": "graph", "phase": "end"}, "transient": True})

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "x-vercel-ai-ui-message-stream": "v1",
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


@app.post("/api/chat_jsonl")
async def chat_jsonl(payload: ChatRequest) -> StreamingResponse:
    data = payload.model_dump()
    prompt = _extract_user_prompt(data)
    conversation_id = (payload.conversation_id or "").strip() or None

    async def event_stream() -> AsyncIterator[str]:
        line = await run_graph_once_jsonl(prompt, conversation_id=conversation_id)
        if not line.endswith("\n"):
            line += "\n"
        try:
            enabled = (os.environ.get("BETAGRAPH_JSONL_SAVE_ENABLE") or "").strip().lower() in {"1", "true", "yes", "on"}
            if enabled:
                repo_root = Path(__file__).resolve().parents[1]
                raw_path = (os.environ.get("BETAGRAPH_JSONL_SAVE_PATH") or "").strip() or "results/chat_jsonl_runs.jsonl"
                p = Path(raw_path).expanduser()
                out_path = p if p.is_absolute() else (repo_root / p)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(line)
        except Exception:
            _dbg("jsonl_persist_error")
        yield line

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
    }
    return StreamingResponse(event_stream(), media_type="application/jsonl", headers=headers)
