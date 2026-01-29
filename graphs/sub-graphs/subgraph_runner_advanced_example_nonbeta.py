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
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Optional

from pydantic_graph import BaseNode, End, Graph, GraphRunContext
from pydantic_graph.nodes import Edge


@dataclass
class ChildState:
    user_input: str = ""
    output: str = ""


@dataclass
class ChildDeps:
    emit: Optional[Callable[[dict[str, Any]], Any]] = None


@dataclass
class ChildStartNode(BaseNode[ChildState, ChildDeps, str]):
    text: str

    async def run(self, ctx: GraphRunContext[ChildState, ChildDeps]) -> Annotated["ChildEndNode", Edge("ok")]:
        ctx.state.user_input = self.text
        if callable(getattr(ctx.deps, "emit", None)):
            ctx.deps.emit({"type": "child-start", "data": {"text": self.text}})
        ctx.state.output = f"child_processed:{self.text.strip()}"
        return ChildEndNode()


@dataclass
class ChildEndNode(BaseNode[ChildState, ChildDeps, str]):
    async def run(self, ctx: GraphRunContext[ChildState, ChildDeps]) -> End[str]:
        if callable(getattr(ctx.deps, "emit", None)):
            ctx.deps.emit({"type": "child-end", "data": {"output": ctx.state.output}})
        return End(ctx.state.output)


CHILD_GRAPH = Graph(nodes=(ChildStartNode, ChildEndNode))


@dataclass
class ParentState:
    user_input: str = ""
    output: str = ""


@dataclass
class ParentDeps:
    emit: Optional[Callable[[dict[str, Any]], Any]] = None


def _emit_with_prefix(prefix: str, emit: Optional[Callable[[dict[str, Any]], Any]]) -> Callable[[dict[str, Any]], Any]:
    def _inner(payload: dict[str, Any]) -> Any:
        if not callable(emit):
            return None
        p = dict(payload or {})
        t = str(p.get("type") or "")
        if t:
            p["type"] = f"{prefix}{t}"
        return emit(p)

    return _inner


@dataclass
class ParentStartNode(BaseNode[ParentState, ParentDeps, str]):
    text: str

    async def run(self, ctx: GraphRunContext[ParentState, ParentDeps]) -> Annotated["RunChildGraphNode", Edge("run")]:
        ctx.state.user_input = self.text
        if callable(getattr(ctx.deps, "emit", None)):
            ctx.deps.emit({"type": "parent-start", "data": {"text": self.text}})
        return RunChildGraphNode()


@dataclass
class RunChildGraphNode(BaseNode[ParentState, ParentDeps, str]):
    async def run(self, ctx: GraphRunContext[ParentState, ParentDeps]) -> Annotated["ParentEndNode", Edge("ok")]:
        child_state = ChildState(user_input=ctx.state.user_input)
        child_deps = ChildDeps(emit=_emit_with_prefix("subgraph:", getattr(ctx.deps, "emit", None)))
        result = await CHILD_GRAPH.run(ChildStartNode(ctx.state.user_input), state=child_state, deps=child_deps)
        ctx.state.output = f"parent_received:{result.output}"
        return ParentEndNode()


@dataclass
class ParentEndNode(BaseNode[ParentState, ParentDeps, str]):
    async def run(self, ctx: GraphRunContext[ParentState, ParentDeps]) -> End[str]:
        if callable(getattr(ctx.deps, "emit", None)):
            ctx.deps.emit({"type": "parent-end", "data": {"output": ctx.state.output}})
        return End(ctx.state.output)


PARENT_GRAPH = Graph(nodes=(ParentStartNode, RunChildGraphNode, ParentEndNode))


def _stdout_emit(payload: dict[str, Any]) -> None:
    print(payload)


async def main() -> None:
    state = ParentState()
    deps = ParentDeps(emit=_stdout_emit)
    result = await PARENT_GRAPH.run(ParentStartNode("hello"), state=state, deps=deps)
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
