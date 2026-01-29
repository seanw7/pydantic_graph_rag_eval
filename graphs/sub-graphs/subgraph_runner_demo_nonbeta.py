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
from typing import Annotated

from pydantic_graph import BaseNode, End, Graph, GraphRunContext
from pydantic_graph.nodes import Edge


@dataclass
class ChildState:
    user_input: str = ""
    child_output: str = ""


@dataclass
class ChildDeps:
    prefix: str = "child"


@dataclass
class ChildStartNode(BaseNode[ChildState, ChildDeps, str]):
    text: str

    async def run(self, ctx: GraphRunContext[ChildState, ChildDeps]) -> Annotated["ChildEndNode", Edge("ok")]:
        ctx.state.user_input = self.text
        ctx.state.child_output = f"{ctx.deps.prefix}:{self.text.strip()}"
        return ChildEndNode()


@dataclass
class ChildEndNode(BaseNode[ChildState, ChildDeps, str]):
    async def run(self, ctx: GraphRunContext[ChildState, ChildDeps]) -> End[str]:
        return End(ctx.state.child_output)


CHILD_GRAPH = Graph(nodes=(ChildStartNode, ChildEndNode))


@dataclass
class ParentState:
    user_input: str = ""
    output: str = ""


@dataclass
class ParentDeps:
    child_prefix: str = "child"


@dataclass
class ParentStartNode(BaseNode[ParentState, ParentDeps, str]):
    text: str

    async def run(self, ctx: GraphRunContext[ParentState, ParentDeps]) -> Annotated["RunChildGraphNode", Edge("run")]:
        ctx.state.user_input = self.text
        return RunChildGraphNode()


@dataclass
class RunChildGraphNode(BaseNode[ParentState, ParentDeps, str]):
    async def run(self, ctx: GraphRunContext[ParentState, ParentDeps]) -> Annotated["ParentEndNode", Edge("ok")]:
        child_state = ChildState(user_input=ctx.state.user_input)
        child_deps = ChildDeps(prefix=ctx.deps.child_prefix)
        result = await CHILD_GRAPH.run(ChildStartNode(ctx.state.user_input), state=child_state, deps=child_deps)
        ctx.state.output = f"parent:subgraph_result={result.output}"
        return ParentEndNode()


@dataclass
class ParentEndNode(BaseNode[ParentState, ParentDeps, str]):
    async def run(self, ctx: GraphRunContext[ParentState, ParentDeps]) -> End[str]:
        return End(ctx.state.output)


PARENT_GRAPH = Graph(nodes=(ParentStartNode, RunChildGraphNode, ParentEndNode))


async def main() -> None:
    state = ParentState()
    deps = ParentDeps(child_prefix="demo")
    result = await PARENT_GRAPH.run(ParentStartNode("hello"), state=state, deps=deps)
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
