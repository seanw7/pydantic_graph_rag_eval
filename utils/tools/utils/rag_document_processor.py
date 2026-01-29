"""
Intelligent Document Serving Engine

Handles smart content delivery based on document size and AI context budget.
Supports multiple retrieval modes for large documents.
"""

from dataclasses import dataclass
import os
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel

try:
    from qdrant_client.async_qdrant_client import AsyncQdrantClient
except Exception:  # pragma: no cover
    from qdrant_client import AsyncQdrantClient

try:
    from transformers import AutoTokenizer  # type: ignore
except Exception:  # pragma: no cover
    AutoTokenizer = None


@dataclass
class _LocalQueueSettings:
    qdrant_collection: str = os.environ.get("QDRANT_COLLECTION") or "dell_ppdm_rag_docs"
    ai_context_safety_margin: int = int(os.environ.get("AI_CONTEXT_SAFETY_MARGIN") or "256")
    embedding_tokenizer_model: str = os.environ.get("EMBEDDING_TOKENIZER_MODEL") or "gpt2"


try:
    from queue_system.shared.config import queue_settings as queue_settings  # type: ignore
except Exception:  # pragma: no cover
    queue_settings = _LocalQueueSettings()


class DocumentContent(BaseModel):
    """Document content with serving metadata."""

    document_id: str
    document_name: str
    content_type: Literal["full", "summary", "portion", "chunks"]
    content: str
    token_count: int
    message: str
    actions_available: List[str] = []
    metadata: Dict[str, Any] = {}


class DocumentServingEngine:
    """
    Intelligent document content serving based on size and context budget.

    Strategies:
    1. Full document: If fits in context budget
    2. Summary + options: If document is large but < total context
    3. Summary only + portions: If document exceeds total context limit
    4. Chunk-based: For targeted information retrieval
    """

    def __init__(
        self,
        qdrant_client: AsyncQdrantClient,
        collection_name: Optional[str] = None,
        tokenizer: Optional[Any] = None,
        verbose: bool = False,
    ):
        """
        Initialize document serving engine.

        Args:
            qdrant_client: Qdrant client
            collection_name: Collection name
            tokenizer: AutoTokenizer for accurate token counting (or loads default)
            verbose: Enable verbose output
        """
        self.client = qdrant_client
        self.collection_name = collection_name or queue_settings.qdrant_collection
        self.verbose = verbose

        # Load tokenizer for accurate token counting
        if tokenizer:
            self.tokenizer = tokenizer
        else:
            if AutoTokenizer is None:
                raise RuntimeError(
                    "transformers is required to construct DocumentServingEngine without passing a tokenizer. "
                    "Install it (pip install transformers) or pass a tokenizer instance."
                )
            if self.verbose:
                print("🔄 Loading tokenizer for accurate token counting...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                queue_settings.embedding_tokenizer_model
            )

    def count_tokens(self, text: str) -> int:
        """
        Accurately count tokens in text using the tokenizer.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    async def get_document_intelligently(
        self,
        document_id: str,
        ai_context_limit: int,
        ai_current_usage: int,
        retrieval_mode: str = "auto",
    ) -> DocumentContent:
        """
        Intelligently serve document content based on size and context budget.

        Args:
            document_id: Document to retrieve
            ai_context_limit: AI's maximum context window (e.g., 128k)
            ai_current_usage: Tokens already used in conversation
            retrieval_mode: "auto", "summary_only", "full", "portion"

        Returns:
            DocumentContent with appropriate content and recommendations
        """
        # Retrieve document metadata
        doc_points = await self.client.retrieve(
            collection_name=self.collection_name, ids=[document_id]
        )

        if not doc_points:
            return DocumentContent(
                document_id=document_id,
                document_name="Unknown",
                content_type="summary",
                content="Document not found",
                token_count=0,
                message="Document not found in collection",
                actions_available=[],
            )

        doc = doc_points[0]
        doc_payload = doc.payload
        doc_token_count = doc_payload.get("token_count", 0)
        doc_name = doc_payload.get("document_name", "Unknown")
        summary_text = doc_payload.get("summary_text", "")
        summary_token_count = self.count_tokens(summary_text)  # Accurate token count
        available_budget = (
            ai_context_limit
            - ai_current_usage
            - queue_settings.ai_context_safety_margin
        )

        if self.verbose:
            print("\n📊 Document Serving Analysis:")
            print(f"   Document: {doc_name}")
            print(f"   Document size: {doc_token_count:,} tokens")
            print(f"   AI context limit: {ai_context_limit:,} tokens")
            print(f"   Current usage: {ai_current_usage:,} tokens")
            print(f"   Available budget: {available_budget:,} tokens")

        # Auto mode: decide best strategy
        if retrieval_mode == "auto":
            if doc_token_count <= available_budget:
                # Document fits entirely in current budget
                return DocumentContent(
                    document_id=document_id,
                    document_name=doc_name,
                    content_type="full",
                    content=doc_payload.get("text", ""),
                    token_count=doc_token_count,
                    message="✅ Full document returned (fits in your current context budget)",
                    metadata={
                        "fits_completely": True,
                        "percentage_of_budget": (doc_token_count / available_budget)
                        * 100,
                    },
                )

            elif doc_token_count <= ai_context_limit:
                # Document fits in total context but not current budget
                return DocumentContent(
                    document_id=document_id,
                    document_name=doc_name,
                    content_type="summary",
                    content=summary_text,
                    token_count=summary_token_count,
                    message=(
                        f"⚠️ Document is {doc_token_count:,} tokens (you have {available_budget:,} available). "
                        f"Summary provided. Request specific portions or chunks if needed."
                    ),
                    actions_available=[
                        f"get_document_portion('{document_id}', 'first_20_percent')",
                        f"search_within_document('{document_id}', '<your_query>')",
                        f"get_chunk_range('{document_id}', start=0, count=10)",
                    ],
                    metadata={
                        "fits_in_total_context": True,
                        "tokens_needed": doc_token_count - available_budget,
                        "chunk_count": doc_payload.get("chunk_count", 0),
                    },
                )

            else:
                # Document exceeds AI's total context limit
                estimated_chunks_in_budget = (
                    available_budget // 200
                )  # ~200 tokens per chunk
                return DocumentContent(
                    document_id=document_id,
                    document_name=doc_name,
                    content_type="summary",
                    content=summary_text,
                    token_count=summary_token_count,
                    message=(
                        f"❌ Document is {doc_token_count:,} tokens (exceeds {ai_context_limit:,} limit). "
                        f"Summary provided. Use chunk-based or portion-based retrieval."
                    ),
                    actions_available=[
                        f"search_within_document('{document_id}', '<query>') - Find relevant sections",
                        f"get_document_portion('{document_id}', 'percentage:0-15') - Get first 15% (~{doc_token_count * 0.15:.0f} tokens)",
                        f"get_chunk_range('{document_id}', start=0, count={min(10, estimated_chunks_in_budget)}) - Get first chunks",
                    ],
                    metadata={
                        "exceeds_context_limit": True,
                        "excess_tokens": doc_token_count - ai_context_limit,
                        "chunk_count": doc_payload.get("chunk_count", 0),
                        "estimated_chunks_in_budget": estimated_chunks_in_budget,
                    },
                )

        # Explicit modes
        elif retrieval_mode == "summary_only":
            return DocumentContent(
                document_id=document_id,
                document_name=doc_name,
                content_type="summary",
                content=summary_text,
                token_count=summary_token_count,
                message="Summary returned as requested",
                metadata={"full_document_tokens": doc_token_count},
            )

        elif retrieval_mode == "full":
            if doc_token_count > available_budget:
                return DocumentContent(
                    document_id=document_id,
                    document_name=doc_name,
                    content_type="summary",
                    content=summary_text,
                    token_count=summary_token_count,
                    message=(
                        f"⚠️ Cannot return full document: {doc_token_count:,} tokens exceeds "
                        f"available budget of {available_budget:,} tokens. Summary provided instead."
                    ),
                    actions_available=[
                        "Request smaller portion or use chunk-based retrieval"
                    ],
                )
            else:
                return DocumentContent(
                    document_id=document_id,
                    document_name=doc_name,
                    content_type="full",
                    content=doc_payload.get("text", ""),
                    token_count=doc_token_count,
                    message="Full document returned as requested",
                )

        else:
            # Unknown mode, return summary
            return DocumentContent(
                document_id=document_id,
                document_name=doc_name,
                content_type="summary",
                content=summary_text,
                token_count=summary_token_count,
                message=f"Unknown retrieval mode '{retrieval_mode}', returning summary",
            )

    async def get_document_portion(
        self, document_id: str, portion_spec: str
    ) -> DocumentContent:
        """
        Retrieve a specific portion of a document using flexible, LLM-friendly specifications.

        This method supports three types of portion specifications: exact percentages,
        named fractions, and sequential chunk ranges. It intelligently suggests related
        portions to enable natural navigation through large documents.

        Args:
            document_id (str):
                UUID of the document to retrieve content from. This is the ID of the
                full_document point in Qdrant.

            portion_spec (str):
                Specification of which portion to retrieve. Supports multiple formats:

                **1. Percentage Ranges** (explicit character-based slicing):
                    - Format: "percentage:X-Y" where X and Y are integers 0-100
                    - Examples:
                        * "percentage:0-20"   → First 20% of document
                        * "percentage:50-75"  → Middle section (50% to 75%)
                        * "percentage:80-100" → Last 20% of document
                    - Use case: Precise control over document coverage

                **2. Named Fractions** (natural language portions):
                    Halves (50% each):
                        * "first_half"  → 0-50% of document
                        * "second_half" → 50-100% of document

                    Thirds (~33% each):
                        * "first_third"  → 0-33% of document
                        * "second_third" → 33-67% of document
                        * "third_third"  → 67-100% of document
                        * "last_third"   → Alias for third_third

                    Quarters (25% each):
                        * "first_quarter"  → 0-25% of document
                        * "second_quarter" → 25-50% of document
                        * "third_quarter"  → 50-75% of document
                        * "last_quarter"   → 75-100% of document

                    Approximate Sections:
                        * "beginning" → 0-20% (introduction/overview)
                        * "middle"    → 40-60% (core content)
                        * "end"       → 80-100% (conclusion/summary)

                    - Use case: When LLM or user wants natural language navigation

                **3. Chunk Ranges** (sequential chunk retrieval):
                    - Format: "chunks:X-Y" where X and Y are chunk positions (0-indexed)
                    - Examples:
                        * "chunks:0-10"  → First 11 chunks (positions 0 through 10)
                        * "chunks:50-75" → Chunks at positions 50 through 75
                    - Note: Uses position in sorted sequence, not chunk_index values
                    - Use case: When you need specific chunks after search/discovery

        Returns:
            DocumentContent: Object containing:
                - document_id: The requested document ID
                - document_name: Human-readable document name
                - content_type: Always "portion"
                - content: The actual text content of the requested portion
                - token_count: Accurate token count of the returned content
                - message: Human-readable description of what was returned
                - actions_available: List of suggested next API calls for navigation
                - metadata: Dict with portion details (spec, percentages/chunks, counts)

        Intelligent Navigation Suggestions:
            The method detects named portions and suggests semantically related portions:

            - "first_half"     → Suggests "second_half"
            - "second_third"   → Suggests "first_third" and "third_third"
            - "middle"         → Suggests "beginning" and "end"
            - "percentage:X-Y" → Suggests adjacent 20% chunks (respects 0-100% bounds)
            - "chunks:X-Y"     → Suggests previous and next chunk ranges

            This enables LLMs to naturally navigate documents without knowing exact ranges.

        Example Workflows:

            1. Progressive Reading (Halves):
                >>> result = await engine.get_document_portion(doc_id, "first_half")
                >>> # Returns first 50% + suggests "second_half"
                >>> result = await engine.get_document_portion(doc_id, "second_half")
                >>> # Returns remaining 50%

            2. Skim Document (Approximate):
                >>> intro = await engine.get_document_portion(doc_id, "beginning")
                >>> conclusion = await engine.get_document_portion(doc_id, "end")
                >>> # Quickly get overview without reading full document

            3. Precise Extraction (Percentage):
                >>> section = await engine.get_document_portion(doc_id, "percentage:30-45")
                >>> # Get exact 30%-45% range for focused analysis

            4. Chunk-Based Context (After Search):
                >>> # After finding relevant chunk at position 120
                >>> context = await engine.get_document_portion(doc_id, "chunks:115-125")
                >>> # Get surrounding context for that chunk

        Error Handling:
            - If document_id not found: Returns error message in content field
            - If portion_spec invalid: Returns error with valid format examples
            - Percentages/chunks clamped to valid ranges (no out-of-bounds errors)

        Notes:
            - Token counts use the configured tokenizer for accuracy
            - Chunk ranges use sequential position, not chunk_index (handles merging)
            - Percentage ranges are character-based (may not align with token boundaries)
            - All suggestions respect document boundaries (0-100%, existing chunks)

        See Also:
            - get_document_intelligently(): Automatic serving based on context budget
            - search_within_document(): Find relevant chunks within a document
        """
        # Retrieve document
        doc_points = await self.client.retrieve(
            collection_name=self.collection_name, ids=[document_id]
        )

        if not doc_points:
            return DocumentContent(
                document_id=document_id,
                document_name="Unknown",
                content_type="portion",
                content="Document not found",
                token_count=0,
                message="Document not found",
            )

        doc = doc_points[0]
        doc_payload = doc.payload
        full_text = doc_payload.get("text", "")
        doc_name = doc_payload.get("document_name", "Unknown")

        # Parse portion specification
        if portion_spec.startswith("percentage:"):
            # Extract percentage range
            range_str = portion_spec.split(":")[1]
            start_pct, end_pct = map(int, range_str.split("-"))

            # Calculate character positions
            start_char = int(len(full_text) * (start_pct / 100))
            end_char = int(len(full_text) * (end_pct / 100))

            portion_text = full_text[start_char:end_char]
            portion_tokens = self.count_tokens(portion_text)  # Accurate token count

            # Determine adjacent portions (intelligently suggest named or percentage portions)
            actions = []

            # Detect if this matches a named portion and suggest the complementary portion
            if (start_pct, end_pct) == (0, 50):
                # This is first_half, suggest second_half
                actions.append(
                    f"get_document_portion('{document_id}', 'second_half') - Get second half"
                )
            elif (start_pct, end_pct) == (50, 100):
                # This is second_half, suggest first_half
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'first_half') - Get first half",
                )
            elif (start_pct, end_pct) == (0, 33):
                # This is first_third, suggest second_third
                actions.append(
                    f"get_document_portion('{document_id}', 'second_third') - Get second third"
                )
            elif (start_pct, end_pct) == (33, 67):
                # This is second_third, suggest adjacent thirds
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'first_third') - Get first third",
                )
                actions.append(
                    f"get_document_portion('{document_id}', 'third_third') - Get third third"
                )
            elif (start_pct, end_pct) == (67, 100):
                # This is third_third, suggest second_third
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'second_third') - Get second third",
                )
            elif (start_pct, end_pct) == (0, 25):
                # This is first_quarter, suggest next quarters
                actions.append(
                    f"get_document_portion('{document_id}', 'second_quarter') - Get second quarter"
                )
            elif (start_pct, end_pct) == (25, 50):
                # This is second_quarter, suggest adjacent quarters
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'first_quarter') - Get first quarter",
                )
                actions.append(
                    f"get_document_portion('{document_id}', 'third_quarter') - Get third quarter"
                )
            elif (start_pct, end_pct) == (50, 75):
                # This is third_quarter, suggest adjacent quarters
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'second_quarter') - Get second quarter",
                )
                actions.append(
                    f"get_document_portion('{document_id}', 'last_quarter') - Get last quarter"
                )
            elif (start_pct, end_pct) == (75, 100):
                # This is last_quarter, suggest third_quarter
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'third_quarter') - Get third quarter",
                )
            elif (start_pct, end_pct) == (0, 20):
                # This is beginning, suggest middle or next portion
                actions.append(
                    f"get_document_portion('{document_id}', 'middle') - Get middle section"
                )
                actions.append(
                    f"get_document_portion('{document_id}', 'percentage:20-40') - Get next 20%"
                )
            elif (start_pct, end_pct) == (40, 60):
                # This is middle, suggest beginning and end
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'beginning') - Get beginning section",
                )
                actions.append(
                    f"get_document_portion('{document_id}', 'end') - Get end section"
                )
            elif (start_pct, end_pct) == (80, 100):
                # This is end, suggest middle or previous portion
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'percentage:60-80') - Get previous 20%",
                )
                actions.insert(
                    0,
                    f"get_document_portion('{document_id}', 'middle') - Get middle section",
                )
            else:
                # Default behavior for arbitrary percentage ranges
                if start_pct > 0:
                    prev_start = max(0, start_pct - 20)
                    prev_delta = start_pct - prev_start
                    prev_portion = f"percentage:{prev_start}-{start_pct}"
                    actions.append(
                        f"get_document_portion('{document_id}', '{prev_portion}') - Get previous {prev_delta}%"
                    )

                if end_pct < 100:
                    next_end = min(100, end_pct + 20)
                    next_delta = next_end - end_pct
                    next_portion = f"percentage:{end_pct}-{next_end}"
                    actions.append(
                        f"get_document_portion('{document_id}', '{next_portion}') - Get next {next_delta}%"
                    )

            return DocumentContent(
                document_id=document_id,
                document_name=doc_name,
                content_type="portion",
                content=portion_text,
                token_count=portion_tokens,
                message=f"Document portion: {start_pct}%-{end_pct}%",
                actions_available=actions,
                metadata={
                    "portion_spec": portion_spec,
                    "start_percentage": start_pct,
                    "end_percentage": end_pct,
                },
            )

        elif portion_spec in [
            "first_quarter",
            "second_quarter",
            "third_quarter",
            "last_quarter",
            "first_half",
            "second_half",
            "first_third",
            "second_third",
            "third_third",
            "last_third",
            "beginning",
            "middle",
            "end",
        ]:
            # Convert named portions to percentage ranges
            named_portions = {
                # Quarters
                "first_quarter": (0, 25),
                "second_quarter": (25, 50),
                "third_quarter": (50, 75),
                "last_quarter": (75, 100),
                # Halves
                "first_half": (0, 50),
                "second_half": (50, 100),
                # Thirds
                "first_third": (0, 33),
                "second_third": (33, 67),
                "third_third": (67, 100),
                "last_third": (67, 100),  # Alias for third_third
                # Approximate sections
                "beginning": (0, 20),
                "middle": (40, 60),
                "end": (80, 100),
            }
            start_pct, end_pct = named_portions[portion_spec]

            # Use percentage logic
            return await self.get_document_portion(
                document_id, f"percentage:{start_pct}-{end_pct}"
            )

        elif portion_spec.startswith("chunks:"):
            # Extract chunk range: "chunks:0-20" -> get chunks 0 through 20
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            range_str = portion_spec.split(":")[1]
            start_chunk, end_chunk = map(int, range_str.split("-"))

            # Get parent_document_id (for chunks, document_id IS the parent_document_id)
            parent_document_id = document_id

            # Retrieve chunks in the specified range
            filter_conditions = Filter(
                must=[
                    FieldCondition(
                        key="parent_document_id",
                        match=MatchValue(value=parent_document_id),
                    ),
                    FieldCondition(key="content_type", match=MatchValue(value="chunk")),
                ]
            )

            # Scroll through all chunks
            all_chunks = []
            offset = None

            while True:
                scroll_result = await self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=filter_conditions,
                    limit=1000,
                    offset=offset,
                )

                points, next_offset = scroll_result
                all_chunks.extend(points)

                if next_offset is None:
                    break
                offset = next_offset

            # Sort by chunk_index
            all_chunks.sort(key=lambda p: p.payload.get("chunk_index", 0))

            # Get the requested slice (by position, not index)
            total_chunks = len(all_chunks)
            start_pos = min(start_chunk, total_chunks)
            end_pos = min(end_chunk + 1, total_chunks)  # +1 because slice is exclusive

            selected_chunks = all_chunks[start_pos:end_pos]

            # Combine chunk texts
            chunk_texts = [chunk.payload.get("text", "") for chunk in selected_chunks]
            combined_text = "\n\n---\n\n".join(chunk_texts)
            combined_tokens = self.count_tokens(combined_text)

            # Determine adjacent chunk ranges
            prev_range = None
            next_range = None

            if start_chunk > 0:
                prev_start = max(0, start_chunk - 20)
                prev_end = start_chunk - 1
                prev_range = f"chunks:{prev_start}-{prev_end}"

            if end_chunk < total_chunks - 1:
                next_start = end_chunk + 1
                next_end = min(total_chunks - 1, end_chunk + 20)
                next_range = f"chunks:{next_start}-{next_end}"

            actions = []
            if prev_range:
                actions.append(
                    f"get_document_portion('{document_id}', '{prev_range}') - Get previous chunks"
                )
            if next_range:
                actions.append(
                    f"get_document_portion('{document_id}', '{next_range}') - Get next chunks"
                )

            return DocumentContent(
                document_id=document_id,
                document_name=doc_name,
                content_type="portion",
                content=combined_text,
                token_count=combined_tokens,
                message=f"Chunks {start_chunk}-{end_chunk} (positions {start_pos}-{end_pos - 1} of {total_chunks} total)",
                actions_available=actions,
                metadata={
                    "portion_spec": portion_spec,
                    "start_chunk": start_chunk,
                    "end_chunk": end_chunk,
                    "total_chunks": total_chunks,
                    "chunks_returned": len(selected_chunks),
                },
            )

        else:
            return DocumentContent(
                document_id=document_id,
                document_name=doc_name,
                content_type="portion",
                content="",
                token_count=0,
                message=f"Unknown portion specification: '{portion_spec}'. Use 'percentage:X-Y', 'chunks:X-Y', or named portions like 'first_half', 'beginning', 'middle', 'end', etc.",
                actions_available=[
                    f"get_document_portion('{document_id}', 'first_half') - Get first 50%",
                    f"get_document_portion('{document_id}', 'beginning') - Get beginning (0-20%)",
                    f"get_document_portion('{document_id}', 'percentage:0-20') - Get first 20%",
                    f"get_document_portion('{document_id}', 'chunks:0-10') - Get first 10 chunks",
                ],
            )
