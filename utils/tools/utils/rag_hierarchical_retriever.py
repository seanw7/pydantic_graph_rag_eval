"""Hierarchical Retrieval System

Two-stage retrieval:
1. Search full_documents for top N parents (using hybrid search)
2. For each parent, search chunks for top K relevant chunks
3. Support adjacent chunk navigation and context expansion
"""

from dataclasses import dataclass
import os
from typing import List, Dict, Any, Optional

try:
    from qdrant_client.async_qdrant_client import AsyncQdrantClient
except Exception:  # pragma: no cover
    from qdrant_client import AsyncQdrantClient

from qdrant_client import models
from qdrant_client.models import Filter, FieldCondition, MatchValue
from pydantic import BaseModel


@dataclass
class _LocalQueueSettings:
    qdrant_url: str = os.environ.get("QDRANT_URL") or "http://127.0.0.1:6333"
    qdrant_api_key: str = os.environ.get("QDRANT_API_KEY") or ""
    qdrant_collection: str = os.environ.get("QDRANT_COLLECTION") or "dell_ppdm_rag_docs"
    qdrant_dense_embedding_model: str = os.environ.get("QDRANT_DENSE_EMBEDDING_MODEL") or "BAAI/bge-m3"
    flagembedding_use_fp16: bool = (os.environ.get("FLAGEMBEDDING_USE_FP16") or "").strip().lower() in {"1", "true", "yes", "on"}
    ai_context_safety_margin: int = int(os.environ.get("AI_CONTEXT_SAFETY_MARGIN") or "256")
    dense_vector_name: str = os.environ.get("QDRANT_DENSE_VECTOR_NAME") or "dense"
    sparse_vector_name: str = os.environ.get("QDRANT_SPARSE_VECTOR_NAME") or "sparse"
    colbert_vector_name: str = os.environ.get("QDRANT_COLBERT_VECTOR_NAME") or "colbert"


queue_settings = _LocalQueueSettings()


class ChunkResult(BaseModel):
    """Single chunk result with metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    text: str
    token_count: int
    relevance_score: float
    label: Optional[str] = None
    position_in_document: str  # e.g., "23 of 67 chunks (34%)"


class ParentDocumentResult(BaseModel):
    """Parent document with relevant chunks."""

    document_id: str
    document_name: str
    document_class: str
    token_count: int
    chunk_count: int
    relevance_score: float
    summary: Optional[Dict[str, Any]] = None
    summary_text: Optional[str] = None
    relevant_chunks: List[ChunkResult] = []
    can_fit_in_context: bool
    recommended_action: str


class RetrievalResult(BaseModel):
    """Complete hierarchical retrieval result."""

    query: str
    parent_documents: List[ParentDocumentResult]
    total_parents_found: int
    total_chunks_returned: int
    retrieval_strategy: str


class HierarchicalRetriever:
    """
    Intelligent hierarchical retrieval with context-aware document serving.

    Features:
    - Two-stage hierarchical search (parents → chunks)
    - Hybrid search (dense + sparse + optional ColBERT)
    - Adjacent chunk navigation
    - Context budget management
    - Smart document portion retrieval
    """

    def __init__(
        self,
        qdrant_client: Optional[AsyncQdrantClient] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[Any] = None,
        verbose: bool = False,
        use_colbert: bool = False,
        dense_vector_name: Optional[str] = None,
        sparse_vector_name: Optional[str] = None,
        colbert_vector_name: Optional[str] = None,
    ):
        """
        Initialize hierarchical retriever.

        Args:
            qdrant_client: Async Qdrant client
            collection_name: Collection name
            embedding_model: BGE-M3 model for query embedding
            verbose: Enable verbose output
        """
        self.client = qdrant_client or self._create_qdrant_client()
        self.collection_name = collection_name or queue_settings.qdrant_collection
        self.verbose = verbose
        self.use_colbert = use_colbert
        self.dense_vector_name = dense_vector_name or getattr(queue_settings, "dense_vector_name", "dense")
        self.sparse_vector_name = sparse_vector_name or getattr(queue_settings, "sparse_vector_name", "sparse")
        self.colbert_vector_name = colbert_vector_name or getattr(queue_settings, "colbert_vector_name", "colbert")

        # Load embedding model if not provided
        if embedding_model:
            self.model = embedding_model
        else:
            try:
                from FlagEmbedding import BGEM3FlagModel  # type: ignore
            except Exception as e:  # pragma: no cover
                raise RuntimeError(
                    "FlagEmbedding is required to use HierarchicalRetriever without providing embedding_model. "
                    "Install it (pip install FlagEmbedding) or pass an embedding_model instance. "
                    f"Original import error: {e}"
                )

            if self.verbose:
                print("🔄 Loading BGE-M3 model for retrieval...")
            self.model = BGEM3FlagModel(
                getattr(queue_settings, "qdrant_dense_embedding_model", "BAAI/bge-m3"),
                use_fp16=getattr(queue_settings, "flagembedding_use_fp16", False),
            )

    def _create_qdrant_client(self) -> AsyncQdrantClient:
        """Create Qdrant client from settings."""
        return AsyncQdrantClient(
            url=getattr(queue_settings, "qdrant_url", "http://127.0.0.1:6333"),
            api_key=getattr(queue_settings, "qdrant_api_key", ""),
        )

    def _create_sparse_vector(self, sparse_data: Dict[str, Any]) -> models.SparseVector:
        """
        Create Qdrant SparseVector from BGE-M3 sparse embedding.

        Args:
            sparse_data: Dictionary mapping token IDs to weights from BGE-M3

        Returns:
            Qdrant SparseVector object
        """
        sparse_indices = []
        sparse_values = []

        for key, value in sparse_data.items():
            if float(value) > 0:  # Only include positive weights
                if isinstance(key, str):
                    if key.isdigit():
                        key = int(key)
                    else:
                        continue  # Skip non-numeric string keys
                sparse_indices.append(key)
                sparse_values.append(float(value))

        return models.SparseVector(indices=sparse_indices, values=sparse_values)

    def _extract_label(self, payload: Dict[str, Any]) -> Optional[str]:
        """
        Extract primary label from chunk payload.

        Handles new nested structure: chunk_metadata.enriched.doc_item_labels[]
        Returns first label if available, otherwise None.

        Args:
            payload: Chunk payload dictionary

        Returns:
            Primary label string or None
        """
        # Try new nested structure first
        chunk_metadata = payload.get("chunk_metadata", {})
        if isinstance(chunk_metadata, dict):
            enriched = chunk_metadata.get("enriched", {})
            if isinstance(enriched, dict):
                labels = enriched.get("doc_item_labels", [])
                if isinstance(labels, list) and len(labels) > 0:
                    return labels[0]  # Return first label as primary

        # Fallback to old flat structure (if it exists)
        return payload.get("label")

    async def search_hierarchical(
        self,
        query: str,
        top_n_parents: int = 5,
        top_k_chunks_per_parent: int = 3,
        ai_context_budget: Optional[int] = None,
        document_class: Optional[str] = None,
        prefetch_limit: Optional[int] = None,
    ) -> RetrievalResult:
        """
        Perform hierarchical search: find parents, then relevant chunks within parents.

        Uses BGE-M3 hybrid search:
        - **Parent documents**: Dense + Sparse with RRF fusion (no ColBERT - too large)
        - **Chunks within parents**: Dense + Sparse + ColBERT reranking (full 3-stage)

        Args:
            query: Search query
            top_n_parents: Number of parent documents to retrieve
            top_k_chunks_per_parent: Number of chunks per parent
            ai_context_budget: Available tokens in AI context (for smart serving)
            document_class: Filter by document class (optional)
            prefetch_limit: Number of candidates for prefetch stage (default: limit * 2)

        Returns:
            RetrievalResult with parent documents and their relevant chunks
        """
        if self.verbose:
            print(f"\n🔍 Hierarchical Search (Full Hybrid): '{query}'")
            print(
                f"   Strategy: Top {top_n_parents} parents → Top {top_k_chunks_per_parent} chunks each"
            )

        # Step 1: Search full_documents for top N parents using hybrid search
        parent_results = await self._search_full_documents(
            query=query,
            limit=top_n_parents,
            document_class=document_class,
            prefetch_limit=prefetch_limit,
        )

        if not parent_results:
            return RetrievalResult(
                query=query,
                parent_documents=[],
                total_parents_found=0,
                total_chunks_returned=0,
                retrieval_strategy="hierarchical",
            )

        # Step 2: For each parent, find relevant chunks
        parent_documents = []
        total_chunks = 0

        for parent_result in parent_results:
            document_id = parent_result.id
            document_payload = parent_result.payload

            # Search chunks within this document using hybrid search
            chunk_results = await self._search_chunks_in_document(
                query=query,
                document_id=document_id,
                limit=top_k_chunks_per_parent,
                prefetch_limit=prefetch_limit,
            )

            # Convert to ChunkResult objects
            chunks = [
                ChunkResult(
                    chunk_id=str(cr.id),
                    document_id=document_id,
                    document_name=document_payload.get("document_name", "Unknown"),
                    chunk_index=cr.payload.get("chunk_index", 0),
                    text=cr.payload.get("text", ""),
                    token_count=cr.payload.get("token_count", 0),
                    relevance_score=cr.score or 0.0,
                    label=self._extract_label(cr.payload),
                    position_in_document=self._format_position(
                        chunk_index=cr.payload.get("chunk_index", 0),
                        num_merged=cr.payload.get("num_merged_chunks", 1),
                        chunk_index_start=cr.payload.get("chunk_index_start"),
                        chunk_index_end=cr.payload.get("chunk_index_end"),
                    ),
                )
                for cr in chunk_results
            ]

            total_chunks += len(chunks)

            # Determine if document can fit in context
            doc_token_count = document_payload.get("token_count", 0)
            can_fit = ai_context_budget is None or doc_token_count <= (
                ai_context_budget - getattr(queue_settings, "ai_context_safety_margin", 256)
            )

            # Recommend action based on document size
            recommended_action = self._recommend_action(
                doc_token_count=doc_token_count,
                ai_context_budget=ai_context_budget,
                chunk_count=document_payload.get("chunk_count", 0),
            )

            parent_documents.append(
                ParentDocumentResult(
                    document_id=document_id,
                    document_name=document_payload.get("document_name", "Unknown"),
                    document_class=document_payload.get("document_class", "unknown"),
                    token_count=doc_token_count,
                    chunk_count=document_payload.get("chunk_count", 0),
                    relevance_score=parent_result.score or 0.0,
                    summary=document_payload.get("summary"),
                    summary_text=document_payload.get("summary_text"),
                    relevant_chunks=chunks,
                    can_fit_in_context=can_fit,
                    recommended_action=recommended_action,
                )
            )

        if self.verbose:
            print(
                f"   ✅ Found {len(parent_documents)} parents with {total_chunks} relevant chunks"
            )

        return RetrievalResult(
            query=query,
            parent_documents=parent_documents,
            total_parents_found=len(parent_documents),
            total_chunks_returned=total_chunks,
            retrieval_strategy="hierarchical",
        )

    async def get_adjacent_chunks(
        self, chunk_id: str, before: int = 2, after: int = 2
    ) -> List[ChunkResult]:
        """
        Get adjacent chunks for context expansion.

        Args:
            chunk_id: Target chunk ID
            before: Number of chunks before target
            after: Number of chunks after target

        Returns:
            List of adjacent chunks including the target
        """
        if self.verbose:
            print(f"\n📍 Getting adjacent chunks for '{chunk_id}'")
            print(f"   Requested range: {before} before + target + {after} after")

        # Get target chunk
        target_points = await self.client.retrieve(
            collection_name=self.collection_name, ids=[chunk_id]
        )

        if not target_points:
            return []

        target = target_points[0]
        parent_document_id = target.payload.get("parent_document_id")
        target_chunk_index = target.payload.get("chunk_index", 0)

        if not parent_document_id:
            return []

        # Search for all chunks in this document
        # Note: Chunks use 'parent_document_id' to reference their parent
        filter_conditions = Filter(
            must=[
                FieldCondition(
                    key="parent_document_id", match=MatchValue(value=parent_document_id)
                ),
                FieldCondition(key="content_type", match=MatchValue(value="chunk")),
            ]
        )

        # Scroll through all chunks in document
        # Use larger limit to handle documents with many chunks
        all_chunks = []
        offset = None

        while True:
            scroll_result = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=filter_conditions,
                limit=1000,  # Larger batches for efficiency
                offset=offset,
            )

            points, next_offset = scroll_result
            all_chunks.extend(points)

            if next_offset is None:
                break  # No more results
            offset = next_offset

        # Sort all chunks by their index to get sequential order
        all_chunks.sort(key=lambda p: p.payload.get("chunk_index", 0))

        # Find the position of the target chunk in the sorted sequence
        target_position = None
        for i, chunk in enumerate(all_chunks):
            if chunk.payload.get("chunk_index") == target_chunk_index:
                target_position = i
                break

        if target_position is None:
            # Target chunk not found in document - shouldn't happen
            return []

        # Get N chunks before and after by POSITION in sequence (not by index)
        start_position = max(0, target_position - before)
        end_position = min(len(all_chunks) - 1, target_position + after)

        # Extract the slice of adjacent chunks
        adjacent_chunks = all_chunks[start_position : end_position + 1]

        # Convert to ChunkResult
        results = [
            ChunkResult(
                chunk_id=str(point.id),
                document_id=parent_document_id,
                document_name=point.payload.get("document_name", "Unknown"),
                chunk_index=point.payload.get("chunk_index", 0),
                text=point.payload.get("text", ""),
                token_count=point.payload.get("token_count", 0),
                relevance_score=1.0
                if point.id == chunk_id
                else 0.9,  # Highlight target
                label=self._extract_label(point.payload),
                position_in_document=self._format_position(
                    chunk_index=point.payload.get("chunk_index", 0),
                    num_merged=point.payload.get("num_merged_chunks", 1),
                    chunk_index_start=point.payload.get("chunk_index_start"),
                    chunk_index_end=point.payload.get("chunk_index_end"),
                ),
            )
            for point in adjacent_chunks
        ]

        if self.verbose:
            print(
                f"   Target chunk at position {target_position} (index {target_chunk_index})"
            )
            print(
                f"   Position range: {start_position} to {end_position} (of {len(all_chunks)} total chunks)"
            )
            print(f"   ✅ Retrieved {len(results)} adjacent chunks")

        return results

    async def search_within_document(
        self, document_id: str, query: str, limit: int = 5
    ) -> List[ChunkResult]:
        """
        Search for specific information within a single document.

        Args:
            document_id: Document to search within
            query: Search query
            limit: Maximum chunks to return

        Returns:
            List of relevant chunks from the document
        """
        if self.verbose:
            print(f"\n🔎 Searching within document '{document_id}'")
            print(f"   Query: '{query}'")

        results = await self._search_chunks_in_document(
            query=query, document_id=document_id, limit=limit
        )

        # Get document name from first result
        doc_name = (
            results[0].payload.get("document_name", "Unknown") if results else "Unknown"
        )

        chunks = [
            ChunkResult(
                chunk_id=str(r.id),
                document_id=document_id,
                document_name=doc_name,
                chunk_index=r.payload.get("chunk_index", 0),
                text=r.payload.get("text", ""),
                token_count=r.payload.get("token_count", 0),
                relevance_score=r.score or 0.0,
                label=self._extract_label(r.payload),
                position_in_document=self._format_position(
                    chunk_index=r.payload.get("chunk_index", 0),
                    num_merged=r.payload.get("num_merged_chunks", 1),
                    chunk_index_start=r.payload.get("chunk_index_start"),
                    chunk_index_end=r.payload.get("chunk_index_end"),
                ),
            )
            for r in results
        ]

        if self.verbose:
            print(f"   ✅ Found {len(chunks)} relevant chunks")

        return chunks

    async def _search_full_documents(
        self,
        query: str,
        limit: int,
        document_class: Optional[str] = None,
        prefetch_limit: Optional[int] = None,
    ):
        """
        Search full_documents collection using hybrid search (dense + sparse only).

        Note: Full documents don't have ColBERT vectors (too large for Qdrant).
        Two-stage hybrid search with RRF fusion:
        1. Prefetch with sparse (keyword) search
        2. Prefetch with dense (semantic) search
        3. Fuse results using Reciprocal Rank Fusion (RRF)
        """
        if prefetch_limit is None:
            prefetch_limit = limit * 2  # Fetch more candidates for fusion

        # Generate dense and sparse embeddings (no ColBERT for full docs)
        embeddings = self.model.encode(
            [query],
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,  # Full documents don't have ColBERT
        )

        if self.verbose:
            print("   Query embeddings generated (no ColBERT for full docs):")
            print(f"      Dense: {embeddings['dense_vecs'].shape}")
            print(f"      Sparse: {len(embeddings['lexical_weights'])} items")

        # Build filter
        filter_conditions = [
            FieldCondition(key="content_type", match=MatchValue(value="full_document"))
        ]

        if document_class:
            filter_conditions.append(
                FieldCondition(
                    key="document_class", match=MatchValue(value=document_class)
                )
            )

        search_filter = Filter(must=filter_conditions)

        # Create sparse vector from lexical weights
        query_sparse = self._create_sparse_vector(embeddings["lexical_weights"][0])

        # Hybrid search with RRF fusion (no ColBERT for full documents)
        results = await self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                # Stage 1: Sparse (keyword) search
                models.Prefetch(
                    query=query_sparse, using=self.sparse_vector_name, limit=prefetch_limit
                ),
                # Stage 2: Dense (semantic) search
                models.Prefetch(
                    query=embeddings["dense_vecs"][0].tolist(),
                    using=self.dense_vector_name,
                    limit=prefetch_limit,
                ),
            ],
            # Stage 3: Fuse with RRF (no ColBERT reranking for full docs)
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=search_filter,
            with_payload=True,
            limit=limit,
        )

        if self.verbose:
            print(
                f"   Hybrid search (RRF): {prefetch_limit} prefetch → {len(results.points)} final results"
            )

        return results.points

    async def _search_chunks_in_document(
        self,
        query: str,
        document_id: str,
        limit: int,
        prefetch_limit: Optional[int] = None,
    ):
        """
        Search chunks within a specific document using full hybrid search.

        Three-stage hybrid search:
        1. Prefetch with sparse (keyword) search
        2. Prefetch with dense (semantic) search
        3. Rerank with ColBERT (multi-vector) for final results
        """
        if prefetch_limit is None:
            prefetch_limit = limit * 2  # Fetch more candidates for reranking

        # Generate embeddings, optionally including ColBERT
        embeddings = self.model.encode(
            [query],
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=self.use_colbert,
        )

        # Filter for chunks in this document
        # Note: Chunks use 'parent_document_id' to reference their parent
        filter_conditions = Filter(
            must=[
                FieldCondition(
                    key="parent_document_id", match=MatchValue(value=document_id)
                ),
                FieldCondition(key="content_type", match=MatchValue(value="chunk")),
            ]
        )

        # Create sparse vector from lexical weights
        query_sparse = self._create_sparse_vector(embeddings["lexical_weights"][0])

        # Full hybrid search with prefetch and reranking
        prefetch = [
            # Stage 1: Sparse (keyword) search
            models.Prefetch(query=query_sparse, using=self.sparse_vector_name, limit=prefetch_limit),
            # Stage 2: Dense (semantic) search
            models.Prefetch(
                query=embeddings["dense_vecs"][0].tolist(),
                using=self.dense_vector_name,
                limit=prefetch_limit,
            ),
        ]

        # Stage 3: Rerank using ColBERT if enabled, otherwise fuse (RRF)
        if self.use_colbert:
            results = await self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=embeddings["colbert_vecs"][0].tolist(),
                using=self.colbert_vector_name,
                query_filter=filter_conditions,
                with_payload=True,
                limit=limit,
            )
        else:
            results = await self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=filter_conditions,
                with_payload=True,
                limit=limit,
            )

        return results.points

    def _format_position(
        self,
        chunk_index: int,
        num_merged: int = 1,
        chunk_index_start: Optional[int] = None,
        chunk_index_end: Optional[int] = None,
    ) -> str:
        """
        Format chunk position as human-readable string.

        Note: chunk_count on parent represents merged chunks, but chunk_index is the
        original index before merging, so they don't match. We show merge info instead.

        Args:
            chunk_index: The chunk index (uses last index if merged)
            num_merged: Number of chunks merged into this chunk
            chunk_index_start: Start of merge range (if merged)
            chunk_index_end: End of merge range (if merged)
        """
        if chunk_index < 0:
            return "Position unknown"

        # Show merge information if this chunk was created by merging
        if (
            num_merged > 1
            and chunk_index_start is not None
            and chunk_index_end is not None
        ):
            return f"Chunk {chunk_index} (merged from chunks {chunk_index_start}-{chunk_index_end})"
        else:
            return f"Chunk {chunk_index}"

    def _recommend_action(
        self, doc_token_count: int, ai_context_budget: Optional[int], chunk_count: int
    ) -> str:
        """Recommend action based on document size and context budget."""
        if ai_context_budget is None:
            return "Use summary or retrieve specific chunks as needed"

        available = ai_context_budget - getattr(queue_settings, "ai_context_safety_margin", 256)

        if doc_token_count <= available:
            return "✅ Full document can fit in context"
        elif doc_token_count <= ai_context_budget:
            return f"⚠️ Document ({doc_token_count} tokens) needs {doc_token_count - available} more tokens. Use summary or chunks."
        else:
            return f"❌ Document ({doc_token_count} tokens) exceeds context limit. Use summary, chunks, or portions."
