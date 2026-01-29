"""
rag_tools.py

Agent-callable tools for RAG retrieval via direct access to retriever.

Provides lightweight async helpers the AI can import and call to:
- Hierarchical search (parents + relevant chunks)
- Search within a document
- Get adjacent chunks
- Get document portions

These tools call the underlying retriever directly instead of going through
the HTTP API layer to avoid RBAC authentication issues (the agent is already
running in an authenticated context).
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Dict, List, Optional
from pydantic_ai import ModelRetry
import logging
import uuid

logger = logging.getLogger(__name__)

_HIERARCHICAL_RETRIEVER: Any = None
_DOCUMENT_SERVER: Any = None


def _load_obj_from_spec(spec: str) -> Any:
    s = (spec or "").strip()
    if not s:
        return None
    if ":" not in s:
        raise RuntimeError(f"Invalid spec '{s}', expected module:attr")
    module_name, attr = s.split(":", 1)
    mod = importlib.import_module(module_name)
    obj: Any = mod
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def set_hierarchical_retriever(retriever: Any) -> None:
    global _HIERARCHICAL_RETRIEVER
    _HIERARCHICAL_RETRIEVER = retriever


def set_document_server(document_server: Any) -> None:
    global _DOCUMENT_SERVER
    _DOCUMENT_SERVER = document_server


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe_value(v) for v in value]
    return value


def _get_hierarchical_retriever():
    global _HIERARCHICAL_RETRIEVER
    if _HIERARCHICAL_RETRIEVER is not None:
        return _HIERARCHICAL_RETRIEVER
    spec = (
        (os.environ.get("BETAGRAPH_HIERARCHICAL_RETRIEVER_SPEC") or "").strip()
        or (os.environ.get("RAG_HIERARCHICAL_RETRIEVER_SPEC") or "").strip()
    )
    if spec:
        obj = _load_obj_from_spec(spec)
        if callable(obj):
            obj = obj()
        _HIERARCHICAL_RETRIEVER = obj
        return _HIERARCHICAL_RETRIEVER
    raise RuntimeError(
        "Hierarchical retriever not initialized. "
        "Call set_hierarchical_retriever(...) at startup or set BETAGRAPH_HIERARCHICAL_RETRIEVER_SPEC."
    )


def _get_document_server():
    global _DOCUMENT_SERVER
    if _DOCUMENT_SERVER is not None:
        return _DOCUMENT_SERVER
    spec = (
        (os.environ.get("BETAGRAPH_DOCUMENT_SERVER_SPEC") or "").strip()
        or (os.environ.get("RAG_DOCUMENT_SERVER_SPEC") or "").strip()
    )
    if spec:
        obj = _load_obj_from_spec(spec)
        if callable(obj):
            obj = obj()
        _DOCUMENT_SERVER = obj
        return _DOCUMENT_SERVER
    raise RuntimeError(
        "Document server not initialized. "
        "Call set_document_server(...) at startup or set BETAGRAPH_DOCUMENT_SERVER_SPEC."
    )


async def search_knowledge_base(
    query: str,
    top_n_parents: int = 5,
    top_k_chunks_per_parent: int = 3,
    ai_context_budget: Optional[int] = None,
    document_class: Optional[str] = None,
    prefetch_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Collects hierarchical search results from the Qdrant Knowledge Base.
    Searches through parent document summaries to find relevant documents
    and returns the top_n_parents and top_k_chunks_per_parent.

    Args:
        query (str): The search query.
        top_n_parents (int): The number of parent documents to return.
        top_k_chunks_per_parent (int): The number of chunks to return per parent document.
        ai_context_budget (int): The maximum number of tokens to return.
        document_class (str): The document class to search within.

    Returns:
        Dict[str, Any]: The hierarchical search results.
    """
    # Validate parameters and guide LLM on corrections
    if not query or not query.strip():
        raise ModelRetry(
            "The 'query' parameter cannot be empty. Please provide a meaningful search query "
            "(e.g., 'PPDM backup configuration' or 'Dell Data Domain setup')."
        )

    if top_n_parents < 1:
        raise ModelRetry(
            f"The 'top_n_parents' parameter must be at least 1, but you provided {top_n_parents}. "
            "Please retry with a value between 1 and 20. Recommended: 5-10 for most searches."
        )

    if top_n_parents > 50:
        raise ModelRetry(
            f"The 'top_n_parents' parameter is too large ({top_n_parents}). "
            "Please use a value between 1 and 50. Recommended: 5-10 for focused searches, 10-20 for broader searches."
        )

    if top_k_chunks_per_parent < 1:
        raise ModelRetry(
            f"The 'top_k_chunks_per_parent' parameter must be at least 1, but you provided {top_k_chunks_per_parent}. "
            "Please retry with a value between 1 and 20. Recommended: 3-5 chunks per parent."
        )

    if top_k_chunks_per_parent > 20:
        raise ModelRetry(
            f"The 'top_k_chunks_per_parent' parameter is too large ({top_k_chunks_per_parent}). "
            "Please use a value between 1 and 20. Recommended: 3-5 for focused results, 5-10 for comprehensive context."
        )

    if ai_context_budget is not None and ai_context_budget < 100:
        raise ModelRetry(
            f"The 'ai_context_budget' parameter ({ai_context_budget} tokens) is too small. "
            "Please use at least 100 tokens, or omit this parameter to use the default. Recommended: 2000-8000 tokens."
        )

    # Get the retriever instance
    retriever = _get_hierarchical_retriever()

    # Call the retriever method directly with error handling
    try:
        result = await retriever.search_hierarchical(
            query=query,
            top_n_parents=top_n_parents,
            top_k_chunks_per_parent=top_k_chunks_per_parent,
            ai_context_budget=ai_context_budget,
            document_class=document_class,
            prefetch_limit=prefetch_limit,
        )
    except Exception as e:
        # Handle Qdrant collection not found or other retrieval errors
        error_msg = str(e)
        if "doesn't exist" in error_msg or "Not found" in error_msg:
            logger.warning(f"Knowledge base collection not found: {error_msg}")
            return {
                "query": query,
                "parent_documents": [],
                "total_parents": 0,
                "total_chunks": 0,
                "total_tokens": 0,
                "warning": "The knowledge base is empty or not initialized. No documents have been ingested yet. Please upload documents to the knowledge base before attempting to search.",
            }
        else:
            # For other errors, log and re-raise
            logger.error(
                f"Error during hierarchical search: {error_msg}", exc_info=True
            )
            raise

    # Convert result to dict format (matches API response format)
    return _json_safe_value(
        {
            "query": result.query,
            "parent_documents": [
                {
                    "document_id": pd.document_id,
                    "document_name": pd.document_name,
                    "document_class": pd.document_class,
                    "token_count": pd.token_count,
                    "chunk_count": pd.chunk_count,
                    "relevance_score": pd.relevance_score,
                    "summary": pd.summary,
                    "summary_text": pd.summary_text,
                    "relevant_chunks": [
                        {
                            "chunk_id": c.chunk_id,
                            "document_id": c.document_id,
                            "document_name": c.document_name,
                            "chunk_index": c.chunk_index,
                            "text": c.text,
                            "token_count": c.token_count,
                            "relevance_score": c.relevance_score,
                            "label": c.label,
                            "position_in_document": c.position_in_document,
                        }
                        for c in pd.relevant_chunks
                    ],
                    "can_fit_in_context": pd.can_fit_in_context,
                    "recommended_action": pd.recommended_action,
                }
                for pd in result.parent_documents
            ],
            "total_parents_found": result.total_parents_found,
            "total_chunks_returned": result.total_chunks_returned,
            "retrieval_strategy": result.retrieval_strategy,
        }
    )


async def search_document_overviews(
    query: str,
    limit: int = 8,
    document_class: Optional[str] = None,
    text_preview_chars: int = 250,
    prefetch_limit: Optional[int] = None,
) -> Dict[str, Any]:
    if not query or not query.strip():
        raise ModelRetry(
            "The 'query' parameter cannot be empty. Please provide a meaningful search query "
            "(e.g., 'PPDM VM backup best practices')."
        )

    if limit < 1:
        raise ModelRetry(
            f"The 'limit' parameter must be at least 1, but you provided {limit}. "
            "Please retry with a value between 1 and 50. Recommended: 5-10."
        )

    if limit > 50:
        raise ModelRetry(
            f"The 'limit' parameter is too large ({limit}). "
            "Please use a value between 1 and 50. Recommended: 5-10."
        )

    try:
        preview_chars = max(0, int(text_preview_chars))
    except Exception:
        preview_chars = 250

    retriever = _get_hierarchical_retriever()

    try:
        search_fn = getattr(retriever, "_search_full_documents", None)
        if not callable(search_fn):
            raise RuntimeError("Retriever does not support _search_full_documents")
        points = await search_fn(
            query=query,
            limit=limit,
            document_class=document_class,
            prefetch_limit=prefetch_limit,
        )
    except Exception as e:
        logger.error(f"Error during document overview search: {e}", exc_info=True)
        raise

    docs: list[dict[str, Any]] = []
    for p in points or []:
        payload = getattr(p, "payload", None) or {}
        text = payload.get("text") or payload.get("raw_text") or ""
        if not isinstance(text, str):
            text = str(text)
        docs.append(
            {
                "document_id": str(getattr(p, "id", "")),
                "document_name": payload.get("document_name"),
                "filename": payload.get("filename") or payload.get("document_name"),
                "document_class": payload.get("document_class"),
                "content_type": payload.get("content_type"),
                "score": getattr(p, "score", None),
                "token_count": payload.get("token_count"),
                "chunk_count": payload.get("chunk_count"),
                "summary": payload.get("summary"),
                "summary_text": payload.get("summary_text"),
                "text_preview": (text[:preview_chars] if preview_chars else ""),
            }
        )

    return _json_safe_value({"query": query, "documents": docs})


async def search_within_document(
    document_id: str,
    query: str,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """
    Collects search results from the Qdrant Knowledge Base.
    Searches through a specific document to find relevant chunks.

    Args:
        document_id (str): The document ID to search within.
        query (str): The search query.
        limit (int): The maximum number of results to return.

    Returns:
        List[Dict[str, Any]]: The search results.
    """
    # Validate parameters and guide LLM on corrections
    if not document_id or not document_id.strip():
        raise ModelRetry(
            "The 'document_id' parameter cannot be empty. You must provide a valid document UUID. "
            "Use the 'document_id' field from a previous search_knowledge_base result."
        )

    if not query or not query.strip():
        raise ModelRetry(
            "The 'query' parameter cannot be empty. Please provide a meaningful search query "
            "to find relevant chunks within the specified document."
        )

    if limit < 1:
        raise ModelRetry(
            f"The 'limit' parameter must be at least 1, but you provided {limit}. "
            "Please retry with a value between 1 and 50. Recommended: 5-10 chunks."
        )

    if limit > 100:
        raise ModelRetry(
            f"The 'limit' parameter is too large ({limit}). "
            "Please use a value between 1 and 100. Recommended: 5-10 for focused results, 10-20 for comprehensive search."
        )

    # Get the retriever instance
    retriever = _get_hierarchical_retriever()

    # Call the retriever method directly with error handling
    try:
        chunks = await retriever.search_within_document(
            document_id=document_id,
            query=query,
            limit=limit,
        )
    except Exception as e:
        error_msg = str(e)
        if "doesn't exist" in error_msg or "Not found" in error_msg:
            logger.warning(f"Knowledge base collection not found: {error_msg}")
            return []
        else:
            logger.error(f"Error searching within document: {error_msg}", exc_info=True)
            raise

    # Convert to dict format (matches API response)
    return _json_safe_value(
        [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "document_name": c.document_name,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "token_count": c.token_count,
                "relevance_score": c.relevance_score,
                "label": c.label,
                "position_in_document": c.position_in_document,
            }
            for c in chunks
        ]
    )


async def get_adjacent_chunks(
    chunk_id: str,
    before: int = 2,
    after: int = 2,
) -> List[Dict[str, Any]]:
    """
    Collects adjacent chunks from the Qdrant Knowledge Base.
    Retrieves the chunks that are adjacent to a specific chunk.

    Args:
        chunk_id (str): The chunk ID to retrieve adjacent chunks for.
        before (int): The number of chunks to retrieve before the specified chunk.
        after (int): The number of chunks to retrieve after the specified chunk.

    Returns:
        List[Dict[str, Any]]: The adjacent chunks.
    """
    # Validate parameters and guide LLM on corrections
    if not chunk_id or not chunk_id.strip():
        raise ModelRetry(
            "The 'chunk_id' parameter cannot be empty. You must provide a valid chunk UUID. "
            "Use the 'chunk_id' field from a previous search result (search_knowledge_base or search_within_document)."
        )

    if before < 0:
        raise ModelRetry(
            f"The 'before' parameter cannot be negative, but you provided {before}. "
            "Please retry with a value between 0 and 10. Use 0 if you only want chunks after the target chunk. "
            "Recommended: 2-3 for context."
        )

    if after < 0:
        raise ModelRetry(
            f"The 'after' parameter cannot be negative, but you provided {after}. "
            "Please retry with a value between 0 and 10. Use 0 if you only want chunks before the target chunk. "
            "Recommended: 2-3 for context."
        )

    if before > 20:
        raise ModelRetry(
            f"The 'before' parameter is too large ({before}). "
            "Please use a value between 0 and 20. Recommended: 2-5 for focused context, 5-10 for broader context."
        )

    if after > 20:
        raise ModelRetry(
            f"The 'after' parameter is too large ({after}). "
            "Please use a value between 0 and 20. Recommended: 2-5 for focused context, 5-10 for broader context."
        )

    # Get the retriever instance
    retriever = _get_hierarchical_retriever()

    # Call the retriever method directly with error handling
    try:
        chunks = await retriever.get_adjacent_chunks(
            chunk_id=chunk_id,
            before=before,
            after=after,
        )
    except Exception as e:
        error_msg = str(e)
        if "doesn't exist" in error_msg or "Not found" in error_msg:
            logger.warning(f"Knowledge base collection not found: {error_msg}")
            return []
        else:
            logger.error(f"Error getting adjacent chunks: {error_msg}", exc_info=True)
            raise

    # Convert to dict format (matches API response)
    return _json_safe_value(
        [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "document_name": c.document_name,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "token_count": c.token_count,
                "relevance_score": c.relevance_score,
                "label": c.label,
                "position_in_document": c.position_in_document,
            }
            for c in chunks
        ]
    )


async def get_document_portion(
    document_id: str,
    portion_spec: str,
) -> Dict[str, Any]:
    """
    Retrieve a specific portion of a document by ID using a compact, LLM-friendly selector.

    This client calls POST {BASE_URL}/api/rag/documents/portion with:
        {"document_id": "<UUID>", "portion_spec": "<selector>"}
    and returns the server's JSON response.

    # What to pass for `portion_spec`

    Choose ONE of the following formats. The server is forgiving (it clamps to bounds)
    and returns "actions_available" with suggested next calls for easy navigation.

    1) Named portions (natural language):
       - "beginning"      -> ~0–20% (intro/overview)
       - "middle"         -> ~40–60% (core content)
       - "end"            -> ~80–100% (conclusion)
       - "first_half"     -> 0–50%
       - "second_half"    -> 50–100%
       - "first_third"    -> 0–33%
       - "second_third"   -> 33–67%
       - "third_third"    -> 67–100%
       - "last_third"     -> alias of "third_third"
       - "first_quarter"  -> 0–25%
       - "second_quarter" -> 25–50%
       - "third_quarter"  -> 50–75%
       - "last_quarter"   -> 75–100%

    2) Percentage range (precise, character-based slicing):
       - Format: "percentage:X-Y"
         * X, Y are integers in [0, 100] with X < Y
         * Example: "percentage:0-20" (first 20%), "percentage:50-75", "percentage:80-100"
       - Notes: Range is computed on characters, not tokens. The service clamps out-of-range values.

    3) Chunk range (sequential chunk positions):
       - Format: "chunks:X-Y"
         * X, Y are 0-indexed positions in the document's **sorted** chunk sequence (inclusive)
         * Example: "chunks:0-10" (first 11 chunks), "chunks:50-75"
       - Notes: Positions refer to order in the combined sequence, **not** the original `chunk_index`.

    # Response shape (server)
    Returns a JSON object with (keys may include):
      - document_id: str
      - document_name: str
      - content_type: "portion"
      - content: str                           # the extracted text
      - token_count: int                       # accurate token count for `content`
      - message: str                           # human-readable description of what was returned
      - actions_available: List[str]           # suggested follow-up calls for adjacent portions
      - metadata: Dict[str, Any]               # details e.g. start/end % or chunk positions

    # Error behavior (server)
      - Unknown document_id: returns message "Document not found" with empty content.
      - Invalid portion_spec: returns a helpful message plus example selectors in actions.
      - All ranges are clamped to valid bounds; out-of-range values do not raise.

    # Determinism & idempotency
      - Safe to retry; read-only; no side effects.
      - Given the same document state and portion_spec, response is deterministic.

    # Examples (copy-paste)
      # Natural language
      >>> await get_document_portion("2b1f...e8", "beginning")
      >>> await get_document_portion("2b1f...e8", "second_half")
      >>> await get_document_portion("2b1f...e8", "last_third")

      # Precise percentage
      >>> await get_document_portion("2b1f...e8", "percentage:30-45")

      # Chunk window around a known hit (e.g., from search)
      >>> await get_document_portion("2b1f...e8", "chunks:115-125")

    Args:
        document_id: UUID of the document in the knowledge base.
        portion_spec: One of the formats above. **Note:** use a hyphen "-" for ranges
                      (e.g., "chunks:10-20", NOT "chunks:10:20").

    Returns:
        dict: Server JSON for the requested portion (see "Response shape").
    """
    # Validate parameters and guide LLM on corrections
    if not document_id or not document_id.strip():
        raise ModelRetry(
            "The 'document_id' parameter cannot be empty. You must provide a valid document UUID. "
            "Use the 'document_id' field from a previous search_knowledge_base or search_within_document result."
        )

    if not portion_spec or not portion_spec.strip():
        raise ModelRetry(
            "The 'portion_spec' parameter cannot be empty. Please specify which portion to retrieve. "
            "Examples: 'beginning', 'middle', 'end', 'percentage:0-20', 'chunks:10-20'. "
            "See the function documentation for all valid options."
        )

    # Validate portion_spec format
    portion_spec_lower = portion_spec.lower().strip()

    # Check for common mistakes
    if ":" in portion_spec:
        if portion_spec.count(":") > 1:
            raise ModelRetry(
                f"Invalid 'portion_spec' format: '{portion_spec}'. "
                "You can only have ONE colon. Use 'percentage:X-Y' or 'chunks:X-Y' format. "
                "Examples: 'percentage:0-20', 'chunks:10-20'."
            )

        prefix, range_part = portion_spec_lower.split(":", 1)

        if prefix not in ["percentage", "chunks"]:
            raise ModelRetry(
                f"Invalid 'portion_spec' prefix: '{prefix}'. "
                "When using colon notation, prefix must be either 'percentage' or 'chunks'. "
                "Examples: 'percentage:0-20', 'chunks:10-20'."
            )

        # Check for hyphen in range
        if "-" not in range_part:
            raise ModelRetry(
                f"Invalid 'portion_spec' range format: '{portion_spec}'. "
                f"When using '{prefix}:' notation, you must specify a range with a hyphen. "
                f"Examples: '{prefix}:0-20', '{prefix}:50-75'. NOT '{prefix}:0:20'."
            )

        # Validate the range values
        try:
            parts = range_part.split("-")
            if len(parts) != 2:
                raise ValueError("Range must have exactly two values")

            start, end = int(parts[0]), int(parts[1])

            if start < 0:
                raise ModelRetry(
                    f"Invalid range in 'portion_spec': '{portion_spec}'. "
                    f"The start value cannot be negative. Please use a non-negative integer."
                )

            if end < 0:
                raise ModelRetry(
                    f"Invalid range in 'portion_spec': '{portion_spec}'. "
                    f"The end value cannot be negative. Please use a non-negative integer."
                )

            if start >= end:
                raise ModelRetry(
                    f"Invalid range in 'portion_spec': '{portion_spec}'. "
                    f"The start value ({start}) must be less than the end value ({end}). "
                    f"Example: '{prefix}:{start}-{start + 10}'."
                )

            if prefix == "percentage" and end > 100:
                raise ModelRetry(
                    f"Invalid percentage range in 'portion_spec': '{portion_spec}'. "
                    f"Percentage values must be between 0 and 100. You provided end={end}. "
                    "Example: 'percentage:0-20', 'percentage:80-100'."
                )

        except ValueError as e:
            if "invalid literal" in str(e).lower():
                raise ModelRetry(
                    f"Invalid range values in 'portion_spec': '{portion_spec}'. "
                    f"Range values must be integers. Examples: '{prefix}:0-20', '{prefix}:50-75'."
                )
            raise

    # Named portions should not have special characters
    elif any(
        char in portion_spec_lower for char in [":", ",", ";", "(", ")", "[", "]"]
    ):
        raise ModelRetry(
            f"Invalid 'portion_spec' format: '{portion_spec}'. "
            "Named portions should not contain special characters. "
            "Valid named portions: 'beginning', 'middle', 'end', 'first_half', 'second_half', "
            "'first_third', 'second_third', 'last_third', 'first_quarter', 'second_quarter', "
            "'third_quarter', 'last_quarter'. "
            "For ranges, use: 'percentage:X-Y' or 'chunks:X-Y'."
        )

    # Get the document server instance
    doc_server = _get_document_server()

    # Call the document server method directly with error handling
    try:
        content = await doc_server.get_document_portion(
            document_id=document_id,
            portion_spec=portion_spec,
        )
    except Exception as e:
        error_msg = str(e)
        if "doesn't exist" in error_msg or "Not found" in error_msg:
            logger.warning(
                f"Knowledge base collection or document not found: {error_msg}"
            )
            return {
                "document_id": document_id,
                "content": "",
                "token_count": 0,
                "message": "Document not found or knowledge base is not initialized",
                "actions_available": [],
                "metadata": {},
            }
        else:
            logger.error(f"Error getting document portion: {error_msg}", exc_info=True)
            raise

    # Convert to dict format (matches API response)
    return _json_safe_value(content.dict())


rag_tools = [
    search_knowledge_base,
    search_document_overviews,
    search_within_document,
    get_adjacent_chunks,
    get_document_portion,
]
