import logging
import asyncio
from dataclasses import dataclass
from asgiref.sync import sync_to_async

from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db import connection
from django.db.models import Avg, Count
from pgvector.django import CosineDistance

from core.extractors import (
    SUPPORTED_CONTENT_TYPES,
    extract_text,
    resolve_document_content_type,
)
from .chunking import (
    ParentChunkData,
    chunk_markdown,
    chunk_text,
)
from .embeddings import EmbeddingService
from .reranker import RerankerService
from .models import Document, DocumentChunk, DocumentLanguage, ParentChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SearchResult:
    chunk_content: str
    document_id: str
    document_filename: str
    chunk_index: int
    score: float
    source_url: str | None = None


class DocumentService:
    def __init__(self):
        self.embedding_service = EmbeddingService.get_instance()
        self.reranker_service = RerankerService.get_instance()

    def _chunk_for_content_type(
        self, raw_text: str, content_type: str
    ) -> tuple[list[ParentChunkData], dict]:
        if content_type != "text/plain":
            return chunk_markdown(raw_text)

        parents = []
        for parent_text in chunk_text(
            raw_text,
            chunk_size=getattr(settings, "PARENT_CHUNK_SIZE", 1024),
            overlap=0,
        ):
            child_texts = chunk_text(
                parent_text,
                chunk_size=getattr(settings, "CHILD_CHUNK_SIZE", 256),
                overlap=getattr(settings, "CHILD_CHUNK_OVERLAP", 32),
            )
            parents.append(
                ParentChunkData(
                    content=parent_text,
                    child_texts=child_texts if child_texts else [parent_text],
                )
            )
        return parents, {}

    def _create_document_chunks(
        self, document: Document, parents_data: list[ParentChunkData]
    ) -> None:
        if not parents_data:
            logger.warning(
                f"No chunks to embed/save for document '{document.filename}'"
            )
            return

        parent_objects = [
            ParentChunk(
                document=document,
                content=p.content,
                parent_index=i,
            )
            for i, p in enumerate(parents_data)
        ]
        created_parents = ParentChunk.objects.bulk_create(parent_objects)

        all_child_tuples: list[tuple[ParentChunk, str]] = []
        doc_title = document.filename
        for parent_obj, p_data in zip(created_parents, parents_data):
            context_headers = [f"[Document: {doc_title}]"]
            if p_data.header_breadcrumb:
                context_headers.append(f"[Context: {p_data.header_breadcrumb}]")
            header_prefix = "\n".join(context_headers)

            for child_text in p_data.child_texts:
                indexed_child_text = f"{header_prefix}\n\n{child_text}"
                all_child_tuples.append((parent_obj, indexed_child_text))

        if not all_child_tuples:
            return

        child_texts_only = [t[1] for t in all_child_tuples]
        logger.debug(
            f"Generating embeddings for {len(child_texts_only)} child chunks across {len(created_parents)} parents for '{document.filename}'..."
        )
        embeddings = self.embedding_service.embed_texts(child_texts_only)

        chunk_objects = [
            DocumentChunk(
                document=document,
                parent_chunk=parent_obj,
                content=child_text,
                chunk_index=i,
                embedding=embedding,
                word_count=len(child_text.split()),
            )
            for i, ((parent_obj, child_text), embedding) in enumerate(
                zip(all_child_tuples, embeddings)
            )
        ]
        DocumentChunk.objects.bulk_create(chunk_objects)

        logger.debug("Updating search vectors for search indexing...")
        DocumentChunk.objects.filter(document=document).update(
            search_vector=SearchVector(
                "content", config=DocumentLanguage.get_pg_regconfig(document.language)
            )
        )

    def process_upload(self, user, file, language: str = "english") -> Document:
        content_type = resolve_document_content_type(file.content_type or "", file.name)
        if content_type is None:
            raise ValueError(
                f"Unsupported file type: {file.content_type or file.name}. "
                f"Supported: {', '.join(sorted(SUPPORTED_CONTENT_TYPES))}"
            )

        if file.size > settings.FILE_UPLOAD_MAX_SIZE:
            max_mb = settings.FILE_UPLOAD_MAX_SIZE / (1024 * 1024)
            raise ValueError(f"File too large. Maximum size: {max_mb:.0f}MB")

        logger.debug(
            f"Processing uploaded file '{file.name}' (size={file.size} bytes, content_type={content_type}, language={language})"
        )
        file_bytes = file.read()
        raw_text = extract_text(file_bytes, content_type, file.name)

        if not raw_text.strip():
            raise ValueError("Could not extract any text from the file.")

        document = Document.objects.create(
            user=user,
            filename=file.name,
            content_type=content_type,
            raw_text=raw_text,
            language=language,
        )

        return document

    def process_text(
        self,
        user,
        raw_text: str,
        content_type: str,
        filename: str,
        language: str = "english",
        source_url: str | None = None,
    ) -> Document:
        if content_type not in ("text/plain", "text/markdown"):
            raise ValueError(
                f"Unsupported content type for text paste: {content_type}. "
                f"Supported: text/plain, text/markdown"
            )

        if not raw_text.strip():
            raise ValueError("Content cannot be empty.")

        logger.debug(
            f"Processing pasted text document '{filename}' (len={len(raw_text)} chars, content_type={content_type}, language={language})"
        )

        document = Document.objects.create(
            user=user,
            filename=filename,
            content_type=content_type,
            raw_text=raw_text,
            language=language,
            source_url=source_url,
        )

        return document

    def _build_bm25_sql(self, doc_filter: str) -> str:
        lang_values = ", ".join(
            f"('{lang}'::varchar, '{DocumentLanguage.get_pg_regconfig(lang)}'::regconfig)"
            for lang in DocumentLanguage.values
        )
        return f"""
WITH lang_config(language, regconfig) AS (
    VALUES {lang_values}
),
query_lexemes AS (
    SELECT 'english'::varchar AS language,
           unnest(tsvector_to_array(to_tsvector('english'::regconfig, %s))) AS lexeme
    UNION ALL
    SELECT 'polish'::varchar AS language,
           unnest(tsvector_to_array(to_tsvector('polish'::regconfig, %s))) AS lexeme
),
query_tsquery AS (
    SELECT ql.language,
           to_tsquery(lc.regconfig, string_agg(DISTINCT ql.lexeme, ' | ')) AS tsq
      FROM query_lexemes ql
      JOIN lang_config lc ON lc.language = ql.language
     GROUP BY ql.language, lc.regconfig
),
scope AS (
    SELECT dc.id AS chunk_id,
           d.language,
           dc.search_vector,
           dc.word_count
      FROM documents_documentchunk dc
      JOIN documents_document d ON d.id = dc.document_id
      JOIN query_tsquery qt ON qt.language = d.language
     WHERE d.user_id = %s
       {doc_filter}
       AND dc.search_vector @@ qt.tsq
),
term_freq AS (
    SELECT s.chunk_id,
           s.language,
           s.word_count,
           lex.lexeme,
           array_length(lex.positions, 1)::float AS tf
      FROM scope s,
           unnest(s.search_vector) AS lex(lexeme, positions, weights)
     WHERE (s.language, lex.lexeme) IN (SELECT language, lexeme FROM query_lexemes)
),
df_stats AS (
    SELECT tf.lexeme,
           tf.language,
           COUNT(DISTINCT tf.chunk_id)::float AS doc_freq
      FROM term_freq tf
     GROUP BY tf.lexeme, tf.language
),
term_idf AS (
    SELECT ql.lexeme,
           ql.language,
           ln((%s - COALESCE(ds.doc_freq, 0) + 0.5)
              / (COALESCE(ds.doc_freq, 0) + 0.5) + 1) AS idf
      FROM query_lexemes ql
      LEFT JOIN df_stats ds ON ds.lexeme = ql.lexeme AND ds.language = ql.language
)
SELECT tf.chunk_id,
       SUM(
           ti.idf
           * (tf.tf * (%s + 1))
           / (tf.tf + %s * (1.0 - %s + %s * tf.word_count / %s))
       ) AS bm25_score
  FROM term_freq tf
  JOIN term_idf ti ON ti.lexeme = tf.lexeme AND ti.language = tf.language
 GROUP BY tf.chunk_id
 ORDER BY bm25_score DESC
 LIMIT %s;
"""

    def _keyword_bm25_search(
        self,
        *,
        user,
        english_query: str,
        polish_query: str,
        document_ids: list[str] | None = None,
        limit: int = 50,
    ) -> dict[str, float]:
        if not english_query.strip() and not polish_query.strip():
            return {}

        k1 = settings.BM25_K1
        b = settings.BM25_B

        stats_qs = DocumentChunk.objects.filter(document__user=user)
        if document_ids:
            stats_qs = stats_qs.filter(document_id__in=document_ids)

        stats = stats_qs.aggregate(
            total_chunks=Count("id"),
            avg_dl=Avg("word_count"),
        )
        total_chunks = float(stats["total_chunks"] or 0)
        avg_dl = float(stats["avg_dl"] or 1.0)
        if avg_dl <= 0:
            avg_dl = 1.0

        doc_filter = ""
        params: list = []

        if document_ids:
            placeholders = ", ".join(["%s::uuid"] * len(document_ids))
            doc_filter = f"AND dc.document_id IN ({placeholders})"

        sql = self._build_bm25_sql(doc_filter)

        params.extend(
            [
                english_query,
                polish_query,
                str(user.id),
                *([str(d) for d in document_ids] if document_ids else []),
                total_chunks,
                k1,
                k1,
                b,
                b,
                avg_dl,
                limit,
            ]
        )

        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()

        return {str(row[0]): float(row[1]) for row in rows}

    async def _vector_search(
        self,
        user,
        query_embedding: list[float],
        document_ids: list[str] | None = None,
        limit: int = 50,
    ) -> list[DocumentChunk]:
        qs = DocumentChunk.objects.filter(document__user=user)
        if document_ids:
            qs = qs.filter(document_id__in=document_ids)
        return [
            chunk
            async for chunk in qs.annotate(
                distance=CosineDistance("embedding", query_embedding)
            )
            .select_related("document", "parent_chunk")
            .order_by("distance")[:limit]
        ]

    @staticmethod
    def _reciprocal_rank_fusion(
        *rank_lists: list[str],
        k: int = 60,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for rank_list in rank_lists:
            for rank, chunk_id in enumerate(rank_list, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
        return scores

    async def search(
        self,
        user,
        query: str | None = None,
        *,
        query_embedding: list[float] | None = None,
        refined_english_query: str | None = None,
        refined_polish_query: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        if query_embedding is None:
            if not query:
                raise ValueError("Either query or query_embedding must be provided.")
            query_embedding = await asyncio.to_thread(
                self.embedding_service.embed_query, query
            )

        if refined_english_query is None:
            refined_english_query = query or ""

        if refined_polish_query is None:
            refined_polish_query = query or ""

        pool = settings.HYBRID_RETRIEVAL_POOL
        logger.debug(
            f"Hybrid search started for user={user.id} query='{query or ''}' pool={pool}"
        )

        vector_task = self._vector_search(
            user, query_embedding, document_ids=document_ids, limit=pool
        )
        bm25_task = sync_to_async(self._keyword_bm25_search, thread_sensitive=False)(
            user=user,
            english_query=refined_english_query,
            polish_query=refined_polish_query,
            document_ids=document_ids,
            limit=pool,
        )

        vector_results, bm25_scores = await asyncio.gather(vector_task, bm25_task)
        vector_rank_list = [str(chunk.id) for chunk in vector_results]
        vector_map = {str(chunk.id): chunk for chunk in vector_results}

        for rank, chunk in enumerate(vector_results, start=1):
            logger.debug(
                f"[Vector Candidate] Rank {rank}: chunk_id={chunk.id} "
                f"distance={chunk.distance:.6f} similarity={1.0 - chunk.distance:.6f}"
            )

        bm25_rank_list = list(bm25_scores.keys())

        for rank, (chunk_id, score) in enumerate(bm25_scores.items(), start=1):
            logger.debug(
                f"[BM25 Candidate] Rank {rank}: chunk_id={chunk_id} score={score:.6f}"
            )

        logger.debug(
            f"Retrieved search candidates: vector={len(vector_results)}, bm25={len(bm25_scores)}"
        )

        rrf_scores = self._reciprocal_rank_fusion(
            vector_rank_list, bm25_rank_list, k=settings.RRF_K
        )

        candidate_limit = (
            settings.RERANK_POOL_SIZE
            if settings.RERANK_ENABLED and query
            else settings.RAG_TOP_K
        )

        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[
            :candidate_limit
        ]

        missing_ids = [cid for cid in sorted_ids if cid not in vector_map]
        if missing_ids:
            logger.debug(
                f"Fetched {len(missing_ids)} BM25-exclusive chunks from DB: {missing_ids}"
            )
            extra_chunks = [
                chunk
                async for chunk in DocumentChunk.objects.filter(
                    id__in=missing_ids
                ).select_related("document", "parent_chunk")
            ]
            for chunk in extra_chunks:
                vector_map[str(chunk.id)] = chunk

        rerank_scores = {}
        if settings.RERANK_ENABLED and query and sorted_ids:
            candidates_to_rerank = [
                vector_map[cid] for cid in sorted_ids if cid in vector_map
            ]
            texts_to_rerank = [chunk.content for chunk in candidates_to_rerank]

            try:
                rerank_results = await asyncio.to_thread(
                    self.reranker_service.rerank,
                    query=query,
                    texts=texts_to_rerank,
                )

                scored_candidates = []
                for item in rerank_results:
                    idx = item["index"]
                    score = item["score"]
                    chunk = candidates_to_rerank[idx]
                    scored_candidates.append((chunk, score))

                scored_candidates.sort(key=lambda x: x[1], reverse=True)
                sorted_ids = [str(chunk.id) for chunk, _ in scored_candidates]
                rerank_scores = {
                    str(chunk.id): score for chunk, score in scored_candidates
                }
            except Exception as e:
                logger.exception(f"Reranking failed: {e}. Falling back to RRF ranking.")

        results = []
        seen_parents: set[str] = set()

        for chunk_id in sorted_ids:
            if len(results) >= settings.RAG_TOP_K:
                break

            chunk = vector_map.get(chunk_id)
            if chunk is None:
                continue

            if chunk.parent_chunk_id:
                parent_key = str(chunk.parent_chunk_id)
                if parent_key in seen_parents:
                    continue
                seen_parents.add(parent_key)
                final_content = chunk.parent_chunk.content
            else:
                final_content = chunk.content

            score = rerank_scores.get(chunk_id, rrf_scores.get(chunk_id, 0.0))
            results.append(
                SearchResult(
                    chunk_content=final_content,
                    document_id=str(chunk.document_id),
                    document_filename=chunk.document.filename,
                    chunk_index=chunk.chunk_index,
                    score=score,
                    source_url=chunk.document.source_url,
                )
            )

        for rank, chunk_id in enumerate(sorted_ids, start=1):
            v_rank = (
                vector_rank_list.index(chunk_id) + 1
                if chunk_id in vector_rank_list
                else "N/A"
            )
            b_rank = (
                bm25_rank_list.index(chunk_id) + 1
                if chunk_id in bm25_rank_list
                else "N/A"
            )
            score_label = "rerank_score" if chunk_id in rerank_scores else "rrf_score"
            score_val = rerank_scores.get(chunk_id, rrf_scores.get(chunk_id, 0.0))
            logger.debug(
                f"[Final Search Candidate] Rank {rank}: chunk_id={chunk_id} "
                f"{score_label}={score_val:.6f} (vector_rank={v_rank}, bm25_rank={b_rank})"
            )

        logger.debug(
            f"Hybrid search summary: fused={len(rrf_scores)}, returned={len(results)}"
        )

        return results
