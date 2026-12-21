from typing import Dict, List, Optional, Tuple
from sqlalchemy import select, update
from sqlalchemy.orm import Session, joinedload

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.schemas.document import ChunkItem


class ChunkRepository:
    """Data access repository for DocumentChunk entity with pgvector search."""

    def bulk_create_chunks(
        self,
        db: Session,
        project_id: int,
        document_id: int,
        chunks: List[ChunkItem],
        embeddings: Optional[List[List[float]]] = None,
    ) -> int:
        """Persist a batch of chunks for a document with is_active = True and vector embeddings."""
        chunk_objects = []
        for idx, item in enumerate(chunks):
            emb = embeddings[idx] if embeddings and idx < len(embeddings) else None
            chunk_objects.append(
                DocumentChunk(
                    document_id=document_id,
                    project_id=project_id,
                    chunk_index=item.chunk_index,
                    section_title=item.section_title,
                    page_number=item.page_number,
                    text=item.text,
                    embedding=emb,
                    is_active=True,
                )
            )
        db.add_all(chunk_objects)
        db.commit()
        return len(chunk_objects)

    def publish_document_chunks(
        self,
        db: Session,
        document: Document,
        chunks: List[ChunkItem],
        embeddings: List[List[float]],
        embedding_model: str,
        superseded_document_ids: List[int],
        superseded_by_newer: bool = False,
    ) -> int:
        """
        Replace the document's chunks and make it the current version, all in one transaction.

        Rows whose text did not change are updated in place, because questions refer to chunks by
        id. Until the commit the previous version keeps answering queries; if anything fails,
        nothing changes.
        """
        try:
            reusable: Dict[str, List[DocumentChunk]] = {}
            for row in self.get_chunks_by_document(db, document.id):
                reusable.setdefault(row.text, []).append(row)

            for item, embedding in zip(chunks, embeddings, strict=True):
                same_text = reusable.get(item.text)
                row = same_text.pop(0) if same_text else None
                if row is None:
                    row = DocumentChunk(
                        document_id=document.id, project_id=document.project_id, text=item.text
                    )
                    db.add(row)
                row.chunk_index = item.chunk_index
                row.section_title = item.section_title
                row.page_number = item.page_number
                row.embedding = embedding
                row.embedding_model = embedding_model
                row.is_active = not superseded_by_newer

            for rows in reusable.values():
                for row in rows:
                    db.delete(row)

            if superseded_by_newer:
                document.is_archived = True
            else:
                document.is_archived = False
                if superseded_document_ids:
                    db.execute(
                        update(DocumentChunk)
                        .where(DocumentChunk.document_id.in_(superseded_document_ids))
                        .values(is_active=False)
                    )
                    db.execute(
                        update(Document)
                        .where(Document.id.in_(superseded_document_ids))
                        .values(is_archived=True)
                    )
            document.processing_status = "ready"
            document.error_message = None
            db.commit()
        except Exception:
            db.rollback()
            raise
        return len(chunks)

    def restore_document(self, db: Session, document: Document) -> None:
        """Make a previously superseded document the current version again."""
        document.is_archived = False
        db.execute(
            update(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .values(is_active=True)
        )
        db.commit()

    def get_chunks_by_document(
        self,
        db: Session,
        document_id: int,
    ) -> List[DocumentChunk]:
        """Fetch all chunks belonging to a document ordered by index."""
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return list(db.scalars(stmt).all())

    def get_active_chunks_by_project(
        self,
        db: Session,
        project_id: int,
    ) -> List[DocumentChunk]:
        """Fetch all active chunks belonging to the current document version of a project."""
        stmt = (
            select(DocumentChunk)
            .where(
                DocumentChunk.project_id == project_id,
                DocumentChunk.is_active == True,
            )
            .order_by(DocumentChunk.chunk_index.asc(), DocumentChunk.id.asc())
        )
        # Documents indexed twice by earlier versions still have duplicate rows: keep one of each.
        distinct = {}
        for chunk in db.scalars(stmt):
            distinct.setdefault((chunk.document_id, chunk.chunk_index, chunk.text), chunk)
        return list(distinct.values())

    def search_similar_chunks(
        self,
        db: Session,
        project_id: int,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Scoped vector retrieval using Cosine similarity.
        Enforces project boundary (project_id) and Anti-Stale guard (is_active = True).
        Returns list of (DocumentChunk, similarity_score).
        """
        if db.get_bind().dialect.name != "postgresql":
            return self._search_in_memory(db, project_id, query_embedding, top_k)

        # A failing query must surface: comparing vectors in Python instead would hide a broken
        # pgvector installation.
        distance_col = DocumentChunk.embedding.cosine_distance(query_embedding).label("distance")
        stmt = (
            select(DocumentChunk, distance_col)
            .where(
                DocumentChunk.project_id == project_id,
                DocumentChunk.is_active == True,
                DocumentChunk.embedding.is_not(None),
            )
            .order_by(distance_col.asc())
            # Documents indexed twice by earlier versions still have duplicate rows.
            .limit(top_k * 3)
        )
        rows = db.execute(stmt).all()
        return self._distinct_texts(
            [(chunk, round(1.0 - float(dist), 4)) for chunk, dist in rows], top_k
        )

    def _search_in_memory(
        self,
        db: Session,
        project_id: int,
        query_embedding: List[float],
        top_k: int,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Same search for the SQLite database used by the tests, which has no vector operators."""
        scored: List[Tuple[DocumentChunk, float]] = []
        for c in self.get_active_chunks_by_project(db, project_id):
            if c.embedding is not None and len(c.embedding) == len(query_embedding):
                score = sum(float(a) * b for a, b in zip(c.embedding, query_embedding))
                scored.append((c, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return self._distinct_texts(scored, top_k)

    @staticmethod
    def _distinct_texts(
        scored: List[Tuple[DocumentChunk, float]],
        top_k: int,
    ) -> List[Tuple[DocumentChunk, float]]:
        seen = set()
        distinct = []
        for chunk, score in scored:
            if chunk.text not in seen:
                seen.add(chunk.text)
                distinct.append((chunk, score))
        return distinct[:top_k]

    def get_by_id(self, db: Session, chunk_id: int) -> Optional[DocumentChunk]:
        """Fetch a single chunk by its primary key ID."""
        stmt = select(DocumentChunk).where(DocumentChunk.id == chunk_id)
        return db.scalar(stmt)

    def get_by_ids_with_document(
        self,
        db: Session,
        chunk_ids: List[int],
    ) -> List[DocumentChunk]:
        """Batch-fetch chunks along with their parent Document metadata (avoids N+1 queries)."""
        if not chunk_ids:
            return []
        unique_ids = list({int(cid) for cid in chunk_ids if cid is not None})
        if not unique_ids:
            return []
        stmt = (
            select(DocumentChunk)
            .options(joinedload(DocumentChunk.document))
            .where(DocumentChunk.id.in_(unique_ids))
        )
        return list(db.scalars(stmt).all())


chunk_repo = ChunkRepository()
