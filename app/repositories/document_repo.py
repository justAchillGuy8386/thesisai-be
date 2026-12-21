from pathlib import Path
from typing import Optional, List
from sqlalchemy import select, func
from sqlalchemy.orm import Session
from app.models.document import Document

_SLIDE_EXTENSIONS = {".pptx", ".ppt"}


def is_slide_deck_filename(filename: Optional[str]) -> bool:
    return Path(filename or "").suffix.lower() in _SLIDE_EXTENSIONS


class DocumentRepository:
    """Data access repository for Document entity."""

    def get_by_id(self, db: Session, document_id: int) -> Optional[Document]:
        """Fetch document by ID."""
        return db.get(Document, document_id)

    def get_by_project_id(
        self,
        db: Session,
        project_id: int,
        include_archived: bool = True,
    ) -> List[Document]:
        """Fetch all documents belonging to a project, ordered by version descending."""
        stmt = select(Document).where(Document.project_id == project_id)
        if not include_archived:
            stmt = stmt.where(Document.is_archived == False)
        stmt = stmt.order_by(Document.version.desc(), Document.created_at.desc())
        return list(db.scalars(stmt).all())

    def get_by_hash(
        self,
        db: Session,
        project_id: int,
        content_hash: str,
    ) -> Optional[Document]:
        """Check if identical document content was already uploaded to this project."""
        stmt = select(Document).where(
            Document.project_id == project_id,
            Document.content_hash == content_hash,
        )
        return db.scalars(stmt).first()

    def get_latest_version(self, db: Session, project_id: int) -> int:
        """Find the highest document version number in the project."""
        stmt = select(func.max(Document.version)).where(Document.project_id == project_id)
        max_ver = db.scalar(stmt)
        return int(max_ver) if max_ver is not None else 0

    def get_same_group_documents(
        self,
        db: Session,
        project_id: int,
        filename: Optional[str],
    ) -> List[Document]:
        """
        Every version in the same category, newest first. Slides (.pptx) and the thesis report
        (.pdf/.docx) are separate categories: uploading one never replaces the other.
        """
        is_slide = is_slide_deck_filename(filename)
        return [
            d
            for d in self.get_by_project_id(db, project_id, include_archived=True)
            if is_slide_deck_filename(d.original_filename) == is_slide
        ]

    def create(
        self,
        db: Session,
        project_id: int,
        original_filename: str,
        mime_type: str,
        storage_path: str,
        file_size: int,
        content_hash: str,
        version: int = 1,
        processing_status: str = "uploaded",
    ) -> Document:
        """Create and persist a new document record."""
        doc = Document(
            project_id=project_id,
            original_filename=original_filename,
            mime_type=mime_type,
            storage_path=storage_path,
            file_size=file_size,
            content_hash=content_hash,
            version=version,
            is_archived=False,
            processing_status=processing_status,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        return doc

    def update_status(
        self,
        db: Session,
        document: Document,
        status: str,
        error_message: Optional[str] = None,
    ) -> Document:
        """Update processing status and error message."""
        document.processing_status = status
        document.error_message = error_message
        db.commit()
        db.refresh(document)
        return document

    def delete(self, db: Session, document: Document) -> None:
        """Delete document record and cascade chunks."""
        db.delete(document)
        db.commit()


document_repo = DocumentRepository()

