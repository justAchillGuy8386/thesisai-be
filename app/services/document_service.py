import hashlib
import logging
from pathlib import Path
from typing import List, Optional
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document
from app.models.user import User
from app.schemas.document import DocumentResponse, DocumentListResponse
from app.repositories.document_repo import document_repo
from app.repositories.project_repo import project_repo
from app.repositories.chunk_repo import chunk_repo
from app.storage import storage_provider
from app.services.document_extractor import (
    DocumentExtractionError,
    ExtractedPage,
    document_extractor,
)
from app.services.chunking_service import chunking_service
from app.services.ai_worker_lock import ai_slot
from app.services.embedding_service import EmbeddingUnavailableError, embedding_service

logger = logging.getLogger(__name__)


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx"}
LEGACY_FORMATS = {".doc": ".docx", ".ppt": ".pptx"}
IN_PROGRESS_STATUSES = ("extracting", "indexing")


class DocumentProcessingError(RuntimeError):
    """The document cannot be indexed; the message is shown to the user."""


class DocumentService:
    """Business logic for document uploads, versioning, and text extraction."""

    def upload_document(
        self,
        db: Session,
        project_id: int,
        current_user: User,
        file: UploadFile,
    ) -> DocumentResponse:
        """
        Validate, save file to disk, compute SHA-256 hash, and register in database.
        The previous version is only archived once this one is ready.
        """
        # 1. Project existence & ownership check
        project = project_repo.get_by_id(db, project_id)
        if not project:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
            )

        is_owner = project.student_id == current_user.id
        is_admin = current_user.role == "admin"
        if not (is_owner or is_admin):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn không có quyền tải tài liệu lên đề tài này.",
            )

        # 2. Filename & Extension validation
        original_filename = file.filename or "tailieu"
        ext = Path(original_filename).suffix.lower()
        if ext in LEGACY_FORMATS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Định dạng cũ '{ext}' không được hỗ trợ. "
                    f"Vui lòng mở tệp và lưu lại thành {LEGACY_FORMATS[ext]} hoặc .pdf rồi tải lên."
                ),
            )
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Định dạng tệp '{ext}' không được hỗ trợ. Vui lòng tải lên file .pdf, .docx hoặc .pptx.",
            )

        # 3. Read content & validate file size
        max_mb = settings.MAX_UPLOAD_SIZE_MB
        content = file.file.read(max_mb * 1024 * 1024 + 1)
        file_size = len(content)

        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Tệp rỗng. Vui lòng chọn tệp có nội dung.",
            )

        if file_size > max_mb * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Dung lượng tệp vượt quá giới hạn tối đa cho phép là {max_mb}MB.",
            )

        # 4. Compute SHA-256 hash
        content_hash = hashlib.sha256(content).hexdigest()

        # 5. Check duplicate upload in this project
        duplicate = document_repo.get_by_hash(db, project_id, content_hash)
        if duplicate and not duplicate.is_archived:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Tài liệu có nội dung giống hệt đã tồn tại trong đồ án (Phiên bản v{duplicate.version}).",
            )

        # 6. Determine new version number
        latest_version = document_repo.get_latest_version(db, project_id)
        new_version = latest_version + 1

        # 7. Store file on local disk via storage_provider (outside web root)
        storage_rel_path = storage_provider.save_file(
            content=content,
            subfolder="uploads/documents",
            extension=ext,
        )

        mime_type = file.content_type or "application/octet-stream"

        # 8. Persist document record
        document = document_repo.create(
            db=db,
            project_id=project_id,
            original_filename=original_filename,
            mime_type=mime_type,
            storage_path=storage_rel_path,
            file_size=file_size,
            content_hash=content_hash,
            version=new_version,
            processing_status="uploaded",
        )

        # The previous version stays current until this one is indexed (see process_document_pipeline).
        return DocumentResponse.model_validate(document)

    def get_project_documents(
        self,
        db: Session,
        project_id: int,
        current_user: User,
    ) -> DocumentListResponse:
        """Fetch all documents of a project with ownership validation."""
        project = project_repo.get_by_id(db, project_id)
        if not project:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
            )

        is_owner = project.student_id == current_user.id
        is_supervisor = project.supervisor_id == current_user.id
        is_admin = current_user.role == "admin"

        if not (is_owner or is_supervisor or is_admin):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn không có quyền xem tài liệu của đề tài này.",
            )

        docs = document_repo.get_by_project_id(db, project_id, include_archived=True)
        current = [d for d in docs if not d.is_archived]
        active_ver = next(
            (d.version for d in current if d.processing_status == "ready"),
            current[0].version if current else None,
        )

        return DocumentListResponse(
            documents=[DocumentResponse.model_validate(d) for d in docs],
            total=len(docs),
            active_version=active_ver,
        )

    def get_document_for_download(
        self,
        db: Session,
        project_id: int,
        document_id: int,
        current_user: User,
    ) -> tuple[Path, Document]:
        """Validate ownership/supervisor access and resolve physical file path for download."""
        project = project_repo.get_by_id(db, project_id)
        if not project:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
            )

        is_owner = project.student_id == current_user.id
        is_supervisor = project.supervisor_id == current_user.id
        is_admin = current_user.role == "admin"

        if not (is_owner or is_supervisor or is_admin):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn không có quyền tải tài liệu của đề tài này.",
            )

        document = document_repo.get_by_id(db, document_id)
        if not document or document.project_id != project_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy tài liệu yêu cầu.",
            )

        abs_path = storage_provider.get_file_path(document.storage_path)
        if not abs_path or not abs_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Tệp tài liệu vật lý không còn tồn tại trên máy chủ.",
            )

        return abs_path, document

    def delete_document(
        self,
        db: Session,
        project_id: int,
        document_id: int,
        current_user: User,
    ) -> Optional[Document]:
        """
        Delete the document file and record. When it was the current version, the newest earlier
        version that is ready becomes current again and is returned.
        """
        project = project_repo.get_by_id(db, project_id)
        if not project:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
            )

        is_owner = project.student_id == current_user.id
        is_admin = current_user.role == "admin"

        if not (is_owner or is_admin):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn không có quyền xóa tài liệu của đề tài này.",
            )

        document = document_repo.get_by_id(db, document_id)
        if not document or document.project_id != project_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy tài liệu cần xóa.",
            )

        if document.processing_status in IN_PROGRESS_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Tài liệu đang được xử lý. Vui lòng đợi hoàn tất rồi xoá.",
            )

        storage_path = document.storage_path
        remaining = [
            d
            for d in document_repo.get_same_group_documents(db, project_id, document.original_filename)
            if d.id != document.id
        ]
        document_repo.delete(db, document)
        storage_provider.delete_file(storage_path)

        if any(not d.is_archived and d.processing_status == "ready" for d in remaining):
            return None
        previous = next((d for d in remaining if d.processing_status == "ready"), None)
        if previous is not None:
            chunk_repo.restore_document(db, previous)
        return previous

    def requeue_document(
        self,
        db: Session,
        project_id: int,
        document_id: int,
        current_user: User,
    ) -> DocumentResponse:
        """Reset a failed or finished document so the caller can queue it for processing again."""
        project = project_repo.get_by_id(db, project_id)
        if not project or (project.student_id != current_user.id and current_user.role != "admin"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy đề tài đồ án tốt nghiệp.",
            )
        document = document_repo.get_by_id(db, document_id)
        if not document or document.project_id != project_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy tài liệu cần xử lý lại.",
            )
        if document.processing_status not in ("failed", "ready"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Tài liệu này đang được xử lý.",
            )
        if document.is_archived:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Phiên bản cũ đã lưu trữ không cần xử lý lại.",
            )
        document_repo.update_status(db, document, status="uploaded")
        return DocumentResponse.model_validate(document)

    def extract_document_text(
        self,
        db: Session,
        document_id: int,
    ) -> List[ExtractedPage]:
        """Extract structured text from a document."""
        document = document_repo.get_by_id(db, document_id)
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy tài liệu.",
            )

        abs_path = storage_provider.get_file_path(document.storage_path)
        if not abs_path or not abs_path.is_file():
            document_repo.update_status(
                db, document, status="failed", error_message="Tệp vật lý không tồn tại trên đĩa."
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Tệp tài liệu không tồn tại trên hệ thống lưu trữ.",
            )

        document_repo.update_status(db, document, status="extracting")

        try:
            pages = document_extractor.extract(abs_path, document.original_filename)
            return pages
        except Exception as e:
            document_repo.update_status(
                db, document, status="failed", error_message=str(e)
            )
            raise

    def process_document_pipeline(
        self,
        document_id: int,
        db_session: Optional[Session] = None,
    ) -> int:
        """
        Background pipeline: extract text -> split into passages -> embed -> publish.

        Publishing replaces the passages and archives the previous version in one transaction, so
        a document that fails at any step leaves the previous version in use.
        Returns the number of passages, or 0 on failure.
        """
        from app.db.session import SessionLocal

        with ai_slot():
            db = db_session or SessionLocal()
            try:
                return self._process_document(db, document_id)
            finally:
                if db_session is None:
                    db.close()

    def _process_document(self, db: Session, document_id: int) -> int:
        document = document_repo.get_by_id(db, document_id)
        if not document:
            logger.warning(f"Document #{document_id} was deleted before it could be processed.")
            return 0

        try:
            abs_path = storage_provider.get_file_path(document.storage_path)
            if not abs_path or not abs_path.is_file():
                raise DocumentProcessingError("Tệp tài liệu không tồn tại trên hệ thống lưu trữ.")

            document_repo.update_status(db, document, status="extracting")
            pages = document_extractor.extract(abs_path, document.original_filename)
            if not pages:
                raise DocumentProcessingError(
                    "Không trích xuất được nội dung văn bản từ tệp (tệp rỗng hoặc PDF dạng ảnh scan)."
                )

            document_repo.update_status(db, document, status="indexing")
            chunks = chunking_service.chunk_extracted_pages(pages)
            if not chunks:
                raise DocumentProcessingError("Không thể chia nhỏ đoạn văn bản từ tài liệu.")

            embeddings = embedding_service.embed_batch([c.text for c in chunks])

            others = [
                d
                for d in document_repo.get_same_group_documents(
                    db, document.project_id, document.original_filename
                )
                if d.id != document.id
            ]
            newer_is_ready = any(
                d.version > document.version and d.processing_status == "ready" for d in others
            )
            chunk_repo.publish_document_chunks(
                db=db,
                document=document,
                chunks=chunks,
                embeddings=embeddings,
                embedding_model=embedding_service.model,
                superseded_document_ids=[d.id for d in others if d.version < document.version],
                superseded_by_newer=newer_is_ready,
            )
            logger.info(f"Document #{document.id} is ready: {len(chunks)} passages indexed.")
        except Exception as e:
            db.rollback()
            if isinstance(e, (DocumentProcessingError, EmbeddingUnavailableError, DocumentExtractionError)):
                logger.warning(f"Document #{document_id} could not be processed: {e}")
                message = str(e)
            else:
                # Unexpected errors may contain server paths; keep them in the log only.
                logger.error(f"Error processing document {document_id}: {e}", exc_info=True)
                message = "Lỗi máy chủ khi xử lý tài liệu. Vui lòng bấm Xử lý lại."
            document = document_repo.get_by_id(db, document_id)
            if document:
                document_repo.update_status(db, document, status="failed", error_message=message)
            return 0

        if not newer_is_ready:
            self._refresh_knowledge_profile(db, document.project_id)
        return len(chunks)

    @staticmethod
    def _refresh_knowledge_profile(db: Session, project_id: int) -> None:
        """The document stays usable even when its summary cannot be generated."""
        from app.services.knowledge_profile_service import knowledge_profile_service

        try:
            knowledge_profile_service.generate_profile(db=db, project_id=project_id)
        except Exception as e:
            db.rollback()
            logger.warning(f"Could not refresh the knowledge profile of project {project_id}: {e}")


document_service = DocumentService()

