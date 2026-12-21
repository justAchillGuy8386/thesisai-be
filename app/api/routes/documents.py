from fastapi import APIRouter, Depends, UploadFile, File, BackgroundTasks, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.user import User
from app.api.deps import get_current_user, require_student
from app.schemas.document import DocumentResponse, DocumentListResponse
from app.services.background_worker import background_worker
from app.services.document_service import document_service

router = APIRouter(prefix="/projects/{project_id}/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Tải lên tài liệu đồ án (PDF, DOCX, PPTX)",
)
def upload_document(
    project_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Tệp tài liệu đồ án (tối đa 50MB, định dạng PDF, DOCX, PPTX)"),
    db: Session = Depends(get_db),
    current_student: User = Depends(require_student),
) -> DocumentResponse:
    """
    Sinh viên tải lên tài liệu đề cương hoặc toàn văn luận văn tốt nghiệp.
    Hệ thống kiểm tra bảo mật, định dạng, sinh mã băm SHA-256, tự động cập nhật số phiên bản (versioning),
    và tự động kích hoạt background task để bóc tách cấu trúc và lưu chunks.
    """
    document = document_service.upload_document(
        db=db,
        project_id=project_id,
        current_user=current_student,
        file=file,
    )

    # Queue background task for extraction and chunking
    background_tasks.add_task(
        background_worker.submit, document_service.process_document_pipeline, document.id
    )

    return document


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="Lấy danh sách tài liệu của đề tài",
)
def list_documents(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentListResponse:
    """
    Lấy toàn bộ danh sách tài liệu đã tải lên của đề tài, bao gồm các phiên bản cũ đã lưu trữ.
    """
    return document_service.get_project_documents(
        db=db,
        project_id=project_id,
        current_user=current_user,
    )


@router.get(
    "/{document_id}/download",
    summary="Tải hoặc xem tệp tài liệu gốc của đồ án (Sinh viên & Giảng viên hướng dẫn)",
)
def download_document(
    project_id: int,
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Trả về tệp tài liệu gốc (PDF, DOCX, PPTX) cho sinh viên sở hữu đề tài
    hoặc giảng viên được phân công hướng dẫn.
    """
    abs_path, document = document_service.get_document_for_download(
        db=db,
        project_id=project_id,
        document_id=document_id,
        current_user=current_user,
    )
    return FileResponse(
        path=str(abs_path),
        media_type=document.mime_type or "application/octet-stream",
        filename=document.original_filename,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Xóa tài liệu khỏi đề tài",
)
def delete_document(
    project_id: int,
    document_id: int,
    db: Session = Depends(get_db),
    current_student: User = Depends(require_student),
):
    """
    Xóa tài liệu và tệp tin lưu trữ tương ứng khỏi hệ thống.
    """
    restored = document_service.delete_document(
        db=db,
        project_id=project_id,
        document_id=document_id,
        current_user=current_student,
    )
    message = "Đã xóa tài liệu thành công"
    if restored is not None:
        message += f". Phiên bản v{restored.version} đã được dùng lại."
    return {
        "message": message,
        "restored_document_id": restored.id if restored is not None else None,
    }


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Xử lý lại tài liệu bị lỗi hoặc cần lập chỉ mục lại",
)
def reprocess_document(
    project_id: int,
    document_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_student: User = Depends(require_student),
) -> DocumentResponse:
    """Đưa tài liệu vào lại hàng đợi bóc tách và lập chỉ mục. Dữ liệu cũ vẫn dùng được cho tới khi xong."""
    document = document_service.requeue_document(
        db=db,
        project_id=project_id,
        document_id=document_id,
        current_user=current_student,
    )
    background_tasks.add_task(
        background_worker.submit, document_service.process_document_pipeline, document.id
    )
    return document

