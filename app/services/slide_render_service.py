"""
Slide Render Service for Mode B (Full Slide Presentation).

Converts uploaded PPTX/PPT slide decks to PDF via LibreOffice headless (or reads PDF directly),
renders every page to cached PNG images using PyMuPDF, and maps extracted slide text strictly
by original 1-based slide_index so image-only / diagram-only slides never shift slide order.
"""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.document_extractor import document_extractor
from app.storage import storage_provider

logger = logging.getLogger(__name__)

SUPPORTED_SLIDE_EXTENSIONS = {".pptx", ".ppt", ".pdf"}
_LO_CANDIDATE_PATHS = (
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    "/usr/bin/soffice",
    "/usr/bin/libreoffice",
)


class SlideRenderError(RuntimeError):
    """Structured error raised when slide rendering fails."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class RenderedSlideDeck:
    document_id: int
    document_filename: str
    document_version: int
    total_slides: int
    slides: List[Dict[str, Any]]


class SlideRenderService:
    """Render PPTX/PDF slide decks once per document version into cached PNG pages."""

    RENDER_ZOOM: float = 1.5
    LIBREOFFICE_TIMEOUT_SECONDS: int = 120

    @staticmethod
    def is_supported_slide_filename(filename: str) -> bool:
        return Path(filename or "").suffix.lower() in SUPPORTED_SLIDE_EXTENSIONS

    @staticmethod
    def find_libreoffice_binary() -> Optional[str]:
        configured = (getattr(settings, "LIBREOFFICE_PATH", "") or "").strip()
        if configured and Path(configured).is_file():
            return configured

        for cmd in ("soffice", "libreoffice"):
            found = shutil.which(cmd)
            if found:
                return found

        for candidate in _LO_CANDIDATE_PATHS:
            if Path(candidate).is_file():
                return candidate
        return None

    def _storage_root(self) -> Path:
        base = getattr(storage_provider, "base_dir", None)
        return Path(base).resolve() if base else Path(settings.STORAGE_DIR).resolve()

    def _cache_dir_for_document(self, document: Document) -> Path:
        hash_prefix = (document.content_hash or "nohash")[:12]
        safe_hash = "".join(c for c in hash_prefix if c.isalnum()) or "nohash"
        folder = (
            self._storage_root()
            / "slides"
            / f"project_{document.project_id}"
            / f"doc_{document.id}_v{document.version}_{safe_hash}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _load_cached_manifest(self, cache_dir: Path) -> Optional[List[Dict[str, Any]]]:
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not data:
                return None
            for item in data:
                rel = item.get("image_rel_path")
                if not rel:
                    return None
                resolved = storage_provider.get_file_path(rel)
                if not resolved or not resolved.is_file():
                    return None
            return data
        except Exception as exc:
            logger.warning("Corrupt slide cache manifest at %s (%s); re-rendering.", manifest_path, exc)
            return None

    def _convert_pptx_to_pdf(self, source_path: Path, out_dir: Path) -> Path:
        soffice = self.find_libreoffice_binary()
        if not soffice:
            raise SlideRenderError(
                "Chưa tìm thấy LibreOffice (soffice) trên máy chủ để chuyển đổi file PPTX sang slide. "
                "Vui lòng cài LibreOffice hoặc cấu hình LIBREOFFICE_PATH (hoặc tải file slide dạng PDF).",
                status_code=503,
            )

        with tempfile.TemporaryDirectory(prefix="thesisai_lo_") as tmp_profile:
            profile_uri = Path(tmp_profile).resolve().as_uri()
            cmd = [
                soffice,
                f"-env:UserInstallation={profile_uri}",
                "--headless",
                "--nologo",
                "--nodefault",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_dir),
                str(source_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.LIBREOFFICE_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired as exc:
                raise SlideRenderError(
                    "Quá thời gian chuyển đổi file PPTX bằng LibreOffice.",
                    status_code=504,
                ) from exc
            except OSError as exc:
                raise SlideRenderError(
                    f"Không thể khởi chạy LibreOffice: {exc}",
                    status_code=503,
                ) from exc

            if proc.returncode != 0:
                stderr_hint = (proc.stderr or proc.stdout or "").strip()[:300]
                raise SlideRenderError(
                    f"LibreOffice không thể chuyển đổi file PPTX sang PDF ({stderr_hint}).",
                    status_code=422,
                )

        expected_pdf = out_dir / f"{source_path.stem}.pdf"
        if expected_pdf.is_file():
            return expected_pdf

        pdf_candidates = list(out_dir.glob("*.pdf"))
        if pdf_candidates:
            return pdf_candidates[0]

        raise SlideRenderError(
            "Không tìm thấy tệp PDF đầu ra sau khi chuyển đổi PPTX bằng LibreOffice.",
            status_code=422,
        )

    def _build_slide_text_map(
        self,
        db: Session,
        document: Document,
        source_path: Path,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Map extracted text strictly by original 1-based slide/page number.
        Image-only slides simply have no entry here and are preserved with has_text=False.
        """
        text_map: Dict[int, Dict[str, Any]] = {}

        chunks = (
            db.query(DocumentChunk)
            .filter(
                DocumentChunk.document_id == document.id,
                DocumentChunk.is_active == True,
            )
            .order_by(DocumentChunk.chunk_index.asc())
            .all()
        )
        for ch in chunks:
            page_no = ch.page_number
            if not page_no or page_no < 1:
                continue
            txt = (ch.text or "").strip()
            if not txt:
                continue
            entry = text_map.setdefault(page_no, {"title": None, "parts": []})
            if not entry["title"] and (ch.section_title or "").strip():
                entry["title"] = ch.section_title.strip()
            entry["parts"].append(txt)

        if text_map:
            return {
                page_no: {
                    "title": info["title"],
                    "text": "\n".join(info["parts"]).strip(),
                }
                for page_no, info in text_map.items()
            }

        # Fallback: extract directly from source file without shifting indices
        try:
            extracted_pages = document_extractor.extract(source_path, document.original_filename)
            for page in extracted_pages:
                txt = (page.text or "").strip()
                if page.page_number >= 1 and txt:
                    text_map[page.page_number] = {
                        "title": (page.section_title or "").strip() or None,
                        "text": txt,
                    }
        except Exception as exc:
            logger.warning(
                "Direct text extraction skipped for doc #%s (%s); continuing with visual slides only.",
                document.id,
                exc,
            )

        return text_map

    def render_document_slides(
        self,
        db: Session,
        document: Document,
    ) -> RenderedSlideDeck:
        """
        Render all slides of a PPTX/PPT/PDF document to cached PNGs and return ordered 1..N manifest.
        Never calls Ollama; safe to run offline.
        """
        ext = Path(document.original_filename or "").suffix.lower()
        if ext not in SUPPORTED_SLIDE_EXTENSIONS:
            raise SlideRenderError(
                f"Tệp '{document.original_filename}' không phải định dạng slide được hỗ trợ (.pptx, .ppt, .pdf).",
                status_code=400,
            )

        source_path = storage_provider.get_file_path(document.storage_path)
        if not source_path or not source_path.is_file():
            raise SlideRenderError(
                "Tệp slide vật lý không còn tồn tại trên máy chủ. Vui lòng tải lại file slide.",
                status_code=404,
            )

        cache_dir = self._cache_dir_for_document(document)
        cached = self._load_cached_manifest(cache_dir)
        if cached is not None:
            return RenderedSlideDeck(
                document_id=document.id,
                document_filename=document.original_filename,
                document_version=document.version,
                total_slides=len(cached),
                slides=cached,
            )

        # Convert PPTX/PPT to PDF once inside cache_dir (or read PDF directly)
        if ext in (".pptx", ".ppt"):
            pdf_path = self._convert_pptx_to_pdf(source_path, cache_dir)
        else:
            pdf_path = source_path

        # Map extracted text by original slide number (preserving image-only gaps)
        text_map = self._build_slide_text_map(db, document, source_path)

        storage_root = self._storage_root()
        rendered_paths = self._render_pdf_pages_to_png(pdf_path, cache_dir)
        manifest: List[Dict[str, Any]] = []
        for idx, img_path in enumerate(rendered_paths, start=1):
            rel_path = img_path.relative_to(storage_root).as_posix()
            text_info = text_map.get(idx)
            slide_text = (text_info.get("text") if text_info else "") or ""
            has_text = bool(slide_text.strip())
            title = text_info.get("title") if text_info else None

            manifest.append(
                {
                    "slide_index": idx,
                    "title": title,
                    "has_text": has_text,
                    "text_preview": slide_text[:280],
                    "image_rel_path": rel_path,
                }
            )

        # Persist manifest cache for instant reload
        (cache_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return RenderedSlideDeck(
            document_id=document.id,
            document_filename=document.original_filename,
            document_version=document.version,
            total_slides=len(manifest),
            slides=manifest,
        )

    def _render_pdf_pages_to_png(self, pdf_path: Path, cache_dir: Path) -> List[Path]:
        """Render every PDF page (1..N) to crisp PNG images using pypdfium2 or PyMuPDF."""
        # 1. Prefer lightweight pypdfium2 (Chrome PDFium engine)
        try:
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(str(pdf_path))
            try:
                total_pages = len(pdf)
                if total_pages <= 0:
                    raise SlideRenderError("Bộ slide không có trang nào để trình chiếu.", status_code=422)
                out_paths: List[Path] = []
                for idx in range(1, total_pages + 1):
                    page = pdf[idx - 1]
                    try:
                        bitmap = page.render(scale=self.RENDER_ZOOM)
                        pil_img = bitmap.to_pil()
                        img_path = (cache_dir / f"slide_{idx:03d}.png").resolve()
                        pil_img.save(str(img_path), format="PNG")
                        out_paths.append(img_path)
                    finally:
                        page.close()
                return out_paths
            finally:
                pdf.close()
        except ImportError:
            pass
        except SlideRenderError:
            raise
        except Exception as exc:
            raise SlideRenderError(f"Không thể render các trang slide từ PDF: {exc}", status_code=422) from exc

        # 2. Fallback to PyMuPDF (fitz) if installed
        try:
            import fitz

            pdf_doc = fitz.open(str(pdf_path))
            try:
                total_pages = len(pdf_doc)
                if total_pages <= 0:
                    raise SlideRenderError("Bộ slide không có trang nào để trình chiếu.", status_code=422)
                matrix = fitz.Matrix(self.RENDER_ZOOM, self.RENDER_ZOOM)
                out_paths = []
                for idx in range(1, total_pages + 1):
                    page = pdf_doc[idx - 1]
                    pix = page.get_pixmap(matrix=matrix, alpha=False)
                    img_path = (cache_dir / f"slide_{idx:03d}.png").resolve()
                    pix.save(str(img_path))
                    out_paths.append(img_path)
                return out_paths
            finally:
                pdf_doc.close()
        except ImportError as exc:
            raise SlideRenderError(
                "Thiếu thư viện pypdfium2 hoặc PyMuPDF trên máy chủ để xuất ảnh slide.",
                status_code=503,
            ) from exc
        except SlideRenderError:
            raise
        except Exception as exc:
            raise SlideRenderError(f"Không thể mở bản PDF của bộ slide để render: {exc}", status_code=422) from exc

    def get_slide_image_path(
        self,
        slides_manifest: List[Dict[str, Any]],
        slide_index: int,
    ) -> Optional[Path]:
        for item in slides_manifest or []:
            if int(item.get("slide_index", 0)) == slide_index:
                rel = item.get("image_rel_path")
                if not rel:
                    return None
                return storage_provider.get_file_path(rel)
        return None


slide_render_service = SlideRenderService()
