import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# Keep table blocks inside one passage (see ChunkingService.target_chunk_size).
MAX_TABLE_BLOCK_CHARS = 600
MAX_DOCX_BLOCK_CHARS = 1600
_TABLE_CAPTION_RE = re.compile(r"^bảng\s+[\d.IVX]+", re.IGNORECASE)


@dataclass
class ExtractedPage:
    """
    Text of one page or slide, or of one part of a DOCX section.

    `page_number` is None for DOCX: page breaks are decided when Word lays the file out, so the
    file itself does not say which page a paragraph is on.
    """
    page_number: Optional[int]
    section_title: Optional[str]
    text: str


class DocumentExtractionError(ValueError):
    """The file cannot be read; the message is shown to the user and holds no server path."""


def _unreadable(kind: str) -> str:
    return f"Không đọc được tệp {kind}. Tệp có thể bị hỏng, có mật khẩu hoặc sai định dạng."


def _table_blocks(table, caption: Optional[str]) -> List[str]:
    """
    Render a DOCX table as "cell | cell" lines, split into blocks that repeat the caption and the
    header row so that every block still says which table and columns it belongs to.
    """
    rows: List[str] = []
    for row in table.rows:
        cells: List[str] = []
        previous = None
        for cell in row.cells:
            # A merged cell is returned once for every column it spans.
            if cell._tc is previous:
                continue
            previous = cell._tc
            cells.append(" ".join(cell.text.split()))
        if any(cells):
            rows.append(" | ".join(cells))
    if not rows:
        return []

    header = rows[0]
    prefix = [caption, header] if caption else [header]
    blocks: List[str] = []
    current = list(prefix)
    for row in rows[1:]:
        if len(current) > len(prefix) and sum(map(len, current)) + len(row) > MAX_TABLE_BLOCK_CHARS:
            blocks.append("\n".join(current))
            current = list(prefix)
        current.append(row)
    blocks.append("\n".join(current))
    return blocks


class DocumentExtractor:
    """Extracts structured text from PDF, DOCX, and PPTX files."""

    def extract_from_pdf(self, file_path: Path) -> List[ExtractedPage]:
        """Extract text page by page from PDF using pypdf."""
        from pypdf import PdfReader

        pages: List[ExtractedPage] = []
        try:
            reader = PdfReader(str(file_path))
            for idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                clean_text = raw_text.strip()
                if clean_text:
                    # Detect first line as potential section title if short
                    lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
                    section_title = None
                    if lines and len(lines[0]) <= 80 and not lines[0].endswith("."):
                        section_title = lines[0]

                    pages.append(
                        ExtractedPage(
                            page_number=idx,
                            section_title=section_title,
                            text=clean_text,
                        )
                    )
        except Exception as e:
            logger.error(f"Error extracting text from PDF {file_path}: {e}")
            raise DocumentExtractionError(_unreadable("PDF")) from e

        return pages

    def extract_from_docx(self, file_path: Path) -> List[ExtractedPage]:
        """Extract text organized by headings and logical blocks from DOCX."""
        import docx

        from docx.table import Table

        pages: List[ExtractedPage] = []
        try:
            doc = docx.Document(str(file_path))
            current_title = "Phần mở đầu"
            blocks: List[str] = []

            def flush() -> None:
                if blocks:
                    pages.append(
                        ExtractedPage(
                            page_number=None,
                            section_title=current_title,
                            text="\n\n".join(blocks),
                        )
                    )
                    blocks.clear()

            # Paragraphs and tables in the order they appear in the document
            for item in doc.iter_inner_content():
                if isinstance(item, Table):
                    caption = blocks[-1] if blocks and _TABLE_CAPTION_RE.match(blocks[-1]) else None
                    if caption:
                        blocks.pop()
                    for table_block in _table_blocks(item, caption):
                        blocks.append(table_block)
                        if sum(map(len, blocks)) >= MAX_DOCX_BLOCK_CHARS:
                            flush()
                    continue

                text = item.text.strip()
                if not text:
                    continue

                style_name = item.style.name if item.style else ""
                is_heading = (
                    style_name.startswith("Heading")
                    or style_name.startswith("TieuDe")
                    or "Title" in style_name
                )
                if is_heading:
                    flush()
                    current_title = text[:255]
                    continue

                blocks.append(text)
                if sum(map(len, blocks)) >= MAX_DOCX_BLOCK_CHARS:
                    flush()

            flush()
        except Exception as e:
            logger.error(f"Error extracting text from DOCX {file_path}: {e}")
            raise DocumentExtractionError(_unreadable("DOCX")) from e

        return pages

    def extract_from_pptx(self, file_path: Path) -> List[ExtractedPage]:
        """Extract text slide by slide from PPTX with slide titles."""
        from pptx import Presentation

        slides: List[ExtractedPage] = []
        try:
            prs = Presentation(str(file_path))
            for idx, slide in enumerate(prs.slides, start=1):
                slide_title: Optional[str] = None
                slide_lines: List[str] = []

                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for p in shape.text_frame.paragraphs:
                            line = p.text.strip()
                            if line:
                                is_title_shape = (
                                    shape == slide.shapes.title
                                    or "title" in shape.name.lower()
                                )
                                if is_title_shape and slide_title is None:
                                    slide_title = line
                                else:
                                    slide_lines.append(line)

                # Include slide tables if any
                for shape in slide.shapes:
                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = " | ".join(
                                cell.text.strip() for cell in row.cells if cell.text.strip()
                            )
                            if row_text:
                                slide_lines.append(row_text)

                combined_text = "\n".join(slide_lines).strip()
                if not combined_text and slide_title:
                    combined_text = slide_title

                if combined_text:
                    slides.append(
                        ExtractedPage(
                            page_number=idx,
                            section_title=slide_title,
                            text=combined_text,
                        )
                    )
        except Exception as e:
            logger.error(f"Error extracting text from PPTX {file_path}: {e}")
            raise DocumentExtractionError(_unreadable("PPTX")) from e

        return slides

    def extract(self, file_path: Path, filename: str) -> List[ExtractedPage]:
        """Dispatch extraction based on file extension."""
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            return self.extract_from_pdf(file_path)
        elif ext == ".docx":
            return self.extract_from_docx(file_path)
        elif ext == ".pptx":
            return self.extract_from_pptx(file_path)
        else:
            raise DocumentExtractionError(f"Định dạng tệp '{ext}' không được hỗ trợ. Chỉ hỗ trợ .pdf, .docx, .pptx.")


document_extractor = DocumentExtractor()

