"""
Integration & Acceptance Tests for Phase 12.1: Mode B (Full Slide Presentation).

Acceptance criteria verified:
1. Build a real 5-slide .pptx where Slide 3 contains ONLY an image (0 text).
2. Confirm Mode B session creation succeeds (201) EVEN WHEN Ollama & QuestionGenerator are completely disabled.
3. Confirm total_slides == 5 with exact slide_index order [1, 2, 3, 4, 5],
   Slide 3 has has_text == False while Slides 1, 2, 4, 5 have has_text == True (no order shift!).
4. Confirm GET /api/practice/sessions/{id}/slides/1..5 return 200 image/png with valid PNG headers.
5. Confirm 403 Forbidden blocks cross-student access to Mode B session & slide images.
6. Confirm session list & detail endpoints return Mode B presentation metadata cleanly.
"""
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.security import create_access_token, hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.document import Document
from app.models.project import ThesisProject
from app.models.user import User
from app.repositories.chunk_repo import chunk_repo
from app.schemas.document import ChunkItem
from app.services.document_extractor import document_extractor
from app.services.question_generator import question_generator_service
from app.services.slide_render_service import slide_render_service
from app.storage import storage_provider

TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def _create_5_slide_pptx_with_image_only_slide3() -> bytes:
    """Create a real 5-slide PPTX where Slide 3 is strictly an architecture diagram image with zero text."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]
    title_content_layout = prs.slide_layouts[1]

    # Slide 1: Cover / Title
    s1 = prs.slides.add_slide(title_content_layout)
    s1.shapes.title.text = "Giới thiệu Đề tài Đồ án Tốt nghiệp"
    s1.placeholders[1].text = "Hệ thống luyện tập bảo vệ đồ án ứng dụng AI cục bộ."

    # Slide 2: Problem & Objectives
    s2 = prs.slides.add_slide(title_content_layout)
    s2.shapes.title.text = "Bài toán và Mục tiêu"
    s2.placeholders[1].text = "Hỗ trợ sinh viên luyện thuyết trình slide và phản biện bằng giọng nói."

    # Slide 3: IMAGE-ONLY DIAGRAM (ZERO TEXT SHAPES!)
    s3 = prs.slides.add_slide(blank_layout)
    img = Image.new("RGB", (800, 450), color=(245, 240, 232))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 120, 280, 320], outline=(217, 119, 87), width=6)
    draw.rectangle([500, 120, 720, 320], outline=(31, 30, 29), width=6)
    draw.line([280, 220, 500, 220], fill=(217, 119, 87), width=6)
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_buf.seek(0)
    s3.shapes.add_picture(img_buf, Inches(2.0), Inches(1.2), width=Inches(9.0))

    # Slide 4: Implementation Results
    s4 = prs.slides.add_slide(title_content_layout)
    s4.shapes.title.text = "Kết quả Thực nghiệm"
    s4.placeholders[1].text = "Độ trễ trung bình 180ms và chạy ổn định trên máy 16GB RAM."

    # Slide 5: Conclusion
    s5 = prs.slides.add_slide(title_content_layout)
    s5.shapes.title.text = "Kết luận và Hướng phát triển"
    s5.placeholders[1].text = "Hoàn thiện chế độ Mode B trình chiếu slide và đánh giá toàn bài."

    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def test_mode_b_5_slide_pptx_with_image_only_slide3():
    print("\n--- Phase 12.1 Acceptance Test: 5-Slide PPTX (Image-Only Slide 3) + Ollama OFF ---")
    assert slide_render_service.find_libreoffice_binary() is not None, (
        "LibreOffice (soffice) must be installed to run 12.1 PPTX rendering acceptance test!"
    )

    db = TestingSessionLocal()
    orig_base_dir = storage_provider.base_dir
    orig_docs_dir = storage_provider.documents_dir
    orig_gen = question_generator_service.generate_questions_for_project

    # Simulate Ollama & QuestionGenerator completely OFF (must NEVER be called in Mode B!)
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Mode B must NOT invoke question_generator_service / Ollama!")

    question_generator_service.generate_questions_for_project = _fail_if_called

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_12_1_test_") as tmp_storage:
            storage_provider.base_dir = Path(tmp_storage).resolve()
            storage_provider.documents_dir = (storage_provider.base_dir / "uploads" / "documents").resolve()
            storage_provider.documents_dir.mkdir(parents=True, exist_ok=True)

            # Create owner & another student
            owner = User(
                email="slide_owner@student.edu.vn",
                name="Sinh Viên Thuyết Trình",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            other = User(
                email="slide_other@student.edu.vn",
                name="Sinh Viên Khác",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            db.add_all([owner, other])
            db.commit()
            db.refresh(owner)
            db.refresh(other)

            project = ThesisProject(
                student_id=owner.id,
                title="Đồ án Kiểm thử Mode B",
                topic="Kỹ thuật phần mềm",
                status="IN_PROGRESS",
            )
            db.add(project)
            db.commit()
            db.refresh(project)

            # Save 5-slide PPTX into isolated test storage
            pptx_bytes = _create_5_slide_pptx_with_image_only_slide3()
            rel_path = storage_provider.save_file(
                content=pptx_bytes,
                subfolder=f"uploads/documents/project_{project.id}",
                extension="pptx",
            )
            abs_pptx = storage_provider.get_file_path(rel_path)
            assert abs_pptx is not None and abs_pptx.is_file()

            # Confirm extractor skips image-only Slide 3 (returns only pages 1, 2, 4, 5)
            extracted = document_extractor.extract_from_pptx(abs_pptx)
            assert [p.page_number for p in extracted] == [1, 2, 4, 5], (
                f"Expected extracted text pages [1, 2, 4, 5], got {[p.page_number for p in extracted]}"
            )

            doc = Document(
                project_id=project.id,
                original_filename="BaoVe_Demo_5Slides.pptx",
                mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                storage_path=rel_path,
                file_size=len(pptx_bytes),
                content_hash="abcdef1234567890",
                version=1,
                is_archived=False,
                processing_status="ready",
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)

            # Seed extracted text chunks for slides 1, 2, 4, 5 (intentionally NO chunk for Slide 3)
            chunk_items = [
                ChunkItem(
                    chunk_index=i,
                    section_title=p.section_title,
                    page_number=p.page_number,
                    text=p.text,
                )
                for i, p in enumerate(extracted)
            ]
            chunk_repo.bulk_create_chunks(
                db=db,
                project_id=project.id,
                document_id=doc.id,
                chunks=chunk_items,
                embeddings=[[0.01] * 1024 for _ in chunk_items],
            )

            token_owner = create_access_token({"sub": str(owner.id), "role": "student"})
            token_other = create_access_token({"sub": str(other.id), "role": "student"})
            headers_owner = {"Authorization": f"Bearer {token_owner}"}
            headers_other = {"Authorization": f"Bearer {token_other}"}

            # 1. Create Mode B session with Ollama/QuestionGenerator disabled
            res = client.post(
                f"/api/projects/{project.id}/practice/sessions",
                headers=headers_owner,
                json={"mode": "full_presentation", "document_id": doc.id},
            )
            assert res.status_code == 201, f"Expected 201, got {res.status_code}: {res.text}"
            data = res.json()
            session_id = data["id"]
            assert data["mode"] == "full_presentation"
            assert data["questions"] == []
            pres = data["presentation"]
            assert pres is not None
            assert pres["document_id"] == doc.id
            assert pres["document_version"] == 1
            assert pres["total_slides"] == 5

            slides = pres["slides"]
            assert [s["slide_index"] for s in slides] == [1, 2, 3, 4, 5]
            assert slides[0]["has_text"] is True
            assert slides[1]["has_text"] is True
            assert slides[2]["has_text"] is False, "Slide 3 (image-only) must have has_text=False and remain index 3!"
            assert slides[3]["has_text"] is True
            assert slides[4]["has_text"] is True
            print("PASS: Mode B created with 5 ordered slides (Slide 3 image-only preserved) while Ollama is OFF.")

            # 2. Fetch all 5 rendered PNG slide images & verify PNG signature
            for idx in range(1, 6):
                img_res = client.get(
                    f"/api/practice/sessions/{session_id}/slides/{idx}",
                    headers=headers_owner,
                )
                assert img_res.status_code == 200, f"Slide {idx} failed: {img_res.status_code}"
                assert img_res.headers["content-type"].startswith("image/png")
                assert img_res.content[:8] == b"\x89PNG\r\n\x1a\n", f"Slide {idx} is not a valid PNG!"
            print("PASS: All 5 rendered slide PNG images fetched cleanly with valid PNG headers.")

            # 3. Cross-student authorization check (403 Forbidden)
            forbid_img = client.get(
                f"/api/practice/sessions/{session_id}/slides/3",
                headers=headers_other,
            )
            assert forbid_img.status_code == 403
            print("PASS: Cross-student access to slide images blocked (403 Forbidden).")

            # 4. List & detail endpoints include presentation metadata
            res_list = client.get(
                f"/api/projects/{project.id}/practice/sessions",
                headers=headers_owner,
            )
            assert res_list.status_code == 200
            list_items = res_list.json()
            assert len(list_items) == 1
            assert list_items[0]["mode"] == "full_presentation"
            assert list_items[0]["total_slides"] == 5
            assert list_items[0]["document_filename"] == "BaoVe_Demo_5Slides.pptx"

            res_detail = client.get(
                f"/api/practice/sessions/{session_id}",
                headers=headers_owner,
            )
            assert res_detail.status_code == 200
            assert res_detail.json()["presentation"]["total_slides"] == 5
            print("PASS: Session list & detail return Mode B presentation metadata.")

            # 5. Second Mode B session on same PPTX uses cached manifest cleanly
            res2 = client.post(
                f"/api/projects/{project.id}/practice/sessions",
                headers=headers_owner,
                json={"mode": "full_presentation"},
            )
            assert res2.status_code == 201
            assert res2.json()["presentation"]["total_slides"] == 5
            print("PASS: Subsequent Mode B session reused cached slides & auto-selected PPTX deck.")

    finally:
        storage_provider.base_dir = orig_base_dir
        storage_provider.documents_dir = orig_docs_dir
        question_generator_service.generate_questions_for_project = orig_gen
        db.close()


if __name__ == "__main__":
    test_mode_b_5_slide_pptx_with_image_only_slide3()
    print("\nALL PHASE 12.1 ACCEPTANCE TESTS PASSED!")
