"""
Integration & Acceptance Tests for Phase 12.4:
Evidence-Based Mode B Presentation Report (Timing, Slide+Thesis Content Alignment,
Image-Only Slide Honesty, Holistic Evaluation, and Access Control).
"""
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.document import Document
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.session import PracticeSession
from app.models.user import User
from app.repositories.chunk_repo import chunk_repo
from app.schemas.document import ChunkItem
from app.services.audio_analysis_service import audio_analysis_service
from app.services.embedding_service import embedding_service
from app.services.presentation_evaluation_service import (
    IMAGE_ONLY_EVIDENCE_NOTE,
    presentation_evaluation_service,
)
from app.services.presentation_processing_pipeline import presentation_processing_pipeline
from app.services.stt_service import stt_service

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


def test_mode_b_evidence_based_report_end_to_end():
    import app.services.presentation_processing_pipeline as ppp_mod

    db = TestingSessionLocal()
    orig_storage = settings.STORAGE_DIR
    orig_transcribe = stt_service.transcribe_audio
    orig_analyze = audio_analysis_service.analyze_speech
    orig_embed = embedding_service.embed_batch
    orig_ollama = presentation_evaluation_service._post_ollama_chat
    orig_session_local = ppp_mod.SessionLocal

    ppp_mod.SessionLocal = TestingSessionLocal
    embedding_service.embed_batch = lambda texts, batch_size=16: [
        embedding_service._fallback_embedding(t) for t in texts
    ]

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_12_4_test_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir

            student = User(
                email="rep_student@student.edu.vn",
                name="Sinh Viên Bảo Vệ",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            lecturer = User(
                email="rep_lecturer@edu.vn",
                name="Giảng Viên Hướng Dẫn",
                role="lecturer",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            outsider = User(
                email="rep_outsider@student.edu.vn",
                name="Sinh Viên Ngoài",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            db.add_all([student, lecturer, outsider])
            db.commit()
            db.refresh(student)
            db.refresh(lecturer)
            db.refresh(outsider)

            project = ThesisProject(
                student_id=student.id,
                supervisor_id=lecturer.id,
                title="Hệ thống Thương mại Điện tử Laravel & Redis",
                topic="Kỹ thuật phần mềm",
                status="IN_PROGRESS",
            )
            db.add(project)
            db.commit()
            db.refresh(project)

            # Active thesis report document (.docx) + active slide document (.pptx)
            report_doc = Document(
                project_id=project.id,
                original_filename="BaoCao_DoAn.docx",
                mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                storage_path="uploads/documents/report.docx",
                file_size=4096,
                content_hash="hash_report_124",
                version=1,
                is_archived=False,
                processing_status="ready",
            )
            slide_doc = Document(
                project_id=project.id,
                original_filename="Slide_BaoVe.pptx",
                mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                storage_path="uploads/documents/slide.pptx",
                file_size=2048,
                content_hash="hash_slide_124",
                version=2,
                is_archived=False,
                processing_status="ready",
            )
            db.add_all([report_doc, slide_doc])
            db.commit()
            db.refresh(report_doc)
            db.refresh(slide_doc)

            thesis_text = (
                "Kiến trúc ba tầng sử dụng Laravel kết hợp bộ nhớ đệm Redis và cơ sở dữ liệu MySQL "
                "đạt thời gian phản hồi trung bình 180 ms với 150 người dùng đồng thời."
            )
            chunk_repo.bulk_create_chunks(
                db=db,
                project_id=project.id,
                document_id=report_doc.id,
                chunks=[
                    ChunkItem(
                        chunk_index=0,
                        section_title="Chương 4: Kiến trúc & Hiệu năng",
                        page_number=42,
                        text=thesis_text,
                    )
                ],
                embeddings=[embedding_service._fallback_embedding(thesis_text)],
            )

            session_obj = PracticeSession(
                project_id=project.id,
                mode="full_presentation",
                status="in_progress",
                knowledge_profile_version=1,
            )
            db.add(session_obj)
            db.commit()
            db.refresh(session_obj)

            # 4 slides: Slide 1 text, Slide 2 text, Slide 3 IMAGE-ONLY (has_text=False), Slide 4 skipped
            run = PresentationRun(
                session_id=session_obj.id,
                document_id=slide_doc.id,
                document_filename=slide_doc.original_filename,
                document_version=2,
                total_slides=4,
                slides_manifest=[
                    {"slide_index": 1, "title": "Giới thiệu đề tài", "has_text": True, "text_preview": "Mục tiêu xây dựng website thương mại điện tử.", "image_rel_path": "s1.png"},
                    {"slide_index": 2, "title": "Kiến trúc & Kết quả", "has_text": True, "text_preview": "Kiến trúc Laravel Redis MySQL đạt 180ms.", "image_rel_path": "s2.png"},
                    {"slide_index": 3, "title": None, "has_text": False, "text_preview": "", "image_rel_path": "s3.png"},
                    {"slide_index": 4, "title": "Kết luận", "has_text": True, "text_preview": "Hướng phát triển tương lai.", "image_rel_path": "s4.png"},
                ],
                audio_status="none",
                processing_status="ready_to_record",
            )
            db.add(run)
            db.commit()

            headers_student = {"Authorization": f"Bearer {create_access_token({'sub': str(student.id), 'role': 'student'})}"}
            headers_lecturer = {"Authorization": f"Bearer {create_access_token({'sub': str(lecturer.id), 'role': 'lecturer'})}"}
            headers_outsider = {"Authorization": f"Bearer {create_access_token({'sub': str(outsider.id), 'role': 'student'})}"}

            # 1. Verify timing report works IMMEDIATELY while AI is still processing (e.g. transcribing)
            run.timing_metrics = {
                "total_duration_ms": 60000,
                "total_duration_seconds": 60.0,
                "total_slides": 4,
                "visited_slides_count": 3,
                "total_visits": 3,
                "skipped_slides": [4],
                "revisited_slides": [],
                "visits": [
                    {"visit_index": 1, "slide_index": 1, "start_ms": 0, "end_ms": 20000, "duration_ms": 20000, "duration_seconds": 20.0},
                ],
                "per_slide": [
                    {"slide_index": 1, "total_duration_ms": 20000, "total_duration_seconds": 20.0, "visit_count": 1, "revisit_count": 0, "skipped": False},
                    {"slide_index": 2, "total_duration_ms": 25000, "total_duration_seconds": 25.0, "visit_count": 1, "revisit_count": 0, "skipped": False},
                    {"slide_index": 3, "total_duration_ms": 15000, "total_duration_seconds": 15.0, "visit_count": 1, "revisit_count": 0, "skipped": False},
                    {"slide_index": 4, "total_duration_ms": 0, "total_duration_seconds": 0.0, "visit_count": 0, "revisit_count": 0, "skipped": True},
                ],
            }
            run.processing_status = "transcribing"
            db.commit()

            res_early = client.get(
                f"/api/practice/sessions/{session_obj.id}/presentation/report",
                headers=headers_student,
            )
            assert res_early.status_code == 200
            early_data = res_early.json()
            assert early_data["presentation"]["processing_status"] == "transcribing"
            assert early_data["presentation"]["timing_metrics"]["total_duration_seconds"] == 60.0
            assert early_data["presentation"]["evaluation"] is None
            print("PASS: Timing section is available immediately while AI is still processing.")

            # 2. Mock Whisper + speech metrics + Ollama Structured Outputs and submit full recording
            stt_service.transcribe_audio = lambda audio_path, language="vi", initial_prompt=None: {
                "full_text": (
                    "Kính chào hội đồng, em xin giới thiệu mục tiêu xây dựng website thương mại điện tử. "
                    "Về kiến trúc ba tầng sử dụng Laravel kết hợp bộ nhớ đệm Redis và cơ sở dữ liệu MySQL đạt phản hồi trung bình 180 ms với 150 người dùng đồng thời. "
                    "Trên sơ đồ kiến trúc ở slide ba này em mô tả luồng dữ liệu từ trình duyệt đến máy chủ."
                ),
                "duration": 62.0,
                "segments": [
                    {"start": 1.0, "end": 18.0, "text": "Kính chào hội đồng, em xin giới thiệu mục tiêu xây dựng website thương mại điện tử."},
                    {"start": 21.0, "end": 44.0, "text": "Về kiến trúc ba tầng sử dụng Laravel kết hợp bộ nhớ đệm Redis và cơ sở dữ liệu MySQL đạt phản hồi trung bình 180 ms với 150 người dùng đồng thời."},
                    {"start": 46.5, "end": 60.0, "text": "Trên sơ đồ kiến trúc ở slide ba này em mô tả luồng dữ liệu từ trình duyệt đến máy chủ."},
                ],
            }
            audio_analysis_service.analyze_speech = lambda audio_path, transcript: {
                "speaking_rate_wpm": 136.0,
                "hesitation_pauses_count": 2,
                "fluency_score": 8.2,
            }

            def _mock_ollama(system_prompt, user_prompt, schema, num_predict):
                if "slides" in (schema.get("properties") or {}):
                    return json.dumps(
                        {
                            "slides": [
                                {
                                    "slide_index": 1,
                                    "alignment_status": "aligned",
                                    "comment": "Tại Slide 1 (0:01), em giới thiệu ngắn gọn và bám sát mục tiêu đề tài.",
                                    "suggestion": "Nêu rõ thêm phạm vi đối tượng sử dụng ở câu chốt.",
                                },
                                {
                                    "slide_index": 2,
                                    "alignment_status": "aligned",
                                    "comment": "Tại Slide 2 (0:21), số liệu 180 ms với 150 người dùng khớp chặt với tài liệu đồ án.",
                                    "suggestion": "Giải thích thêm lý do chọn Redis thay vì cache bộ nhớ cục bộ.",
                                },
                                {
                                    "slide_index": 3,
                                    # Intentionally claim "aligned" to verify backend enforces "limited_evidence" on image-only slides!
                                    "alignment_status": "aligned",
                                    "comment": "Tại Slide 3 (0:46), em giải thích luồng dữ liệu tổng quát nhưng slide chỉ có hình ảnh.",
                                    "suggestion": "Bổ sung nhãn ngắn trên sơ đồ để hội đồng dễ theo dõi.",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "overall_score": 8.1,
                        "structure_feedback": "Bố cục mở đầu và trình bày kiến trúc mạch lạc, nhưng Slide 4 kết luận bị bỏ qua.",
                        "transition_feedback": "Chuyển ý từ Slide 1 sang Slide 2 tự nhiên; cần câu nối rõ hơn trước khi giải thích sơ đồ Slide 3.",
                        "results_explanation_feedback": "Đã nêu số liệu thực nghiệm 180 ms / 150 người dùng rõ ràng và có căn cứ từ báo cáo đồ án.",
                        "overall_summary": "Bài thuyết trình có trọng tâm kỹ thuật tốt, cần hoàn thiện phần kết luận ở Slide 4.",
                        "improvements": [
                            "Bổ sung phần tóm tắt kết luận tại Slide 4 thay vì bỏ qua cuối buổi.",
                            "Thêm câu chuyển ý rõ ràng từ phần kiến trúc (Slide 2) sang sơ đồ luồng dữ liệu (Slide 3).",
                            "Ghi chú ngắn gọn các khối chính trên sơ đồ Slide 3 để hỗ trợ người nghe.",
                        ],
                    },
                    ensure_ascii=False,
                )

            presentation_evaluation_service._post_ollama_chat = _mock_ollama

            fake_webm = b"\x1a\x45\xdf\xa3" + b"B" * 2048
            events_payload = json.dumps(
                [
                    {"slide_index": 1, "elapsed_ms": 0},
                    {"slide_index": 2, "elapsed_ms": 20000},
                    {"slide_index": 3, "elapsed_ms": 45000},
                ]
            )
            res_sub = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers_student,
                files={"file": ("pres.webm", io.BytesIO(fake_webm), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "60"},
            )
            assert res_sub.status_code == 200

            # 3. Verify complete evidence-based report for both student & supervising lecturer
            res_rep = client.get(
                f"/api/practice/sessions/{session_obj.id}/presentation/report",
                headers=headers_student,
            )
            assert res_rep.status_code == 200
            rep = res_rep.json()
            assert rep["status"] == "completed"
            pres = rep["presentation"]
            assert pres["processing_status"] == "completed"
            ev = pres["evaluation"]
            assert ev is not None

            # Holistic checks
            hol = ev["holistic"]
            assert 0.0 <= hol["overall_score"] <= 10.0
            assert "Slide 4" in hol["structure_feedback"]
            assert hol["transition_feedback"]
            assert hol["results_explanation_feedback"]
            assert 2 <= len(hol["improvements"]) <= 3

            # Per-slide evidence checks
            by_slide = {s["slide_index"]: s for s in ev["slide_feedback"]}
            assert set(by_slide.keys()) == {1, 2, 3, 4}

            # Slide 2: grounded audio timestamp + thesis report citation
            assert by_slide[2]["audio_start_ms"] == 21000
            assert len(by_slide[2]["thesis_citations"]) >= 1
            assert by_slide[2]["thesis_citations"][0]["document_filename"] == "BaoCao_DoAn.docx"
            assert by_slide[2]["thesis_citations"][0]["page_number"] == 42

            # Slide 3 (image-only): MUST enforce limited_evidence + honest visual evidence note!
            assert by_slide[3]["has_slide_text"] is False
            assert by_slide[3]["alignment_status"] == "limited_evidence"
            assert by_slide[3]["evidence_status"] == "image_only_insufficient_visual_evidence"
            assert by_slide[3]["evidence_note"] == IMAGE_ONLY_EVIDENCE_NOTE
            assert by_slide[3]["audio_start_ms"] == 46500

            # Slide 4 (skipped): marked skipped honestly
            assert by_slide[4]["skipped"] is True
            assert by_slide[4]["alignment_status"] == "skipped"

            # 4. Access control: supervising lecturer allowed (200), outsider blocked (403)
            assert client.get(
                f"/api/practice/sessions/{session_obj.id}/presentation/report",
                headers=headers_lecturer,
            ).status_code == 200
            assert client.get(
                f"/api/practice/sessions/{session_obj.id}/presentation/report",
                headers=headers_outsider,
            ).status_code == 403
            print("PASS: Complete evidence-based Mode B report verified (Timing, Slide+Thesis citations, Image-only honesty, Holistic, RBAC).")
    finally:
        settings.STORAGE_DIR = orig_storage
        stt_service.transcribe_audio = orig_transcribe
        audio_analysis_service.analyze_speech = orig_analyze
        embedding_service.embed_batch = orig_embed
        presentation_evaluation_service._post_ollama_chat = orig_ollama
        ppp_mod.SessionLocal = orig_session_local
        db.close()


if __name__ == "__main__":
    test_mode_b_evidence_based_report_end_to_end()
    print("\nALL PHASE 12.4 ACCEPTANCE TESTS PASSED!")

