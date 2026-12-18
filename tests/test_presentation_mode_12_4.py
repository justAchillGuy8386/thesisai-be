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

from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models.document import Document
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.session import PracticeSession
from app.models.slide_event import PresentationSlideEvent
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

# Bound dynamically per test by tests/conftest.py (and in __main__ for direct runs)
test_engine = None
TestingSessionLocal = None
client = None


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

            # Reset to ready_to_record before testing fresh submit (B2 blocks submitting while transcribing)
            run.processing_status = "ready_to_record"
            db.commit()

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


def _make_valid_slide_batch_json():
    return json.dumps(
        {
            "slides": [
                {
                    "slide_index": 1,
                    "alignment_status": "aligned",
                    "comment": "Tại Slide 1 (0:01), sinh viên trình bày rõ mục tiêu hệ thống.",
                    "suggestion": "Nhấn mạnh thêm đóng góp chính trước khi chuyển slide.",
                },
                {
                    "slide_index": 2,
                    "alignment_status": "partial",
                    "comment": "Tại Slide 2 (0:20), sinh viên nêu kiến trúc nhưng lướt qua số liệu đánh giá.",
                    "suggestion": "Nêu rõ chỉ số độ trễ và số người dùng kiểm thử.",
                },
            ]
        },
        ensure_ascii=False,
    )


def _make_valid_holistic_json(score=6.5):
    return json.dumps(
        {
            "overall_score": score,
            "structure_feedback": "Bố cục đi đúng trình tự từ mục tiêu sang kiến trúc.",
            "transition_feedback": "Chuyển ý giữa Slide 1 và Slide 2 rõ ràng.",
            "results_explanation_feedback": "Cần bổ sung thêm số liệu kiểm thử định lượng ở Slide 2.",
            "overall_summary": "Bài thuyết trình đạt mức trung bình khá, rõ ý chính.",
            "improvements": [
                "Trình bày thêm số liệu thực nghiệm tại Slide 2.",
                "Tóm tắt ngắn gọn thông điệp chốt trước khi kết thúc.",
            ],
        },
        ensure_ascii=False,
    )


def test_mode_b_b1_rejects_malformed_llm_outputs_without_fake_scores():
    """
    B1 (P0): Verify truncated JSON, empty objects, missing/wrong-type/out-of-range scores,
    missing/duplicate/extra slide IDs all raise ValueError instead of fabricating 6.5 / 'aligned',
    while a genuine AI score of 6.5 is preserved accurately.
    """
    db = TestingSessionLocal()
    orig_embed = embedding_service.embed_batch
    orig_ollama = presentation_evaluation_service._post_ollama_chat
    embedding_service.embed_batch = lambda texts, batch_size=16: [
        embedding_service._fallback_embedding(t) for t in texts
    ]

    try:
        student = User(
            email="b1_unit_student@student.edu.vn",
            name="B1 Unit Student",
            role="student",
            password_hash=hash_password("password123"),
            is_active=True,
        )
        db.add(student)
        db.commit()
        db.refresh(student)

        project = ThesisProject(
            student_id=student.id,
            title="Hệ thống Phân tích Dữ liệu Học tập",
            topic="Khoa học máy tính",
            status="IN_PROGRESS",
        )
        db.add(project)
        db.commit()
        db.refresh(project)

        session_obj = PracticeSession(
            project_id=project.id,
            mode="full_presentation",
            status="in_progress",
            knowledge_profile_version=1,
        )
        db.add(session_obj)
        db.commit()
        db.refresh(session_obj)

        run = PresentationRun(
            session_id=session_obj.id,
            document_filename="B1_Unit.pptx",
            document_version=1,
            total_slides=2,
            slides_manifest=[
                {"slide_index": 1, "title": "Mục tiêu", "has_text": True, "text_preview": "Xây dựng hệ thống phân tích học tập.", "image_rel_path": "s1.png"},
                {"slide_index": 2, "title": "Kiến trúc", "has_text": True, "text_preview": "FastAPI, PostgreSQL và mô hình dự báo.", "image_rel_path": "s2.png"},
            ],
            audio_status="active",
            processing_status="evaluating",
            transcript="Em xin giới thiệu mục tiêu xây dựng hệ thống phân tích dữ liệu học tập. Ở slide hai là kiến trúc FastAPI kết hợp PostgreSQL.",
            timing_metrics={
                "total_duration_ms": 40000,
                "total_duration_seconds": 40.0,
                "total_slides": 2,
                "visited_slides_count": 2,
                "total_visits": 2,
                "skipped_slides": [],
                "revisited_slides": [],
                "visits": [],
                "per_slide": [],
            },
            slide_transcripts=[
                {
                    "slide_index": 1,
                    "skipped": False,
                    "total_duration_seconds": 20.0,
                    "visit_count": 1,
                    "word_count": 14,
                    "full_text": "Em xin giới thiệu mục tiêu xây dựng hệ thống phân tích dữ liệu học tập.",
                    "visits": [{"visit_index": 1, "start_ms": 1000, "end_ms": 18000, "text": "Em xin giới thiệu mục tiêu xây dựng hệ thống phân tích dữ liệu học tập."}],
                },
                {
                    "slide_index": 2,
                    "skipped": False,
                    "total_duration_seconds": 20.0,
                    "visit_count": 1,
                    "word_count": 12,
                    "full_text": "Ở slide hai là kiến trúc FastAPI kết hợp PostgreSQL cho xử lý dữ liệu.",
                    "visits": [{"visit_index": 2, "start_ms": 20000, "end_ms": 38000, "text": "Ở slide hai là kiến trúc FastAPI kết hợp PostgreSQL cho xử lý dữ liệu."}],
                },
            ],
            speech_metrics={"speaking_rate_wpm": 125.0, "hesitation_pauses_count": 1},
        )
        db.add(run)
        db.commit()
        db.refresh(run)

        def _make_mock(slide_raw: str, holistic_raw: str):
            def _mock(system_prompt, user_prompt, schema, num_predict):
                if "slides" in (schema.get("properties") or {}):
                    return slide_raw
                return holistic_raw
            return _mock

        valid_slides = _make_valid_slide_batch_json()
        valid_holistic_65 = _make_valid_holistic_json(score=6.5)

        malformed_cases = [
            ("truncated_slide_json", '{"slides":', '{"overall_score":'),
            ("empty_slide_object", "{}", valid_holistic_65),
            (
                "missing_slide_id",
                json.dumps(
                    {
                        "slides": [
                            {
                                "slide_index": 1,
                                "alignment_status": "aligned",
                                "comment": "Slide 1 ổn.",
                                "suggestion": "Thêm ví dụ.",
                            }
                        ]
                    }
                ),
                valid_holistic_65,
            ),
            (
                "duplicate_slide_id",
                json.dumps(
                    {
                        "slides": [
                            {
                                "slide_index": 1,
                                "alignment_status": "aligned",
                                "comment": "Slide 1 lần 1.",
                                "suggestion": "Thêm ví dụ.",
                            },
                            {
                                "slide_index": 1,
                                "alignment_status": "partial",
                                "comment": "Slide 1 bị trùng.",
                                "suggestion": "Thêm số liệu.",
                            },
                        ]
                    }
                ),
                valid_holistic_65,
            ),
            (
                "extra_slide_id",
                json.dumps(
                    {
                        "slides": [
                            {
                                "slide_index": 1,
                                "alignment_status": "aligned",
                                "comment": "Slide 1 ổn.",
                                "suggestion": "Thêm ví dụ.",
                            },
                            {
                                "slide_index": 2,
                                "alignment_status": "partial",
                                "comment": "Slide 2 ổn.",
                                "suggestion": "Thêm số liệu.",
                            },
                            {
                                "slide_index": 99,
                                "alignment_status": "aligned",
                                "comment": "Slide thừa.",
                                "suggestion": "Bỏ đi.",
                            },
                        ]
                    }
                ),
                valid_holistic_65,
            ),
            ("truncated_holistic_json", valid_slides, '{"overall_score":'),
            ("empty_holistic_object", valid_slides, "{}"),
            (
                "missing_overall_score",
                valid_slides,
                json.dumps(
                    {
                        "structure_feedback": "Tốt",
                        "transition_feedback": "Tốt",
                        "results_explanation_feedback": "Tốt",
                        "overall_summary": "Tốt",
                        "improvements": ["Cải thiện 1", "Cải thiện 2"],
                    }
                ),
            ),
            ("string_overall_score", valid_slides, _make_valid_holistic_json(score="6.5")),
            ("non_numeric_overall_score", valid_slides, _make_valid_holistic_json(score="khá")),
            ("bool_overall_score", valid_slides, _make_valid_holistic_json(score=True)),
            ("null_overall_score", valid_slides, _make_valid_holistic_json(score=None)),
            ("negative_overall_score", valid_slides, _make_valid_holistic_json(score=-0.5)),
            ("above_ten_overall_score", valid_slides, _make_valid_holistic_json(score=10.5)),
            (
                "too_few_improvements",
                valid_slides,
                json.dumps(
                    {
                        "overall_score": 7.0,
                        "structure_feedback": "Tốt",
                        "transition_feedback": "Tốt",
                        "results_explanation_feedback": "Tốt",
                        "overall_summary": "Tốt",
                        "improvements": ["Chỉ có 1 ý"],
                    }
                ),
            ),
        ]

        for case_name, slide_raw, holistic_raw in malformed_cases:
            presentation_evaluation_service._post_ollama_chat = _make_mock(slide_raw, holistic_raw)
            raised_value_error = False
            try:
                presentation_evaluation_service.evaluate_presentation(
                    db=db,
                    session_id=session_obj.id,
                    project_id=project.id,
                    run=run,
                )
            except ValueError as err:
                assert str(err).strip(), f"Empty error message for case {case_name}"
                raised_value_error = True
            assert raised_value_error, f"Expected ValueError for malformed case: {case_name}"

        # Legitimate AI score of 6.5 MUST be preserved accurately
        presentation_evaluation_service._post_ollama_chat = _make_mock(
            valid_slides, valid_holistic_65
        )
        ok_result = presentation_evaluation_service.evaluate_presentation(
            db=db,
            session_id=session_obj.id,
            project_id=project.id,
            run=run,
        )
        assert ok_result["holistic"]["overall_score"] == 6.5
        by_slide = {s["slide_index"]: s for s in ok_result["slide_feedback"]}
        assert by_slide[1]["alignment_status"] == "aligned"
        assert by_slide[2]["alignment_status"] == "partial"
        print("PASS: B1 strict validation rejected all 15 malformed cases and preserved genuine 6.5 score.")
    finally:
        embedding_service.embed_batch = orig_embed
        presentation_evaluation_service._post_ollama_chat = orig_ollama
        db.close()


def test_mode_b_b1_pipeline_marks_failed_preserves_transcript_and_retries_without_whisper():
    """
    B1 (P0) end-to-end: When Ollama returns truncated JSON during Mode B evaluation,
    pipeline marks processing_status='failed' (no fake 6.5 score, no fake completed session),
    preserves timing + saved transcript, and retrying after AI recovers completes WITHOUT
    invoking Whisper a second time.
    """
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
        with tempfile.TemporaryDirectory(prefix="thesisai_b1_retry_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir

            student = User(
                email="b1_e2e_student@student.edu.vn",
                name="B1 E2E Student",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            db.add(student)
            db.commit()
            db.refresh(student)

            project = ThesisProject(
                student_id=student.id,
                title="Đồ án Kiểm chứng B1 Mode B",
                topic="Kỹ thuật phần mềm",
                status="IN_PROGRESS",
            )
            db.add(project)
            db.commit()
            db.refresh(project)

            session_obj = PracticeSession(
                project_id=project.id,
                mode="full_presentation",
                status="in_progress",
                knowledge_profile_version=1,
            )
            db.add(session_obj)
            db.commit()
            db.refresh(session_obj)

            run = PresentationRun(
                session_id=session_obj.id,
                document_filename="B1_Slide.pptx",
                document_version=1,
                total_slides=2,
                slides_manifest=[
                    {"slide_index": 1, "title": "Mục tiêu", "has_text": True, "text_preview": "Giới thiệu mục tiêu đề tài.", "image_rel_path": "s1.png"},
                    {"slide_index": 2, "title": "Kiến trúc", "has_text": True, "text_preview": "Kiến trúc hệ thống và kết quả.", "image_rel_path": "s2.png"},
                ],
                audio_status="none",
                processing_status="ready_to_record",
            )
            db.add(run)
            db.commit()

            headers_student = {
                "Authorization": f"Bearer {create_access_token({'sub': str(student.id), 'role': 'student'})}"
            }

            whisper_calls = {"count": 0}

            def _mock_stt(audio_path, language="vi", initial_prompt=None):
                whisper_calls["count"] += 1
                return {
                    "full_text": (
                        "Em xin trình bày mục tiêu xây dựng hệ thống hỗ trợ sinh viên bảo vệ đồ án tốt nghiệp. "
                        "Ở slide hai em giới thiệu kiến trúc FastAPI kết hợp PostgreSQL và mô hình cục bộ."
                    ),
                    "duration": 42.0,
                    "segments": [
                        {"start": 1.0, "end": 18.0, "text": "Em xin trình bày mục tiêu xây dựng hệ thống hỗ trợ sinh viên bảo vệ đồ án tốt nghiệp."},
                        {"start": 20.5, "end": 40.0, "text": "Ở slide hai em giới thiệu kiến trúc FastAPI kết hợp PostgreSQL và mô hình cục bộ."},
                    ],
                }

            stt_service.transcribe_audio = _mock_stt
            audio_analysis_service.analyze_speech = lambda audio_path, transcript: {
                "speaking_rate_wpm": 130.0,
                "hesitation_pauses_count": 1,
                "fluency_score": 8.0,
            }

            # Step 1: Ollama returns truncated JSON -> MUST fail cleanly with NO fake score
            presentation_evaluation_service._post_ollama_chat = (
                lambda system_prompt, user_prompt, schema, num_predict: '{"slides":'
            )

            fake_webm = b"\x1a\x45\xdf\xa3" + b"C" * 2048
            events_payload = json.dumps(
                [
                    {"slide_index": 1, "elapsed_ms": 0},
                    {"slide_index": 2, "elapsed_ms": 20000},
                ]
            )
            res_sub = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers_student,
                files={"file": ("pres_b1.webm", io.BytesIO(fake_webm), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "42"},
            )
            assert res_sub.status_code == 200
            assert whisper_calls["count"] == 1

            res_failed = client.get(
                f"/api/practice/sessions/{session_obj.id}/presentation/report",
                headers=headers_student,
            )
            assert res_failed.status_code == 200
            failed_rep = res_failed.json()
            assert failed_rep["status"] == "in_progress"
            failed_pres = failed_rep["presentation"]
            assert failed_pres["processing_status"] == "failed"
            assert failed_pres["evaluation"] is None
            assert failed_pres["error_message"]
            assert failed_pres["transcript"]
            assert failed_pres["timing_metrics"]["total_duration_seconds"] == 42.0

            # Step 2: Ollama recovers and returns a genuine 6.5 score -> retry skips Whisper!
            def _mock_ollama_ok(system_prompt, user_prompt, schema, num_predict):
                if "slides" in (schema.get("properties") or {}):
                    return _make_valid_slide_batch_json()
                return _make_valid_holistic_json(score=6.5)

            presentation_evaluation_service._post_ollama_chat = _mock_ollama_ok

            res_retry = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/retry",
                headers=headers_student,
            )
            assert res_retry.status_code == 200
            assert res_retry.json()["reused_saved_transcript"] is True
            assert whisper_calls["count"] == 1  # Whisper MUST NOT run again!

            res_ok = client.get(
                f"/api/practice/sessions/{session_obj.id}/presentation/report",
                headers=headers_student,
            )
            assert res_ok.status_code == 200
            ok_rep = res_ok.json()
            assert ok_rep["status"] == "completed"
            assert ok_rep["presentation"]["processing_status"] == "completed"
            assert ok_rep["presentation"]["evaluation"]["holistic"]["overall_score"] == 6.5
            print("PASS: B1 pipeline failed honestly on truncated JSON and retried cleanly without re-running Whisper.")
    finally:
        settings.STORAGE_DIR = orig_storage
        stt_service.transcribe_audio = orig_transcribe
        audio_analysis_service.analyze_speech = orig_analyze
        embedding_service.embed_batch = orig_embed
        presentation_evaluation_service._post_ollama_chat = orig_ollama
        ppp_mod.SessionLocal = orig_session_local
        db.close()


def test_mode_b_b2_blocks_concurrent_submit_and_retry():
    """
    B2 (P1): Verify overlapping submit/retry while a run is queued/transcribing/evaluating
    returns HTTP 409 without deleting active audio A or spawning duplicate workers;
    two simultaneous submits on an idle session result in exactly one 200 and one 409;
    and normal re-submit / retry still succeed once completed or failed.
    """
    import contextlib
    import threading
    from pathlib import Path
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import NullPool
    from app.db.session import Base
    from tests.conftest import bind_test_database

    orig_storage = settings.STORAGE_DIR
    orig_transcribe = stt_service.transcribe_audio
    orig_analyze = audio_analysis_service.analyze_speech
    orig_embed = embedding_service.embed_batch
    orig_ollama = presentation_evaluation_service._post_ollama_chat
    orig_process = presentation_processing_pipeline.process_presentation

    embedding_service.embed_batch = lambda texts, batch_size=16: [
        embedding_service._fallback_embedding(t) for t in texts
    ]
    audio_analysis_service.analyze_speech = lambda audio_path, transcript: {
        "speaking_rate_wpm": 128.0,
        "hesitation_pauses_count": 1,
        "fluency_score": 8.0,
    }

    def _mock_ollama_ok(system_prompt, user_prompt, schema, num_predict):
        if "slides" in (schema.get("properties") or {}):
            return _make_valid_slide_batch_json()
        return _make_valid_holistic_json(score=7.5)

    presentation_evaluation_service._post_ollama_chat = _mock_ollama_ok

    try:
        with contextlib.ExitStack() as stack:
            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="thesisai_b2_test_"))
            # Use a file-backed SQLite DB with NullPool so concurrent racing threads each get
            # their own real DB connection (unlike StaticPool's single shared in-memory handle).
            b2_db_path = Path(tmp_dir) / "b2_concurrency.db"
            b2_engine = create_engine(
                f"sqlite:///{b2_db_path.as_posix()}",
                connect_args={"check_same_thread": False, "timeout": 30},
                poolclass=NullPool,
            )
            stack.callback(b2_engine.dispose)
            Base.metadata.create_all(bind=b2_engine)
            B2SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=b2_engine)
            stack.enter_context(bind_test_database(B2SessionLocal))
            db = B2SessionLocal()
            stack.callback(db.close)
            settings.STORAGE_DIR = tmp_dir

            student = User(
                email="b2_student@student.edu.vn",
                name="B2 Concurrency Student",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            db.add(student)
            db.commit()
            db.refresh(student)

            project = ThesisProject(
                student_id=student.id,
                title="Đồ án Kiểm chứng B2 Mode B",
                topic="Kỹ thuật phần mềm",
                status="IN_PROGRESS",
            )
            db.add(project)
            db.commit()
            db.refresh(project)

            session_obj = PracticeSession(
                project_id=project.id,
                mode="full_presentation",
                status="in_progress",
                knowledge_profile_version=1,
            )
            db.add(session_obj)
            db.commit()
            db.refresh(session_obj)

            session_dir = Path(tmp_dir) / "audio_recordings" / f"session_{session_obj.id}"
            session_dir.mkdir(parents=True, exist_ok=True)
            audio_a_path = session_dir / "presentation_initial_a.webm"
            audio_a_bytes = b"\x1a\x45\xdf\xa3" + b"A" * 2048
            audio_a_path.write_bytes(audio_a_bytes)

            run = PresentationRun(
                session_id=session_obj.id,
                document_filename="B2_Deck.pptx",
                document_version=1,
                total_slides=2,
                slides_manifest=[
                    {"slide_index": 1, "title": "Mở đầu", "has_text": True, "text_preview": "Giới thiệu.", "image_rel_path": "s1.png"},
                    {"slide_index": 2, "title": "Kiến trúc", "has_text": True, "text_preview": "Kiến trúc.", "image_rel_path": "s2.png"},
                ],
                audio_path=str(audio_a_path),
                audio_mime_type="audio/webm",
                audio_status="active",
                duration_seconds=35.0,
                processing_status="queued",
            )
            db.add(run)
            db.add_all(
                [
                    PresentationSlideEvent(
                        session_id=session_obj.id,
                        slide_index=1,
                        event_type="slide_change",
                        elapsed_ms=0,
                    ),
                    PresentationSlideEvent(
                        session_id=session_obj.id,
                        slide_index=2,
                        event_type="slide_change",
                        elapsed_ms=18000,
                    ),
                ]
            )
            db.commit()

            headers = {
                "Authorization": f"Bearer {create_access_token({'sub': str(student.id), 'role': 'student'})}"
            }
            events_payload = json.dumps(
                [
                    {"slide_index": 1, "elapsed_ms": 0},
                    {"slide_index": 2, "elapsed_ms": 18000},
                ]
            )
            fake_b = b"\x1a\x45\xdf\xa3" + b"B" * 2048

            # Part 1: Hold worker A mid-STT -> submit B and retry MUST get 409, audio A stays intact
            stt_entered = threading.Event()
            release_stt = threading.Event()
            stt_calls = {"count": 0}

            def _gated_stt(audio_path, language="vi", initial_prompt=None):
                stt_calls["count"] += 1
                stt_entered.set()
                release_stt.wait(timeout=5.0)
                return {
                    "full_text": (
                        "Em xin trình bày mục tiêu xây dựng hệ thống kiểm thử đồng thời. "
                        "Slide hai mô tả kiến trúc xử lý tuần tự cho thuyết trình."
                    ),
                    "duration": 36.0,
                    "segments": [
                        {"start": 1.0, "end": 16.0, "text": "Em xin trình bày mục tiêu xây dựng hệ thống kiểm thử đồng thời."},
                        {"start": 19.0, "end": 34.0, "text": "Slide hai mô tả kiến trúc xử lý tuần tự cho thuyết trình."},
                    ],
                }

            stt_service.transcribe_audio = _gated_stt

            worker_thread = threading.Thread(
                target=presentation_processing_pipeline.process_presentation,
                args=(session_obj.id,),
                daemon=True,
            )
            worker_thread.start()
            assert stt_entered.wait(timeout=5.0), "Worker A did not enter STT stage"

            # Verify submit B is rejected with 409 while worker A is transcribing
            res_sub_b = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers,
                files={"file": ("b.webm", io.BytesIO(fake_b), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "35"},
            )
            assert res_sub_b.status_code == 409, f"Expected 409, got {res_sub_b.status_code}: {res_sub_b.text}"

            # Verify retry is also rejected with 409 while worker A is running
            res_retry_busy = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/retry",
                headers=headers,
            )
            assert res_retry_busy.status_code == 409

            # Verify audio A is untouched and no orphan temp file B remains
            assert audio_a_path.exists() and audio_a_path.read_bytes() == audio_a_bytes
            assert [p.name for p in session_dir.iterdir()] == [audio_a_path.name]

            release_stt.set()
            worker_thread.join(timeout=5.0)
            assert not worker_thread.is_alive()
            assert stt_calls["count"] == 1

            db.expire_all()
            run_done = db.query(PresentationRun).filter(PresentationRun.session_id == session_obj.id).first()
            assert run_done.processing_status == "completed"
            assert run_done.audio_path == str(audio_a_path)

            # Part 2: Two simultaneous submits on an idle session -> exactly one 200 and one 409
            enqueued = {"count": 0}

            def _noop_worker(sid, db_session=None, force_retranscribe=False):
                enqueued["count"] += 1

            presentation_processing_pipeline.process_presentation = _noop_worker

            barrier = threading.Barrier(2)
            race_statuses = []

            def _send_submit(tag_byte: bytes):
                payload = b"\x1a\x45\xdf\xa3" + tag_byte * 2048
                with TestClient(app) as thread_client:
                    barrier.wait(timeout=5.0)
                    resp = thread_client.post(
                        f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                        headers=headers,
                        files={"file": ("race.webm", io.BytesIO(payload), "audio/webm")},
                        data={"events_json": events_payload, "duration_seconds": "40"},
                    )
                    race_statuses.append(resp.status_code)

            t1 = threading.Thread(target=_send_submit, args=(b"X",))
            t2 = threading.Thread(target=_send_submit, args=(b"Y",))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            assert sorted(race_statuses) == [200, 409], f"Expected [200, 409], got {race_statuses}"
            assert enqueued["count"] == 1
            # Rejected upload's temp file must be cleaned up (only the winning file remains)
            remaining_files = list(session_dir.iterdir())
            assert len(remaining_files) == 1

            # Part 3: After failed or completed, retry and re-submit STILL work normally
            presentation_processing_pipeline.process_presentation = orig_process
            stt_service.transcribe_audio = lambda audio_path, language="vi", initial_prompt=None: {
                "full_text": (
                    "Em trình bày lại mục tiêu và kiến trúc hệ thống sau khi hoàn tất. "
                    "Kết quả thử nghiệm đạt độ tin cậy cao trên tập dữ liệu thật."
                ),
                "duration": 38.0,
                "segments": [
                    {"start": 1.0, "end": 17.0, "text": "Em trình bày lại mục tiêu và kiến trúc hệ thống sau khi hoàn tất."},
                    {"start": 19.0, "end": 36.0, "text": "Kết quả thử nghiệm đạt độ tin cậy cao trên tập dữ liệu thật."},
                ],
            }

            db.expire_all()
            run_failed = db.query(PresentationRun).filter(PresentationRun.session_id == session_obj.id).first()
            run_failed.processing_status = "failed"
            db.commit()

            res_retry_ok = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/retry",
                headers=headers,
            )
            assert res_retry_ok.status_code == 200

            db.expire_all()
            run_after_retry = db.query(PresentationRun).filter(PresentationRun.session_id == session_obj.id).first()
            assert run_after_retry.processing_status == "completed"

            # Re-submit after completed MUST also succeed
            res_resubmit_ok = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers,
                files={"file": ("resubmit.webm", io.BytesIO(fake_b), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "40"},
            )
            assert res_resubmit_ok.status_code == 200
            print("PASS: B2 blocked concurrent submit/retry with 409, protected active audio, and allowed actions after completion/failure.")
    finally:
        settings.STORAGE_DIR = orig_storage
        stt_service.transcribe_audio = orig_transcribe
        audio_analysis_service.analyze_speech = orig_analyze
        embedding_service.embed_batch = orig_embed
        presentation_evaluation_service._post_ollama_chat = orig_ollama
        presentation_processing_pipeline.process_presentation = orig_process


def test_mode_b_b3_holistic_prompt_samples_long_decks_including_end_slides():
    """
    B3 (P1): Verify actual holistic user_prompt keeps 1 and 25 slides unchanged,
    and for 26 and 35 slides selects exactly 25 distinct ordered slides including
    both Slide 1 and the final slide (experiments/conclusions).
    """
    import re

    orig_ollama = presentation_evaluation_service._post_ollama_chat
    captured = {}

    def _capture_holistic(system_prompt, user_prompt, schema, num_predict):
        captured["user_prompt"] = user_prompt
        return _make_valid_holistic_json(score=7.8)

    presentation_evaluation_service._post_ollama_chat = _capture_holistic
    try:
        for total_slides in (1, 25, 26, 35):
            slide_feedback = [
                {
                    "slide_index": idx,
                    "duration_seconds": 15.0,
                    "audio_start_ms": (idx - 1) * 15000,
                    "alignment_status": "aligned",
                    "comment": f"Nhận xét nội dung của Slide {idx}.",
                }
                for idx in range(1, total_slides + 1)
            ]
            timing = {
                "total_duration_seconds": total_slides * 15.0,
                "total_slides": total_slides,
                "visited_slides_count": total_slides,
                "skipped_slides": [],
                "revisited_slides": [],
            }
            captured.clear()
            result = presentation_evaluation_service._call_ollama_holistic(
                project_title="Đồ án Kiểm thử B3",
                timing=timing,
                speech_metrics={"speaking_rate_wpm": 130.0, "hesitation_pauses_count": 2},
                slide_feedback=slide_feedback,
                slide_transcripts=[],
            )
            assert result["overall_score"] == 7.8

            prompt_text = captured["user_prompt"]
            found_indices = [int(m) for m in re.findall(r"^- Slide (\d+)\b", prompt_text, flags=re.MULTILINE)]

            if total_slides <= 25:
                assert found_indices == list(range(1, total_slides + 1)), (
                    f"Expected all {total_slides} slides, got {found_indices}"
                )
            else:
                assert len(found_indices) == 25, f"Expected 25 sampled slides, got {len(found_indices)}"
                assert len(set(found_indices)) == 25, f"Duplicate slide indices in sample: {found_indices}"
                assert found_indices == sorted(found_indices), f"Unsorted slide indices: {found_indices}"
                assert found_indices[0] == 1, f"Missing first slide: {found_indices}"
                assert found_indices[-1] == total_slides, f"Missing last slide {total_slides}: {found_indices}"
                if total_slides == 35:
                    assert any(26 <= i <= 30 for i in found_indices), "Missing experiment slides (26-30)"
                    assert any(31 <= i <= 35 for i in found_indices), "Missing conclusion slides (31-35)"

        print("PASS: B3 holistic prompt accurately sampled 1, 25, 26, and 35 slide decks including start & end slides.")
    finally:
        presentation_evaluation_service._post_ollama_chat = orig_ollama


if __name__ == "__main__":
    from tests.conftest import run_standalone_tests

    run_standalone_tests(
        sys.modules[__name__],
        [
            test_mode_b_evidence_based_report_end_to_end,
            test_mode_b_b1_rejects_malformed_llm_outputs_without_fake_scores,
            test_mode_b_b1_pipeline_marks_failed_preserves_transcript_and_retries_without_whisper,
            test_mode_b_b2_blocks_concurrent_submit_and_retry,
            test_mode_b_b3_holistic_prompt_samples_long_decks_including_end_slides,
        ],
    )
    print("\nALL PHASE 12.4 + B1 + B2 + B3 ACCEPTANCE TESTS PASSED!")

