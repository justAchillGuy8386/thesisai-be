"""
Integration & Acceptance Tests for Phase 12.2:
Continuous Mode B Audio Recording, Slide Transition Events, and Revisit Timing Metrics.

Acceptance criteria verified:
1. Slide 1 (0-20s) -> Slide 2 (20-50s) -> Slide 1 (50-60s) with total duration 60s:
   - Slide 1 total = 30.0s (2 visits, 1 revisit)
   - Slide 2 total = 30.0s (1 visit, 0 revisits)
   - All 3 chronological visits preserved in exact order
   - Unvisited slides flagged as skipped
2. POST /api/practice/sessions/{id}/presentation/submit saves audio + presentation_slide_events + timing_metrics.
3. GET /api/practice/sessions/{id}/presentation/audio serves audio to owner & blocks other students (403).
4. Rejects out-of-range slide_index (400) and oversized audio payload (413).
5. POST /api/practice/sessions/{id}/purge-all-audio removes audio file while preserving timing_metrics.
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.session import PracticeSession
from app.models.slide_event import PresentationSlideEvent
from app.models.user import User
from app.services.presentation_timing_service import compute_slide_timing
from app.services.presentation_processing_pipeline import presentation_processing_pipeline

# Bound dynamically per test by tests/conftest.py (and in __main__ for direct runs)
test_engine = None
TestingSessionLocal = None
client = None


def test_compute_slide_timing_exact_revisit_scenario():
    events = [
        {"slide_index": 1, "elapsed_ms": 0},
        {"slide_index": 2, "elapsed_ms": 20000},
        {"slide_index": 1, "elapsed_ms": 50000},
    ]
    result = compute_slide_timing(events=events, total_slides=4, total_duration_ms=60000)

    assert result["total_duration_seconds"] == 60.0
    assert result["total_visits"] == 3
    assert result["visited_slides_count"] == 2
    assert result["skipped_slides"] == [3, 4]
    assert result["revisited_slides"] == [1]

    # Exact 3 visits preserved
    visits = result["visits"]
    assert [(v["slide_index"], v["start_ms"], v["end_ms"], v["duration_seconds"]) for v in visits] == [
        (1, 0, 20000, 20.0),
        (2, 20000, 50000, 30.0),
        (1, 50000, 60000, 10.0),
    ]

    # Exact per-slide totals: Slide 1 = 30s, Slide 2 = 30s
    by_slide = {item["slide_index"]: item for item in result["per_slide"]}
    assert by_slide[1]["total_duration_seconds"] == 30.0
    assert by_slide[1]["visit_count"] == 2
    assert by_slide[1]["revisit_count"] == 1
    assert by_slide[1]["skipped"] is False

    assert by_slide[2]["total_duration_seconds"] == 30.0
    assert by_slide[2]["visit_count"] == 1
    assert by_slide[2]["revisit_count"] == 0
    assert by_slide[2]["skipped"] is False

    assert by_slide[3]["skipped"] is True and by_slide[3]["total_duration_seconds"] == 0.0
    assert by_slide[4]["skipped"] is True and by_slide[4]["total_duration_seconds"] == 0.0
    print("PASS: test_compute_slide_timing_exact_revisit_scenario")


def test_mode_b_submit_audio_events_and_purge():
    db = TestingSessionLocal()
    orig_storage = settings.STORAGE_DIR
    orig_max_mb = settings.MAX_PRESENTATION_AUDIO_SIZE_MB
    orig_bg = presentation_processing_pipeline.process_presentation
    presentation_processing_pipeline.process_presentation = lambda *args, **kwargs: None

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_12_2_test_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir

            owner = User(
                email="rec_owner@student.edu.vn",
                name="Sinh Viên Ghi Âm",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            other = User(
                email="rec_other@student.edu.vn",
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
                title="Đồ án Kiểm thử 12.2",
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
                document_filename="Demo_3Slides.pptx",
                document_version=1,
                total_slides=3,
                slides_manifest=[
                    {"slide_index": 1, "title": "Intro", "has_text": True, "image_rel_path": "s1.png"},
                    {"slide_index": 2, "title": "Method", "has_text": True, "image_rel_path": "s2.png"},
                    {"slide_index": 3, "title": "Diagram", "has_text": False, "image_rel_path": "s3.png"},
                ],
                audio_status="none",
                processing_status="ready_to_record",
            )
            db.add(run)
            db.commit()

            headers_owner = {"Authorization": f"Bearer {create_access_token({'sub': str(owner.id), 'role': 'student'})}"}
            headers_other = {"Authorization": f"Bearer {create_access_token({'sub': str(other.id), 'role': 'student'})}"}

            fake_webm = b"\x1a\x45\xdf\xa3" + b"0" * 2048
            events_payload = json.dumps(
                [
                    {"slide_index": 1, "elapsed_ms": 0},
                    {"slide_index": 2, "elapsed_ms": 20000},
                    {"slide_index": 1, "elapsed_ms": 50000},
                ]
            )

            # 1. Reject cross-student upload (403)
            res_403 = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers_other,
                files={"file": ("deck.webm", io.BytesIO(fake_webm), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "60"},
            )
            assert res_403.status_code == 403

            # 2. Reject out-of-range slide index (400)
            res_bad_slide = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers_owner,
                files={"file": ("deck.webm", io.BytesIO(fake_webm), "audio/webm")},
                data={"events_json": json.dumps([{"slide_index": 9, "elapsed_ms": 0}]), "duration_seconds": "10"},
            )
            assert res_bad_slide.status_code == 400

            # 3. Reject oversized audio (413)
            settings.MAX_PRESENTATION_AUDIO_SIZE_MB = 1
            oversized = b"x" * (1024 * 1024 + 512)
            res_413 = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers_owner,
                files={"file": ("huge.webm", io.BytesIO(oversized), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "60"},
            )
            assert res_413.status_code == 413
            settings.MAX_PRESENTATION_AUDIO_SIZE_MB = orig_max_mb

            # 4. Valid submission: slide 1 (0-20s), slide 2 (20-50s), slide 1 (50-60s)
            res_ok = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers_owner,
                files={"file": ("deck.webm", io.BytesIO(fake_webm), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "60"},
            )
            assert res_ok.status_code == 200, f"Expected 200, got {res_ok.status_code}: {res_ok.text}"
            body = res_ok.json()
            assert body["events_saved"] == 3
            assert body["audio_status"] == "active"
            assert body["processing_status"] == "queued"

            tm = body["timing_metrics"]
            assert tm["total_duration_seconds"] == 60.0
            assert len(tm["visits"]) == 3
            per_slide = {item["slide_index"]: item for item in tm["per_slide"]}
            assert per_slide[1]["total_duration_seconds"] == 30.0
            assert per_slide[2]["total_duration_seconds"] == 30.0
            assert per_slide[3]["skipped"] is True

            # Verify DB persisted all 3 events
            db_events = (
                db.query(PresentationSlideEvent)
                .filter(PresentationSlideEvent.session_id == session_obj.id)
                .order_by(PresentationSlideEvent.elapsed_ms.asc())
                .all()
            )
            assert [(e.slide_index, e.elapsed_ms) for e in db_events] == [(1, 0), (2, 20000), (1, 50000)]

            # 5. Fetch session detail -> includes timing_metrics + audio_url
            res_detail = client.get(f"/api/practice/sessions/{session_obj.id}", headers=headers_owner)
            assert res_detail.status_code == 200
            pres = res_detail.json()["presentation"]
            assert pres["audio_status"] == "active"
            assert pres["timing_metrics"]["total_visits"] == 3

            # 6. Fetch audio playback (200 for owner, 403 for other)
            res_audio = client.get(f"/api/practice/sessions/{session_obj.id}/presentation/audio", headers=headers_owner)
            assert res_audio.status_code == 200
            assert res_audio.content == fake_webm
            res_audio_403 = client.get(f"/api/practice/sessions/{session_obj.id}/presentation/audio", headers=headers_other)
            assert res_audio_403.status_code == 403

            # 7. A recording waiting to be processed cannot be purged
            res_busy = client.post(f"/api/practice/sessions/{session_obj.id}/purge-all-audio", headers=headers_owner)
            assert res_busy.status_code == 409
            db.query(PresentationRun).filter(PresentationRun.session_id == session_obj.id).update(
                {PresentationRun.processing_status: "completed"}
            )
            db.commit()

            # 8. Privacy purge deletes Mode B audio file while preserving timing_metrics
            res_purge = client.post(f"/api/practice/sessions/{session_obj.id}/purge-all-audio", headers=headers_owner)
            assert res_purge.status_code == 200
            assert res_purge.json()["purged_count"] == 1

            res_after_purge = client.get(f"/api/practice/sessions/{session_obj.id}", headers=headers_owner)
            pres_after = res_after_purge.json()["presentation"]
            assert pres_after["audio_status"] == "purged"
            assert pres_after["audio_url"] is None
            assert pres_after["timing_metrics"]["total_visits"] == 3
            assert client.get(f"/api/practice/sessions/{session_obj.id}/presentation/audio", headers=headers_owner).status_code == 404

            print("PASS: test_mode_b_submit_audio_events_and_purge")
    finally:
        settings.STORAGE_DIR = orig_storage
        settings.MAX_PRESENTATION_AUDIO_SIZE_MB = orig_max_mb
        presentation_processing_pipeline.process_presentation = orig_bg
        db.close()


if __name__ == "__main__":
    from tests.conftest import run_standalone_tests

    run_standalone_tests(
        sys.modules[__name__],
        [
            test_compute_slide_timing_exact_revisit_scenario,
            test_mode_b_submit_audio_events_and_purge,
        ],
    )
    print("\nALL PHASE 12.2 ACCEPTANCE TESTS PASSED!")

