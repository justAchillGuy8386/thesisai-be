"""
Unit & Integration Tests for Question Generation Service & Spoken-Aloud Quality Gate.
Validates:
1. Pydantic models for GeneratedQuestionItem and GeneratedQuestionSet.
2. Flexible target sizing & mocked LLM generation (accepting existing_questions, re-grounding, cognitive difficulty).
3. Graceful fallback generation (adapted to document substance, passing spoken-aloud audit).
4. Spoken-aloud audit: blocks leaked chunk IDs (#603/#742), blind formula refs without substance, CJK noise, and negation contradictions, while keeping concrete scenario questions (e.g. external ASR for unsubtitled videos) and accepting valid rewrites.
5. Post-generation cognitive difficulty classification (listing limitations -> Easy; choice rationale -> Medium; limits of evidence / hypotheticals -> Hard).
6. Multi-discipline generalization on a non-IT Economics survey thesis (single-branch sampling limitation).
7. Error handling when project does not exist or has no indexed chunks.
"""
import os
import sys

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.models.user import User
from app.models.project import ThesisProject
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_profile import ProjectKnowledgeProfile
from app.core.security import hash_password
from app.schemas.question import (
    QuestionDifficulty,
    GeneratedQuestionItem,
    GeneratedQuestionSet,
)
from app.schemas.document import ChunkItem
from app.schemas.knowledge_profile import KnowledgeProfileData
from app.services.question_generator import QuestionGeneratorService, QuestionGenerationError
from app.services.embedding_service import embedding_service
from app.repositories.chunk_repo import chunk_repo

# Setup in-memory SQLite DB
TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

# Create tables
User.__table__.create(bind=test_engine)
ThesisProject.__table__.create(bind=test_engine)
Document.__table__.create(bind=test_engine)
DocumentChunk.__table__.create(bind=test_engine)
ProjectKnowledgeProfile.__table__.create(bind=test_engine)


def _offline_embed_batch(texts, batch_size=16):
    """Deterministic offline embedding helper so tests run identically without Ollama."""
    return [embedding_service._fallback_embedding(t) for t in texts]


def setup_sample_project(db):
    user = User(
        email="test_student@example.com",
        name="Nguyễn Văn A",
        role="student",
        password_hash=hash_password("password123"),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    project = ThesisProject(
        student_id=user.id,
        title="Xây dựng Website Đặt Món Ăn TA-Food sử dụng Laravel",
        topic="Kỹ thuật phần mềm",
        status="IN_PROGRESS",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    doc = Document(
        project_id=project.id,
        original_filename="TA-Food.docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        storage_path="path/tafood.docx",
        file_size=10240,
        content_hash="hash_tafood_71",
        version=1,
        processing_status="ready",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    chunks_data = [
        ChunkItem(
            chunk_index=0,
            section_title="Chương 1: Tổng quan & Khảo sát thị trường",
            page_number=1,
            text=(
                "Đề tài tập trung nghiên cứu giải pháp đặt món ăn trực tuyến tối ưu hóa thời gian đặt hàng. "
                "Qua khảo sát thị trường giao đồ ăn tại địa phương, các quán nhỏ gặp rào cản chiết khấu cao trên siêu ứng dụng."
            ),
        ),
        ChunkItem(
            chunk_index=1,
            section_title="Chương 2: Thiết kế Kiến trúc",
            page_number=15,
            text=(
                "Hệ thống áp dụng mô hình MVC sử dụng framework Laravel PHP và cơ sở dữ liệu MySQL "
                "nhằm chuẩn hóa quy trình xử lý đơn hàng và quản lý thực đơn theo thời gian thực."
            ),
        ),
        ChunkItem(
            chunk_index=2,
            section_title="Chương 3: Cơ sở dữ liệu",
            page_number=25,
            text=(
                "Lược đồ cơ sở dữ liệu chuẩn 3NF gồm bảng users, dishes, orders, order_items và payments, "
                "sử dụng khóa ngoại và giao dịch để đảm bảo toàn vẹn dữ liệu đơn hàng."
            ),
        ),
        ChunkItem(
            chunk_index=3,
            section_title="Chương 4: Bảo mật & Dịch vụ bên ngoài",
            page_number=40,
            text=(
                "Tích hợp cổng PayOS, xác thực phân quyền bằng CSRF Token và đối với video hướng dẫn chưa có phụ đề "
                "hệ thống gọi dịch vụ ASR nhận dạng giọng nói bên ngoài thay vì tự huấn luyện mô hình riêng."
            ),
        ),
        ChunkItem(
            chunk_index=4,
            section_title="Chương 5: Kiểm thử & Hạn chế",
            page_number=55,
            text=(
                "Thử nghiệm bước đầu với 50 người dùng đồng thời đạt thời gian phản hồi trung bình 210 ms. "
                "Hệ thống chưa được kiểm thử ở quy mô tải lớn và chưa triển khai kiến trúc microservices."
            ),
        ),
    ]
    embs = _offline_embed_batch([c.text for c in chunks_data])
    chunk_repo.bulk_create_chunks(
        db=db,
        project_id=project.id,
        document_id=doc.id,
        chunks=chunks_data,
        embeddings=embs,
    )

    profile_content = KnowledgeProfileData(
        summary="Đề tài Website đặt món ăn TA-Food phát triển trên nền tảng Laravel.",
        objectives=["Xây dựng hệ thống đặt món trực tuyến", "Tối ưu hóa quy trình quản lý thực đơn"],
        methodology_and_tech=["Laravel", "PHP", "MySQL", "PayOS"],
        contributions=["Giải pháp đặt món tiện lợi", "Tích hợp thanh toán trực tuyến"],
        defense_weaknesses=["Chưa kiểm thử tải cao", "Chưa tách dịch vụ"],
        anticipated_questions=[],
    )

    profile = ProjectKnowledgeProfile(
        project_id=project.id,
        version=1,
        profile_json=profile_content.model_dump(),
        source_document_ids=[doc.id],
        status="ready",
    )
    db.add(profile)
    db.commit()

    return project


def setup_economics_project(db, student_id: int):
    project = ThesisProject(
        student_id=student_id,
        title="Phân tích các nhân tố ảnh hưởng đến sự hài lòng của khách hàng cá nhân đối với dịch vụ ngân hàng số",
        topic="Kinh tế - Tài chính ngân hàng",
        status="IN_PROGRESS",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    doc = Document(
        project_id=project.id,
        original_filename="KhoaLuan_KinhTe.pdf",
        mime_type="application/pdf",
        storage_path="path/kinhte.pdf",
        file_size=20480,
        content_hash="hash_econ_11",
        version=1,
        processing_status="ready",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    chunks_data = [
        ChunkItem(
            chunk_index=0,
            section_title="Chương 1: Bối cảnh nghiên cứu",
            page_number=3,
            text=(
                "Chuyển đổi số ngân hàng làm thay đổi hành vi giao dịch của khách hàng cá nhân. "
                "Đề tài hướng tới đo lường mức độ hài lòng và đề xuất hàm ý quản trị nâng cao tỷ lệ gắn bó."
            ),
        ),
        ChunkItem(
            chunk_index=1,
            section_title="Chương 2: Mô hình nghiên cứu & Thang đo",
            page_number=18,
            text=(
                "Mô hình hồi quy tuyến tính bội gồm 5 biến độc lập: Tin cậy, Phản hồi, Bảo mật, Tiện ích và Chi phí, "
                "kiểm định độ tin cậy thang đo bằng hệ số Cronbach's Alpha và phân tích nhân tố khám phá EFA."
            ),
        ),
        ChunkItem(
            chunk_index=2,
            section_title="Chương 3: Phương pháp chọn mẫu khảo sát",
            page_number=32,
            text=(
                "Khảo sát bảng hỏi thực hiện theo phương pháp lấy mẫu thuận tiện với 220 khách hàng giao dịch trực tiếp "
                "tại một chi nhánh duy nhất ở quận Đống Đa trong thời gian 3 tuần."
            ),
        ),
        ChunkItem(
            chunk_index=3,
            section_title="Chương 4: Kết quả hồi quy & Hạn chế",
            page_number=48,
            text=(
                "Kết quả hồi quy cho hệ số R bình phương hiệu chỉnh đạt 61.5%, trong đó biến Bảo mật và Tiện ích có tác động mạnh nhất. "
                "Nghiên cứu chưa khảo sát nhóm khách hàng ở khu vực nông thôn và các chi nhánh tỉnh."
            ),
        ),
    ]
    embs = _offline_embed_batch([c.text for c in chunks_data])
    chunk_repo.bulk_create_chunks(
        db=db,
        project_id=project.id,
        document_id=doc.id,
        chunks=chunks_data,
        embeddings=embs,
    )
    econ_prof = ProjectKnowledgeProfile(
        project_id=project.id,
        version=1,
        profile_json=KnowledgeProfileData(
            summary="Nghiên cứu nhân tố ảnh hưởng sự hài lòng khách hàng cá nhân với ngân hàng số.",
            objectives=["Đo lường sự hài lòng khách hàng", "Đề xuất hàm ý quản trị"],
            methodology_and_tech=["Cronbach's Alpha", "EFA", "Hồi quy tuyến tính bội"],
            contributions=["Xác định tác động của Bảo mật và Tiện ích"],
            defense_weaknesses=["Lấy mẫu thuận tiện tại 1 chi nhánh duy nhất"],
            anticipated_questions=[],
        ).model_dump(),
        source_document_ids=[doc.id],
        status="ready",
    )
    db.add(econ_prof)
    db.commit()
    return project


def test_schema_validation():
    print("\n--- 1. Test Question Pydantic Schemas ---")
    item = GeneratedQuestionItem(
        order_index=1,
        question_text="Mục tiêu nghiên cứu của đề tài là gì?",
        difficulty=QuestionDifficulty.EASY,
        topic_competency="Tổng quan đề tài",
        expected_answer_outline="- Trình bày bối cảnh\n- Nêu 3 mục tiêu",
        source_chunk_ids=[1, 2],
        recommended_seconds=120,
    )
    assert item.order_index == 1
    assert item.difficulty == "easy"
    assert len(item.source_chunk_ids) == 2

    q_set = GeneratedQuestionSet(
        project_id=1,
        questions=[item],
        total_questions=1,
        easy_count=1,
        medium_count=0,
        hard_count=0,
    )
    assert q_set.total_questions == 1
    assert q_set.easy_count == 1
    print("PASS: Pydantic schemas validated successfully.")


def test_question_generation_with_mocked_llm():
    print("\n--- 2. Test Question Generation with Mocked LLM Output (Offline Safe) ---")
    db = TestingSessionLocal()
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = _offline_embed_batch
    try:
        project = setup_sample_project(db)
        active_chunks = chunk_repo.get_active_chunks_by_project(db, project.id)
        cid_map = [c.id for c in active_chunks]

        svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)

        # Mock accepts optional existing_questions parameter
        def fake_generate(project, profile_data, chunks, target_count=12, existing_questions=None):
            if existing_questions:
                return []
            return [
                GeneratedQuestionItem(
                    order_index=1,
                    question_text="Đề tài TA-Food tập trung vào bài toán nào và phạm vi triển khai được giới hạn ra sao?",
                    difficulty=QuestionDifficulty.EASY,
                    topic_competency="Phạm vi nghiên cứu",
                    expected_answer_outline="- Nêu bài toán đặt món trực tuyến cho quán nhỏ\n- Nêu giới hạn phạm vi triển khai",
                    source_chunk_ids=[cid_map[0]],
                ),
                GeneratedQuestionItem(
                    order_index=2,
                    question_text="Tại sao bạn quyết định chọn Laravel và MySQL thay vì Node.js cho quy trình xử lý đơn hàng?",
                    difficulty=QuestionDifficulty.MEDIUM,
                    topic_competency="Kiến trúc & Công nghệ",
                    expected_answer_outline="- Giải thích mô hình MVC chuẩn hóa\n- Đảm bảo giao dịch đơn hàng toàn vẹn trên MySQL",
                    source_chunk_ids=[cid_map[1]],
                ),
                GeneratedQuestionItem(
                    order_index=3,
                    question_text="Điểm nghẽn chịu tải lớn nhất của hệ thống đặt món nằm ở đâu khi có 10.000 người dùng đồng thời?",
                    difficulty=QuestionDifficulty.HARD,
                    topic_competency="Hiệu năng & Mở rộng",
                    expected_answer_outline="- Phân tích điểm nghẽn kết nối cơ sở dữ liệu MySQL\n- Đề xuất hướng bổ sung bộ nhớ đệm và cân bằng tải",
                    source_chunk_ids=[cid_map[4]],
                ),
            ]

        svc._call_ollama_generate_questions = fake_generate

        # Standard target_count=12 MUST reject a 3-question set (P0 minimum-12 guard)
        try:
            svc.generate_questions_for_project(db, project.id, target_count=12)
            assert False, "Standard target_count=12 must not succeed with only 3 questions"
        except QuestionGenerationError as short_err:
            assert short_err.status_code == 422
            assert short_err.error_code == "insufficient_verified_questions"
            assert short_err.verified == 3 and short_err.minimum == 12

        # Custom sub-12 internal call (target_count=3) keeps the 3 verified LLM questions cleanly
        svc_sub = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)
        svc_sub._call_ollama_generate_questions = fake_generate
        result = svc_sub.generate_questions_for_project(db, project.id, target_count=3)

        assert result.total_questions == 3, f"Expected 3 verified questions kept, got {result.total_questions}"
        assert result.easy_count == 1
        assert result.medium_count == 1
        assert result.hard_count == 1
        assert result.project_id == project.id

        for q in result.questions:
            assert len(q.question_text) > 10
            assert len(q.expected_answer_outline) > 10
            assert len(q.source_chunk_ids) > 0
            assert q.recommended_seconds == 120

        print(
            f"PASS: Kept all {result.total_questions} verified LLM questions (Easy: {result.easy_count}, Med: {result.medium_count}, Hard: {result.hard_count})."
        )
    finally:
        embedding_service.embed_batch = orig_embed
        db.close()


def test_spoken_audit_blocks_chunk_leaks_and_keeps_asr():
    print("\n--- 3. Test Spoken-Aloud Audit: Blocks 4 Chunk Leaks & Blind Refs, Keeps Clean ASR ---")
    db = TestingSessionLocal()
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = _offline_embed_batch
    try:
        project = db.query(ThesisProject).first()
        active_chunks = chunk_repo.get_active_chunks_by_project(db, project.id)
        cid_map = [c.id for c in active_chunks]

        # Unused port ensures offline mode: unrewritten flawed candidates MUST be blocked, never regex-mutilated
        svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)

        candidates = [
            # 4 real leaked questions from Session #45 (plus CJK noise in outline #1)
            GeneratedQuestionItem(
                order_index=1,
                question_text="Từ chunk #603, tác giả đã khảo sát hiện trạng thị trường giao đồ ăn trực tuyến như thế nào?",
                difficulty=QuestionDifficulty.MEDIUM,
                topic_competency="Khảo sát",
                expected_answer_outline="- Nêu rõ các thông tin về doanh thu và增长率 của thị trường.",
                source_chunk_ids=[cid_map[0]],
            ),
            GeneratedQuestionItem(
                order_index=2,
                question_text="Theo chunk #633, hệ thống đã tích hợp các module chức năng nào quan trọng?",
                difficulty=QuestionDifficulty.MEDIUM,
                topic_competency="Chức năng",
                expected_answer_outline="- Quản lý thực đơn và đơn hàng.",
                source_chunk_ids=[cid_map[1]],
            ),
            GeneratedQuestionItem(
                order_index=3,
                question_text="Chunk #757 đã giới thiệu các hạn chế của hệ thống như thế nào?",
                difficulty=QuestionDifficulty.HARD,
                topic_competency="Hạn chế",
                expected_answer_outline="- Chưa kiểm thử tải lớn.",
                source_chunk_ids=[cid_map[4]],
            ),
            GeneratedQuestionItem(
                order_index=4,
                question_text="Chunk #742 đã chỉ ra kết quả kiểm thử hiệu năng như thế nào?",
                difficulty=QuestionDifficulty.HARD,
                topic_competency="Kiểm thử",
                expected_answer_outline="- Thời gian phản hồi 210 ms với 50 người dùng.",
                source_chunk_ids=[cid_map[4]],
            ),
            # Blind formula reference whose chunk does NOT contain formulas (2.2)/(2.3) -> must drop
            GeneratedQuestionItem(
                order_index=5,
                question_text="Công thức tính điểm sử dụng hai phương pháp khác nhau. Mô tả công thức (2.2) và công thức (2.3).",
                difficulty=QuestionDifficulty.MEDIUM,
                topic_competency="Thuật toán",
                expected_answer_outline="- Nêu công thức 2.2 và 2.3.",
                source_chunk_ids=[cid_map[0]],
            ),
            # Negation contradiction: chunk[4] says "chưa được kiểm thử ở quy mô tải lớn" -> must drop
            GeneratedQuestionItem(
                order_index=6,
                question_text="Bạn đã thực hiện kiểm thử nào ở quy mô tải lớn?",
                difficulty=QuestionDifficulty.HARD,
                topic_competency="Kiểm thử",
                expected_answer_outline="- Xác minh hệ thống chịu tải lớn.",
                source_chunk_ids=[cid_map[4]],
            ),
            # MUST KEEP: Concrete scenario + decision question (ASR for unsubtitled videos)
            GeneratedQuestionItem(
                order_index=7,
                question_text="Lý do gì đã dẫn đến việc sử dụng dịch vụ ASR bên ngoài cho video chưa có phụ đề?",
                difficulty=QuestionDifficulty.MEDIUM,
                topic_competency="Quy trình & Cơ chế xử lý",
                expected_answer_outline=(
                    "- Video chưa có phụ đề cần nhận dạng giọng nói tự động.\n"
                    "- Dùng dịch vụ ASR bên ngoài giúp tiết kiệm chi phí huấn luyện mô hình riêng."
                ),
                source_chunk_ids=[cid_map[3]],
            ),
        ]

        audited = svc._audit_and_refine_spoken_questions(
            project=project,
            questions=candidates,
            active_chunks=active_chunks,
            allow_llm_rewrite=True,
        )
        assert len(audited) == 1, f"Expected only the clean ASR question to survive offline audit, got {len(audited)}: {[q.question_text for q in audited]}"
        assert "ASR" in audited[0].question_text
        assert "chunk" not in audited[0].question_text.lower()

        # Also verify that when LLM rewrite succeeds cleanly, a flawed chunk-leaked question IS salvaged
        svc._call_ollama_rewrite_questions = lambda proj, items: {
            items[0][0]: {
                "question_text": "Qua khảo sát thị trường giao đồ ăn tại địa phương, phát hiện nào ảnh hưởng nhiều nhất đến thiết kế hệ thống của bạn?",
                "expected_answer_outline": "- Rào cản chiết khấu cao trên siêu ứng dụng đối với quán nhỏ.\n- Thiết kế website đặt món trực tiếp tối ưu thời gian.",
            }
        }
        salvaged = svc._audit_and_refine_spoken_questions(
            project=project,
            questions=[candidates[0]],
            active_chunks=active_chunks,
            allow_llm_rewrite=True,
        )
        assert len(salvaged) == 1
        assert "chunk" not in salvaged[0].question_text.lower()
        assert "增长率" not in salvaged[0].expected_answer_outline

        print("PASS: Blocked all 4 chunk-leaked questions, blind formula ref, and negation trap; kept ASR & verified clean rewrite.")
    finally:
        embedding_service.embed_batch = orig_embed
        db.close()


def test_cognitive_difficulty_and_non_it_economics_project():
    print("\n--- 4. Test Post-Hoc Cognitive Difficulty & Non-IT Economics Thesis ---")
    db = TestingSessionLocal()
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = _offline_embed_batch
    try:
        it_proj = db.query(ThesisProject).first()
        econ_proj = setup_economics_project(db, student_id=it_proj.student_id)
        econ_chunks = chunk_repo.get_active_chunks_by_project(db, econ_proj.id)
        ec_ids = [c.id for c in econ_chunks]

        svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)

        # Notice: Q1 is mislabeled 'hard' by LLM even though it only asks to list limitations -> classifier must downgrade to EASY!
        # Q3 asks about single-branch sampling generalizability -> classifier must classify as HARD!
        def fake_econ_llm(project, profile_data, chunks, target_count=12, existing_questions=None):
            if existing_questions:
                return []
            return [
                GeneratedQuestionItem(
                    order_index=1,
                    question_text="Đề tài đã chỉ ra những hạn chế nào về phạm vi khảo sát hiện tại?",
                    difficulty=QuestionDifficulty.HARD,  # Deliberate wrong LLM label!
                    topic_competency="Hạn chế nghiên cứu",
                    expected_answer_outline="- Chưa khảo sát nhóm khách hàng nông thôn.\n- Mới khảo sát tại một chi nhánh.",
                    source_chunk_ids=[ec_ids[3]],
                ),
                GeneratedQuestionItem(
                    order_index=2,
                    question_text="Vì sao bạn lựa chọn 5 biến độc lập trong mô hình hồi quy bội và kiểm định thang đo bằng Cronbach's Alpha kết hợp EFA?",
                    difficulty=QuestionDifficulty.EASY,  # Deliberate wrong LLM label!
                    topic_competency="Phương pháp nghiên cứu",
                    expected_answer_outline="- Giải thích cơ sở lý thuyết chọn 5 nhân tố.\n- Vai trò loại biến rác của Cronbach's Alpha và hội tụ nhân tố EFA.",
                    source_chunk_ids=[ec_ids[1]],
                ),
                GeneratedQuestionItem(
                    order_index=3,
                    question_text="Việc chỉ lấy mẫu thuận tiện 220 khách hàng tại một chi nhánh duy nhất ở quận Đống Đa ảnh hưởng thế nào đến kết luận về toàn bộ khách hàng của ngân hàng?",
                    difficulty=QuestionDifficulty.MEDIUM,  # Deliberate wrong LLM label!
                    topic_competency="Độ tin cậy & Giới hạn mẫu",
                    expected_answer_outline="- Phân tích sai lệch chọn mẫu theo khu vực địa lý và đặc thù dân cư.\n- Chỉ rõ giới hạn khái quát hóa kết quả hồi quy R bình phương 61.5%.",
                    source_chunk_ids=[ec_ids[2]],
                ),
            ]

        svc._call_ollama_generate_questions = fake_econ_llm
        res = svc.generate_questions_for_project(db, econ_proj.id, target_count=3)

        assert res.total_questions == 3
        assert res.easy_count == 1, f"Listing limitations should downgrade to EASY, got counts {res.easy_count}/{res.medium_count}/{res.hard_count}"
        assert res.medium_count == 1
        assert res.hard_count == 1
        # Verify monotonic ordering Easy -> Medium -> Hard
        assert [q.difficulty for q in res.questions] == [
            QuestionDifficulty.EASY,
            QuestionDifficulty.MEDIUM,
            QuestionDifficulty.HARD,
        ]
        assert "một chi nhánh" in res.questions[-1].question_text

        print("PASS: Cognitive difficulty classifier & Economics thesis verified (Easy -> Medium -> Hard).")
    finally:
        embedding_service.embed_batch = orig_embed
        db.close()


def test_question_generation_fallback():
    print("\n--- 5. Test Truthful Failure (Default) & Explicit General Fallback Mode ---")
    db = TestingSessionLocal()
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = _offline_embed_batch
    try:
        project = db.query(ThesisProject).first()
        svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)
        svc._call_ollama_generate_questions = lambda *args, **kwargs: []

        # Default mode (allow_fallback=False) MUST fail truthfully instead of silently returning static templates
        try:
            svc.generate_questions_for_project(db, project.id, target_count=12)
            assert False, "Expected QuestionGenerationError when 0 LLM questions survive and allow_fallback=False"
        except QuestionGenerationError as gen_err:
            assert gen_err.status_code == 422
            assert gen_err.error_code == "generation_empty"
            assert svc._last_generation_report.get("fallback_used") is False
            assert svc._last_generation_report.get("status") == "failed"

        # Explicit fallback mode (allow_fallback=True) generates audited general questions adapted to document size
        result = svc.generate_questions_for_project(
            db, project.id, target_count=12, allow_fallback=True
        )

        # Fixture has 5 substantive chunks -> effective_target adapts to 5 (no bloated 12-question padding on short docs)
        assert result.total_questions == 5, f"Expected 5 questions adapted to 5-chunk doc, got {result.total_questions}"
        indices = [q.order_index for q in result.questions]
        assert indices == list(range(1, result.total_questions + 1))

        # Every fallback question must also pass the spoken-aloud audit and monotonic difficulty order
        ranks = {"easy": 0, "medium": 1, "hard": 2}
        diff_ranks = [ranks[q.difficulty.value] for q in result.questions]
        assert diff_ranks == sorted(diff_ranks)
        for q in result.questions:
            status, reason = svc._detect_spoken_question_issues(q.question_text, [], [])
            assert status == "ok", f"Fallback question failed spoken audit ({reason}): {q.question_text}"

        print(f"PASS: Default truthful failure (422) & explicit fallback ({result.total_questions} audited questions) verified.")
    finally:
        embedding_service.embed_batch = orig_embed
        db.close()


def test_question_generation_error_handling():
    print("\n--- 6. Test Question Generation Error Handling ---")
    db = TestingSessionLocal()
    try:
        svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)

        # Non-existent project
        try:
            svc.generate_questions_for_project(db, 99999)
            assert False, "Should have raised ValueError for non-existent project"
        except ValueError as e:
            assert "không tồn tại" in str(e)
            print("PASS: Caught non-existent project error.")

        # Project with no chunks
        empty_proj = ThesisProject(
            student_id=1,
            title="Đề tài rỗng",
            topic="CNTT",
            status="PLANNING",
        )
        db.add(empty_proj)
        db.commit()
        db.refresh(empty_proj)

        try:
            svc.generate_questions_for_project(db, empty_proj.id)
            assert False, "Should have raised ValueError for project without chunks"
        except ValueError as e:
            assert "chưa có tài liệu nào" in str(e)
            print("PASS: Caught empty project chunks error.")

    finally:
        db.close()


def test_sessions_47_48_49_50_regressions():
    print("\n--- 7. Test Regressions from Sessions #47, #48, #49, #50 ---")
    svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)

    # (a) Truncated JSON ending right after an inner item's '}' (root cause of #48/#49 empty parse)
    truncated_raw = (
        '{"questions": ['
        '{"order_index": 1, "question_text": "Vì sao bạn chọn PostgreSQL?", "difficulty": "medium"}, '
        '{"order_index": 2, "question_text": "Nếu tăng tải lên 500 người dùng thì sao?", "difficulty": "hard"}, '
        '{"order_index": 3, "question_text": "Câu đang sinh dở bị cắt'
    )
    recovered = svc._extract_json(truncated_raw)
    assert recovered is not None and len(recovered.get("questions", [])) == 2

    # (b) Generic English CS nouns ('Backend', 'Database') allowed; foreign proper tech ('Kubernetes') still blocked
    corpus = "hệ thống web quản lý đơn hàng sử dụng laravel và mysql với 50 người dùng"
    bad_generic, _ = svc._has_unsupported_premise(
        "Tại sao bạn tách riêng tầng Backend và Database khi xử lý đơn hàng?", corpus, {"50"}
    )
    assert not bad_generic
    bad_foreign, reason_foreign = svc._has_unsupported_premise(
        "Tại sao bạn triển khai cụm Kubernetes để điều phối container?", corpus, {"50"}
    )
    assert bad_foreign and "kubernetes" in reason_foreign

    # (c) Section personification ('Mục Lý do chọn đề tài đã...') & gapped formula ref ('công thức tính điểm (2.2)')
    st_sec, _ = svc._detect_spoken_question_issues(
        "Mục Lý do chọn đề tài đã nêu lên những khó khăn nào của người học?", [], []
    )
    assert st_sec == "rewrite"
    st_gap_formula, _ = svc._detect_spoken_question_issues(
        "Bạn đã sử dụng công thức tính điểm (2.2) và (2.3) như thế nào?", [], []
    )
    assert st_gap_formula in ("drop", "rewrite")

    # (d) Cognitive difficulty for optimization/example (Medium) & exception handling (Hard)
    assert svc._classify_cognitive_difficulty(
        "Bạn đã phải tối ưu hóa hiệu suất của hệ thống như thế nào? Hãy đưa ra một ví dụ cụ thể.",
        "- Nêu kỹ thuật tối ưu\n- Đưa ví dụ thực tế",
    ) == QuestionDifficulty.MEDIUM
    assert svc._classify_cognitive_difficulty(
        "Bạn xử lý ngoại lệ như thế nào khi dịch vụ bên ngoài gặp sự cố?",
        "- Nêu cơ chế bắt lỗi và dự phòng",
    ) == QuestionDifficulty.HARD

    # (e) Topic competency review fixes 'Nâng cao kiến thức về...' and outline-masked wrong topic ('Công thức tính điểm' on PostgreSQL)
    items = [
        GeneratedQuestionItem(
            order_index=1,
            question_text="Bạn đã phải tối ưu hóa hiệu suất của hệ thống như thế nào?",
            difficulty=QuestionDifficulty.MEDIUM,
            topic_competency="Nâng cao kiến thức về hiệu suất hệ thống",
            expected_answer_outline="- Giải thích cách tối ưu tốc độ phản hồi",
            source_chunk_ids=[1],
        ),
        GeneratedQuestionItem(
            order_index=2,
            question_text="Tại sao bạn quyết định sử dụng PostgreSQL làm cơ sở dữ liệu chính?",
            difficulty=QuestionDifficulty.MEDIUM,
            topic_competency="Công thức tính điểm bài luyện nghe chép",
            expected_answer_outline="- Phân tích ưu điểm của PostgreSQL đối với toàn vẹn dữ liệu",
            source_chunk_ids=[2],
        ),
    ]
    svc._review_topic_competencies(items)
    assert items[0].topic_competency == "Hiệu năng & Mở rộng"
    assert items[1].topic_competency == "Thiết kế Cơ sở dữ liệu"
    # (f) P1 regressions: T11 difficulty edge cases, T12 clause-level premise check, & bracket placeholder block
    assert svc._classify_cognitive_difficulty(
        "Khi có đơn hàng mới, hệ thống hiển thị những trường thông tin nào?",
        "- Hiển thị mã đơn, tên khách hàng, tổng tiền và trạng thái.",
    ) == QuestionDifficulty.EASY
    assert svc._classify_cognitive_difficulty(
        "Bạn hãy liệt kê những chức năng hệ thống hỗ trợ khi mất kết nối?",
        "- Lưu đệm cục bộ và xem lại danh sách đã tải.",
    ) == QuestionDifficulty.EASY
    assert svc._classify_cognitive_difficulty(
        "Qua khảo sát thực tế, bạn nhận thấy gì về nhu cầu của người tiêu dùng đối với thông tin sản phẩm? Hãy đưa ra một ví dụ cụ thể từ nội dung đề tài để giải thích.",
        "- Người mua quan tâm thông số kỹ thuật rõ ràng.",
    ) == QuestionDifficulty.EASY

    # T12: Leading unsupported assertion MUST be caught even when followed by a 'Nếu...' hypothetical sentence!
    bad_mixed, mixed_reason = svc._has_unsupported_premise(
        "Hệ thống đã thử nghiệm với 5000 người dùng đồng thời. Nếu mở rộng lên 20000 người dùng thì khâu nào nghẽn trước?",
        corpus,
        {"50"},
    )
    assert bad_mixed and "5000" in mixed_reason
    bad_entity_mixed, ent_reason = svc._has_unsupported_premise(
        "Hệ thống hiện đang gặp khó khăn khi vận hành trên Multimodal. Nếu mở rộng thêm hình ảnh thì cần đổi gì?",
        corpus,
        {"50"},
    )
    assert bad_entity_mixed and "multimodal" in ent_reason

    # Unfilled bracket template copied from prompt ('Nếu [điều kiện biên/quy mô thay đổi]...') -> rewrite!
    st_bracket, br_reason = svc._detect_spoken_question_issues(
        "Nếu [điều kiện biên/quy mô thay đổi], khâu nào chịu ảnh hưởng đầu tiên và bạn ưu tiên đánh đổi yếu tố nào?",
        [],
        [],
    )
    assert st_bracket == "rewrite" and br_reason == "unfilled_template_bracket"
    print("PASS: All regressions from Sessions #47..#50 & P1 (T11, T12, bracket template) verified.")


def test_p0_p1_json_normalization_microbatches_and_truthful_errors():
    print("\n--- 8. Test P0/P1: 6 JSON Shapes, Truncated Braces/Quotes, Rewritten Idx, Micro-Batch Fault Isolation ---")
    import json as _json
    import httpx

    svc = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)

    # 8.1 Build 14 valid items containing braces {}, escaped quotes \", and newlines \n inside text
    sample_14 = [
        {
            "order_index": i,
            "question_text": f'Câu hỏi #{i}: Với biểu thức "{{x: {i}}}" và trường hợp "biên",\nvì sao bạn chọn giải pháp số {i}?',
            "difficulty": "medium" if i % 2 == 0 else "hard",
            "topic_competency": f"Chủ đề {i}",
            "expected_answer_outline": [f"Ý 1 cho phương án {i}", f"Ý 2 so sánh đánh đổi {i}"],
            "source_refs": ["S1"],
        }
        for i in range(1, 15)
    ]

    full_obj_str = _json.dumps({"questions": sample_14}, ensure_ascii=False)
    full_arr_str = _json.dumps(sample_14, ensure_ascii=False)
    md_arr_closed = f"Dưới đây là 14 câu hỏi:\n```json\n{full_arr_str}\n```"
    md_arr_unclosed = f"Dưới đây là 14 câu hỏi:\n```json\n{full_arr_str}"
    trunc_arr_14 = full_arr_str[:-45]  # cuts right inside item #14
    trunc_obj_14 = full_obj_str[:-45]  # cuts right inside item #14

    for label, payload_str, expected_n in [
        ("full_object", full_obj_str, 14),
        ("raw_array", full_arr_str, 14),
        ("md_array_closed", md_arr_closed, 14),
        ("md_array_unclosed", md_arr_unclosed, 14),
        ("truncated_array_at_14", trunc_arr_14, 13),
        ("truncated_object_at_14", trunc_obj_14, 13),
    ]:
        items, shape = svc._extract_items(payload_str, key="questions")
        assert len(items) == expected_n, f"{label}: expected {expected_n} items, got {len(items)} (shape={shape})"

    # 8.2 Malformed sibling item doesn't drop valid items; rewritten array maps idx cleanly
    mixed_raw = _json.dumps({
        "questions": [
            "bad-string-item",
            12345,
            {"question_text": "Vì sao bạn sử dụng Laravel cho xử lý đơn hàng?", "difficulty": "medium", "source_refs": ["S1"]},
        ]
    }, ensure_ascii=False)
    mixed_items, _ = svc._extract_items(mixed_raw, key="questions")
    assert len(mixed_items) == 1

    rw_arr_raw = '```json\n[{"idx": 2, "question_text": "Qua khảo sát thị trường, phát hiện nào ảnh hưởng nhất đến thiết kế?", "expected_answer_outline": ["Ý 1", "Ý 2"]}]\n```'
    rw_items, _ = svc._extract_items(rw_arr_raw, key="rewritten")
    assert len(rw_items) == 1 and rw_items[0]["idx"] == 2

    # 8.3 Sanitize leaked chunk #603 / [S1] in topic_competency and expected_answer_outline
    q_leak = GeneratedQuestionItem(
        order_index=1,
        question_text="Qua khảo sát thị trường giao đồ ăn, phát hiện nào ảnh hưởng nhất đến thiết kế của bạn?",
        difficulty=QuestionDifficulty.MEDIUM,
        topic_competency="Khảo sát từ [S1] chunk #603",
        expected_answer_outline="- Đối chiếu chunk #603 và [S1] về chiết khấu ứng dụng.\n- Giải thích quyết định thiết kế.",
        source_chunk_ids=[1],
    )
    cleaned_aud = svc._audit_and_refine_spoken_questions(
        project=ThesisProject(title="TA-Food", topic="CNTT"),
        questions=[q_leak],
        active_chunks=[
            DocumentChunk(
                id=1,
                chunk_index=0,
                page_number=5,
                section_title="Khảo sát thị trường",
                text="Qua khảo sát thị trường giao đồ ăn, các quán nhỏ chịu chiết khấu cao nên thiết kế web đặt trực tiếp.",
            )
        ],
        allow_llm_rewrite=False,
    )
    assert len(cleaned_aud) == 1
    assert "chunk" not in cleaned_aud[0].topic_competency.lower() and "S1" not in cleaned_aud[0].topic_competency
    assert "chunk" not in cleaned_aud[0].expected_answer_outline.lower() and "S1" not in cleaned_aud[0].expected_answer_outline

    # 8.4 Micro-batch fault isolation on a 14-chunk full thesis (Batch 2 fails, Batch 1 & 3 survive!)
    db = TestingSessionLocal()
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = _offline_embed_batch
    try:
        full_proj = ThesisProject(
            student_id=1,
            title="Hệ thống Quản lý Kho Thông minh IoT",
            topic="Kỹ thuật phần mềm",
            status="IN_PROGRESS",
        )
        db.add(full_proj)
        db.commit()
        db.refresh(full_proj)

        doc_full = Document(
            project_id=full_proj.id,
            original_filename="KhoThongMinh.pdf",
            mime_type="application/pdf",
            storage_path="path/kho.pdf",
            file_size=50000,
            content_hash="hash_kho_14",
            version=1,
            processing_status="ready",
        )
        db.add(doc_full)
        db.commit()
        db.refresh(doc_full)

        topics_14 = [
            ("Tổng quan bài toán kho", "Đề tài giải quyết bài toán kiểm kê kho bằng cảm biến RFID giảm sai lệch tồn kho xuống dưới 2% tại kho doanh nghiệp vừa."),
            ("Khảo sát hiện trạng", "Khảo sát 3 kho hàng cho thấy kiểm kê thủ công tốn 6 giờ mỗi đợt và thường phát sinh lỗi nhập liệu mã vạch."),
            ("Kiến trúc hệ thống", "Hệ thống sử dụng kiến trúc sự kiện với FastAPI, MQTT Broker và PostgreSQL để xử lý luồng quét thẻ thời gian thực."),
            ("Thiết kế cơ sở dữ liệu", "Cơ sở dữ liệu chuẩn hóa gồm bảng hàng hóa, lô nhập xuất, cảm biến RFID và nhật ký kiểm kê có khóa ngoại chặt chẽ."),
            ("Giao thức MQTT", "Thiết bị đầu đọc RFID gửi gói tin JSON qua giao thức MQTT QoS 1 để tránh mất dữ liệu khi mạng Wi-Fi chập chờn."),
            ("Xử lý trùng thẻ", "Bộ lọc trượt thời gian 3 giây loại bỏ các tín hiệu đọc lặp cùng một mã thẻ RFID đi qua cổng kho liên tiếp."),
            ("Cảnh báo tồn kho", "Thuật toán ngưỡng tồn kho tối thiểu tự động phát cảnh báo qua email khi số lượng khả dụng giảm dưới mức an toàn."),
            ("Phân quyền người dùng", "Cơ chế phân quyền RBAC tách rõ thủ kho, kế toán kho và quản trị viên bằng mã xác thực phiên có thời hạn."),
            ("Tối ưu truy vấn báo cáo", "Áp dụng chỉ mục tổ hợp theo thời gian và mã kho giúp giảm thời gian xuất báo cáo nhập xuất tồn từ 4 giây xuống 350 ms."),
            ("Triển khai biên", "Thiết bị Raspberry Pi tại cổng kho lưu đệm cục bộ bằng SQLite khi mất kết nối máy chủ trung tâm."),
            ("Kiểm thử hiệu năng", "Thử nghiệm đọc đồng thời 120 thẻ RFID mỗi phút đạt tỷ lệ nhận diện 98.5% trong điều kiện không bị che chắn kim loại."),
            ("Kiểm thử chịu lỗi", "Khi ngắt mạng 10 phút, thiết bị biên đồng bộ lại toàn bộ 450 bản ghi lưu đệm mà không bị trùng đơn nhập."),
            ("Hạn chế nhiễu kim loại", "Thẻ RFID thụ động bị suy giảm tín hiệu mạnh khi dán trực tiếp lên thùng kim loại và chưa thử nghiệm ở kho lạnh."),
            ("Hướng phát triển", "Giai đoạn sau dự kiến tích hợp dự báo nhu cầu nhập hàng và mở rộng hỗ trợ nhiều chi nhánh kho liên tỉnh."),
        ]
        chunk_items = [
            ChunkItem(chunk_index=i, section_title=sec, page_number=i + 3, text=txt)
            for i, (sec, txt) in enumerate(topics_14)
        ]
        embs = _offline_embed_batch([c.text for c in chunk_items])
        chunk_repo.bulk_create_chunks(db, full_proj.id, doc_full.id, chunk_items, embs)
        prof_full = ProjectKnowledgeProfile(
            project_id=full_proj.id,
            version=1,
            profile_json=KnowledgeProfileData(
                summary="Hệ thống quản lý kho thông minh sử dụng RFID, FastAPI, MQTT và PostgreSQL.",
                objectives=["Giảm sai lệch tồn kho dưới 2%", "Tự động cảnh báo tồn kho tối thiểu"],
                methodology_and_tech=["FastAPI", "MQTT", "PostgreSQL", "RFID", "Raspberry Pi"],
                contributions=["Lưu đệm ngoại tuyến trên thiết bị biên"],
                defense_weaknesses=["Suy giảm tín hiệu trên thùng kim loại"],
                anticipated_questions=[],
            ).model_dump(),
            source_document_ids=[doc_full.id],
            status="ready",
        )
        db.add(prof_full)
        db.commit()

        from app.services.question_generator import _batch_tier_plan_var

        # 8.4 (T02 & T06): Batch 2 fails, Round 0 yields 2+0+2=4, then multi-round top-up fills missing Easy/Med/Hard to reach >= 12 (3/5/4)!
        call_num = {"n": 0}
        recorded_plans = []
        all_full_chunks = chunk_repo.get_active_chunks_by_project(db, full_proj.id)

        def _make_distinct_q(ch, tier: QuestionDifficulty, seq: int) -> GeneratedQuestionItem:
            sec_l = ch.section_title.lower()
            snippet = ch.text.split(".")[0][:70]
            if tier == QuestionDifficulty.EASY:
                q_txt = f"Bạn hãy tóm tắt mục tiêu chính liên quan tới việc {snippet.lower()}?"
            elif tier == QuestionDifficulty.MEDIUM:
                q_txt = f"Vì sao bạn quyết định chọn phương án {sec_l} khi {snippet.lower()}?"
            else:
                q_txt = f"Nếu điều kiện vận hành thay đổi đột biến ở khâu {snippet.lower()}, rủi ro lớn nhất là gì?"
            return GeneratedQuestionItem(
                order_index=seq,
                question_text=q_txt,
                difficulty=tier,
                topic_competency=ch.section_title[:30],
                expected_answer_outline=f"- {snippet}.\n- Phân tích căn cứ thực tế của {sec_l}.",
                source_chunk_ids=[ch.id],
            )

        seq_counter = {"k": 0}
        def fake_batched_call(project, profile_data, chunks, target_count=4, existing_questions=None):
            call_num["n"] += 1
            plan = dict(_batch_tier_plan_var.get() or {})
            recorded_plans.append(plan)
            # Fail batch 2 on initial pass to verify fault isolation!
            if call_num["n"] == 2:
                raise httpx.ReadTimeout("Simulated batch 2 timeout")
            # Build items matching requested tier_plan so top-up fills exact missing tiers (including Easy!)
            wanted_tiers = (
                [QuestionDifficulty.EASY] * int(plan.get("easy", 1))
                + [QuestionDifficulty.MEDIUM] * int(plan.get("medium", 2))
                + [QuestionDifficulty.HARD] * int(plan.get("hard", 1))
            )[:target_count]
            # Initial batches return only 2 items each (simulating T02 under-returning batches!)
            if call_num["n"] in (1, 3):
                wanted_tiers = wanted_tiers[:2]
            out = []
            for idx_t, t_diff in enumerate(wanted_tiers):
                seq_counter["k"] += 1
                ch = all_full_chunks[(seq_counter["k"] - 1) % len(all_full_chunks)]
                out.append(_make_distinct_q(ch, t_diff, seq_counter["k"]))
            return out

        svc_batch = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=5.0)
        svc_batch._call_ollama_generate_questions = fake_batched_call
        res_complete = svc_batch.generate_questions_for_project(db, full_proj.id, target_count=12)
        assert 12 <= res_complete.total_questions <= 15, f"Expected 12-15 questions, got {res_complete.total_questions}"
        assert res_complete.easy_count >= 3 and res_complete.medium_count >= 5 and res_complete.hard_count >= 4
        report = svc_batch._last_generation_report
        assert report.get("status") == "completed" and report.get("fallback_used") is False
        assert len(report.get("topup_rounds", [])) >= 2  # took multiple top-up rounds from 4 initial items to 12!

        # 8.4b (T04 & T05): 12 total questions with 0 Easy, 4 Medium, 8 Hard MUST NOT pass as completed;
        # top-up MUST request 0 Hard and >= 3 Easy!
        skew_plans = []
        skew_call = {"n": 0}
        def fake_skewed_no_easy(project, profile_data, chunks, target_count=5, existing_questions=None):
            skew_call["n"] += 1
            plan = dict(_batch_tier_plan_var.get() or {})
            skew_plans.append(plan)
            if skew_call["n"] <= 3:
                # Round 0 returns 4 Medium + 8 Hard = 12 total, 0 Easy!
                tiers = ([QuestionDifficulty.MEDIUM] * 2 + [QuestionDifficulty.HARD] * 2) if skew_call["n"] <= 2 else ([QuestionDifficulty.HARD] * 4)
                out = []
                for t_d in tiers:
                    seq_counter["k"] += 1
                    ch = all_full_chunks[(seq_counter["k"] - 1) % len(all_full_chunks)]
                    out.append(_make_distinct_q(ch, t_d, seq_counter["k"]))
                return out
            # Top-up refuses to return Easy -> must fail with 422 insufficient_difficulty_coverage!
            return []

        svc_skew = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=5.0)
        svc_skew._call_ollama_generate_questions = fake_skewed_no_easy
        try:
            svc_skew.generate_questions_for_project(db, full_proj.id, target_count=12)
            assert False, "12 questions with 0 Easy must not succeed!"
        except QuestionGenerationError as skew_err:
            assert skew_err.status_code == 422
            assert skew_err.error_code == "insufficient_difficulty_coverage"
            assert skew_err.missing_by_tier["easy"] == 3 and skew_err.missing_by_tier["hard"] == 0
            # Verify top-up round explicitly requested 0 HARD and >= 3 EASY!
            topup_plan_1 = skew_plans[3]
            assert topup_plan_1.get("hard") == 0 and topup_plan_1.get("easy", 0) >= 3

        # 8.5 Complete Ollama ConnectError on all batches raises 503 QuestionGenerationError
        svc_down = QuestionGeneratorService(base_url="http://127.0.0.1:9", timeout_seconds=1.0)
        def fake_conn_err(*args, **kwargs):
            raise httpx.ConnectError("Connection refused")
        svc_down._call_ollama_generate_questions = fake_conn_err
        try:
            svc_down.generate_questions_for_project(db, full_proj.id, target_count=12)
            assert False, "Expected 503 QuestionGenerationError when Ollama is down"
        except QuestionGenerationError as down_err:
            assert down_err.status_code == 503
            assert down_err.error_code == "ollama_unavailable"
            assert "Ollama" in down_err.message

        print(f"PASS: All P0/P1 acceptance tests passed (6 JSON shapes, multi-round top-up={res_complete.total_questions} Qs [E={res_complete.easy_count}/M={res_complete.medium_count}/H={res_complete.hard_count}], 0-Easy rejection, 503 outage).")
    finally:
        embedding_service.embed_batch = orig_embed
        db.close()


if __name__ == "__main__":
    print("==================================================")
    print("RUNNING QUESTION GENERATION & SPOKEN AUDIT TESTS")
    print("==================================================")
    test_schema_validation()
    test_question_generation_with_mocked_llm()
    test_spoken_audit_blocks_chunk_leaks_and_keeps_asr()
    test_cognitive_difficulty_and_non_it_economics_project()
    test_question_generation_fallback()
    test_question_generation_error_handling()
    test_sessions_47_48_49_50_regressions()
    test_p0_p1_json_normalization_microbatches_and_truthful_errors()
    print("\n==================================================")
    print(" ALL QUESTION GENERATION TESTS PASSED!")
    print("==================================================")
