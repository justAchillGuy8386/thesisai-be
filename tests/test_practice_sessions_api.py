"""
Comprehensive Integration Tests for Bước 7.2: Practice Session API & Repository.
Validates:
1. POST /api/projects/{project_id}/practice/sessions creates session and auto-generates 12 questions.
2. GET /api/projects/{project_id}/practice/sessions returns session history with counts.
3. GET /api/practice/sessions/{session_id} returns session detail with full question outlines and citations.
4. PATCH /api/practice/sessions/{session_id}/status updates session status (e.g. completed).
5. Authorization checks: 403 Forbidden for cross-student access, 404 Not Found for missing projects.
"""
import sys
import os

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

from app.main import app
from app.db.session import get_db, Base
from app.models.user import User
from app.models.project import ThesisProject
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_profile import ProjectKnowledgeProfile
from app.models.session import PracticeSession
from app.models.question import Question
from app.models.answer import Answer
from app.core.security import hash_password, create_access_token
from app.schemas.document import ChunkItem
from app.schemas.knowledge_profile import KnowledgeProfileData
from app.schemas.question import GeneratedQuestionItem, QuestionDifficulty
from app.repositories.chunk_repo import chunk_repo
from app.services.question_generator import question_generator_service, _batch_tier_plan_var
from app.services.embedding_service import embedding_service

# Setup in-memory SQLite DB
TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

# Create all ORM tables (including answer_evaluations, processing_jobs, etc.)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_practice_session_lifecycle():
    print("\n--- 1. Integration Test: Full Practice Session Lifecycle & P0/P1 Truthful API Contract ---")
    import httpx
    db = TestingSessionLocal()
    orig_call = question_generator_service._call_ollama_generate_questions
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = lambda texts, batch_size=16: [embedding_service._fallback_embedding(t) for t in texts]

    try:
        # Create student 1 (Owner)
        s1 = User(
            email="owner@student.edu.vn",
            name="Sinh Viên Chủ Sở Hữu",
            role="student",
            password_hash=hash_password("password123"),
            is_active=True,
        )
        # Create student 2 (Attacker)
        s2 = User(
            email="attacker@student.edu.vn",
            name="Sinh Viên Khác",
            role="student",
            password_hash=hash_password("password123"),
            is_active=True,
        )
        db.add_all([s1, s2])
        db.commit()
        db.refresh(s1)
        db.refresh(s2)

        # Create project for s1
        project = ThesisProject(
            student_id=s1.id,
            title="Hệ thống Thương mại Điện tử Đa nền tảng",
            topic="Kỹ thuật phần mềm",
            status="IN_PROGRESS",
        )
        db.add(project)
        db.commit()
        db.refresh(project)

        # Create document and chunks
        doc = Document(
            project_id=project.id,
            original_filename="Ecommerce_Spec.pdf",
            mime_type="application/pdf",
            storage_path="path/ecommerce.pdf",
            file_size=5120,
            content_hash="hash_ecom_72",
            version=1,
            processing_status="ready",
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        chunks_data = [
            ChunkItem(
                chunk_index=0,
                section_title="Chương 1: Tổng quan & Phạm vi",
                page_number=1,
                text="Hệ thống thương mại điện tử đa nền tảng giải quyết bài toán đặt hàng trực tuyến, quản lý danh mục sản phẩm, giỏ hàng và theo dõi vận chuyển cho doanh nghiệp bán lẻ vừa và nhỏ.",
            ),
            ChunkItem(
                chunk_index=1,
                section_title="Chương 2: Kiến trúc & Cơ sở dữ liệu",
                page_number=10,
                text="Kiến trúc ứng dụng phân tầng sử dụng Spring Boot và Next.js kết hợp cơ sở dữ liệu PostgreSQL chuẩn hóa 3NF, lưu bộ nhớ đệm danh mục sản phẩm và khóa giao dịch đơn hàng ACID.",
            ),
            ChunkItem(
                chunk_index=2,
                section_title="Chương 3: Bảo mật & Kiểm thử",
                page_number=25,
                text="Bảo mật xác thực bằng JWT token, phân quyền RBAC và mã hóa thanh toán chuẩn PCI-DSS. Kiểm thử tải 80 người dùng đồng thời đạt phản hồi trung bình 190 ms, chưa thử nghiệm đa vùng.",
            ),
        ]
        embs = [embedding_service._fallback_embedding(c.text) for c in chunks_data]
        chunk_repo.bulk_create_chunks(
            db=db,
            project_id=project.id,
            document_id=doc.id,
            chunks=chunks_data,
            embeddings=embs,
        )

        # Create Knowledge Profile
        profile_content = KnowledgeProfileData(
            summary="Đề tài sàn thương mại điện tử Spring Boot và Next.js.",
            objectives=["Xây dựng cổng thanh toán", "Tối ưu hóa tìm kiếm sản phẩm"],
            methodology_and_tech=["Spring Boot", "Next.js", "PostgreSQL", "JWT"],
            contributions=["Tích hợp thanh toán an toàn"],
            defense_weaknesses=["Chưa kiểm thử tải cao"],
            anticipated_questions=[],
        )
        prof = ProjectKnowledgeProfile(
            project_id=project.id,
            version=1,
            profile_json=profile_content.model_dump(),
            source_document_ids=[doc.id],
            status="ready",
        )
        db.add(prof)
        db.commit()

        token_s1 = create_access_token({"sub": str(s1.id), "role": "student"})
        token_s2 = create_access_token({"sub": str(s2.id), "role": "student"})
        headers_s1 = {"Authorization": f"Bearer {token_s1}"}
        headers_s2 = {"Authorization": f"Bearer {token_s2}"}

        active_db_chunks = chunk_repo.get_active_chunks_by_project(db, project.id)
        cids = [c.id for c in active_db_chunks]

        # T13a: Empty LLM output MUST return 422 (never silently fall back!) and create 0 orphan sessions
        question_generator_service._preserved_candidates.clear()
        question_generator_service._call_ollama_generate_questions = lambda *args, **kwargs: []
        res_empty = client.post(
            f"/api/projects/{project.id}/practice/sessions",
            headers=headers_s1,
            json={"mode": "question_answer", "target_questions": 12},
        )
        assert res_empty.status_code == 422, f"Expected 422 on empty output, got {res_empty.status_code}: {res_empty.text}"
        assert res_empty.json()["detail"]["code"] == "generation_empty"
        assert db.query(PracticeSession).filter(PracticeSession.project_id == project.id).count() == 0

        # T13b: Ollama outage MUST return 503 and create 0 orphan sessions
        def _raise_conn(*args, **kwargs):
            raise httpx.ConnectError("Ollama unreachable")
        question_generator_service._call_ollama_generate_questions = _raise_conn
        res_503 = client.post(
            f"/api/projects/{project.id}/practice/sessions",
            headers=headers_s1,
            json={"mode": "question_answer", "target_questions": 12},
        )
        assert res_503.status_code == 503
        assert db.query(PracticeSession).filter(PracticeSession.project_id == project.id).count() == 0

        # T14 & T07: Rich 3-chunk doc with grounded distinct 12-question pool (3 Easy, 5 Medium, 4 Hard) -> 201 Created!
        valid_12_pool = [
            # 3 EASY
            GeneratedQuestionItem(order_index=1, question_text="Đề tài thương mại điện tử đa nền tảng hướng tới đối tượng doanh nghiệp nào?", difficulty=QuestionDifficulty.EASY, topic_competency="Đối tượng đề tài", expected_answer_outline="- Hướng tới doanh nghiệp bán lẻ vừa và nhỏ.\n- Hỗ trợ đặt hàng trực tuyến.", source_chunk_ids=[cids[0]]),
            GeneratedQuestionItem(order_index=2, question_text="Hệ thống bao gồm những chức năng chính nào trong phạm vi quản lý bán lẻ?", difficulty=QuestionDifficulty.EASY, topic_competency="Phạm vi chức năng", expected_answer_outline="- Quản lý danh mục sản phẩm và giỏ hàng.\n- Theo dõi vận chuyển đơn hàng.", source_chunk_ids=[cids[0]]),
            GeneratedQuestionItem(order_index=3, question_text="Kết quả kiểm thử với 80 người dùng đồng thời ghi nhận thời gian phản hồi trung bình là bao nhiêu?", difficulty=QuestionDifficulty.EASY, topic_competency="Kết quả kiểm thử", expected_answer_outline="- Thử nghiệm 80 người dùng đồng thời.\n- Đạt thời gian phản hồi trung bình 190 ms.", source_chunk_ids=[cids[2]]),
            # 5 MEDIUM
            GeneratedQuestionItem(order_index=4, question_text="Vì sao bạn lựa chọn kết hợp Spring Boot và Next.js cho kiến trúc phân tầng của sàn bán lẻ?", difficulty=QuestionDifficulty.MEDIUM, topic_competency="Kiến trúc phân tầng", expected_answer_outline="- Tách bạch xử lý nghiệp vụ Spring Boot và giao diện Next.js.\n- Tối ưu hiển thị danh mục sản phẩm.", source_chunk_ids=[cids[1]]),
            GeneratedQuestionItem(order_index=5, question_text="Cơ sở nào khiến bạn chuẩn hóa lược đồ PostgreSQL đạt dạng 3NF cho dữ liệu sản phẩm?", difficulty=QuestionDifficulty.MEDIUM, topic_competency="Thiết kế Cơ sở dữ liệu", expected_answer_outline="- Giảm dư thừa dữ liệu danh mục hàng hóa.\n- Đảm bảo nhất quán khi cập nhật giá bán.", source_chunk_ids=[cids[1]]),
            GeneratedQuestionItem(order_index=6, question_text="Cơ chế khóa giao dịch đơn hàng ACID trong PostgreSQL vận hành như thế nào khi khách đặt mua?", difficulty=QuestionDifficulty.MEDIUM, topic_competency="Toàn vẹn giao dịch", expected_answer_outline="- Khóa tồn kho và ghi nhận thanh toán trong một giao dịch nguyên tử.\n- Tự động hoàn tác nếu bước trừ kho lỗi.", source_chunk_ids=[cids[1]]),
            GeneratedQuestionItem(order_index=7, question_text="Tại sao bạn sử dụng bộ nhớ đệm cho danh mục sản phẩm thay vì truy vấn trực tiếp bảng chính mỗi lần xem?", difficulty=QuestionDifficulty.MEDIUM, topic_competency="Tối ưu bộ nhớ đệm", expected_answer_outline="- Danh mục đọc nhiều hơn ghi nên giảm tải PostgreSQL.\n- Cải thiện tốc độ tải trang sản phẩm.", source_chunk_ids=[cids[1]]),
            GeneratedQuestionItem(order_index=8, question_text="Cơ chế phân quyền RBAC kết hợp JWT token kiểm soát truy cập các tác vụ quản trị như thế nào?", difficulty=QuestionDifficulty.MEDIUM, topic_competency="An toàn & Bảo mật", expected_answer_outline="- Xác thực chữ ký số JWT trên từng yêu cầu.\n- Đối chiếu vai trò RBAC trước khi cho phép sửa đơn hàng.", source_chunk_ids=[cids[2]]),
            # 4 HARD
            GeneratedQuestionItem(order_index=9, question_text="Từ kết quả thử nghiệm 80 người dùng đồng thời đạt 190 ms, bạn rút ra được kết luận nào và còn cần đo kiểm thêm gì?", difficulty=QuestionDifficulty.HARD, topic_competency="Độ tin cậy kiểm thử", expected_answer_outline="- Mới khẳng định ổn định ở tải vừa 80 người dùng.\n- Cần đo kiểm thêm đột biến lưu lượng khuyến mãi và độ trễ phân vị P95.", source_chunk_ids=[cids[2]]),
            GeneratedQuestionItem(order_index=10, question_text="Nếu triển khai mở rộng hệ thống sang mô hình đa vùng địa lý, khâu đồng bộ bộ nhớ đệm danh mục sẽ gặp đánh đổi gì?", difficulty=QuestionDifficulty.HARD, topic_competency="Hiệu năng & Mở rộng", expected_answer_outline="- Đánh đổi giữa độ trễ đọc cục bộ và tính nhất quán tức thời khi đổi giá.\n- Giải pháp vô hiệu hóa đệm theo sự kiện.", source_chunk_ids=[cids[1]]),
            GeneratedQuestionItem(order_index=11, question_text="Giả sử cổng thanh toán đối tác phản hồi chậm bất thường trong đợt mở bán, cơ chế khóa giao dịch ACID chịu rủi ro gì?", difficulty=QuestionDifficulty.HARD, topic_competency="Rủi ro giao dịch", expected_answer_outline="- Giữ kết nối PostgreSQL quá lâu gây cạn vùng kết nối.\n- Cần tách bước gọi thanh toán ra ngoài phạm vi khóa hàng cơ sở dữ liệu.", source_chunk_ids=[cids[2]]),
            GeneratedQuestionItem(order_index=12, question_text="Trong trường hợp mã JWT bị đánh cắp ở phía trình duyệt khách hàng, thiết kế chuẩn PCI-DSS hiện tại giảm thiểu thiệt hại đến đâu?", difficulty=QuestionDifficulty.HARD, topic_competency="Bảo mật thanh toán", expected_answer_outline="- Không lưu thông tin thẻ thô nên ngăn lộ dữ liệu thẻ thanh toán.\n- Vẫn cần cơ chế thu hồi phiên ngắn hạn và xác thực bước hai cho giao dịch lớn.", source_chunk_ids=[cids[2]]),
        ]
        cursor = {"idx": 0}
        def _serve_valid_batches(project, profile_data, chunks, target_count=5, existing_questions=None):
            start = cursor["idx"]
            batch = valid_12_pool[start : start + target_count]
            cursor["idx"] = start + len(batch)
            return batch

        question_generator_service._preserved_candidates.clear()
        question_generator_service._call_ollama_generate_questions = _serve_valid_batches

        # Step 1: Create practice session as owner
        res_create = client.post(
            f"/api/projects/{project.id}/practice/sessions",
            headers=headers_s1,
            json={"mode": "question_answer", "target_questions": 12},
        )
        assert res_create.status_code == 201, f"Failed to create session: {res_create.text}"
        data_create = res_create.json()
        session_id = data_create["id"]
        assert data_create["project_id"] == project.id
        assert data_create["mode"] == "question_answer"
        assert data_create["status"] == "in_progress"
        assert len(data_create["questions"]) == 12
        assert data_create["questions"][0]["order_index"] == 1
        assert len(data_create["questions"][0]["expected_answer_outline"]) > 0
        print(f"PASS: Session #{session_id} created with {len(data_create['questions'])} questions.")

        # Step 2: List sessions for project
        res_list = client.get(
            f"/api/projects/{project.id}/practice/sessions",
            headers=headers_s1,
        )
        assert res_list.status_code == 200
        list_data = res_list.json()
        assert len(list_data) == 1
        assert list_data[0]["id"] == session_id
        assert list_data[0]["total_questions"] == 12
        assert list_data[0]["answered_questions"] == 0
        print(f"PASS: GET /projects/{project.id}/practice/sessions returned {len(list_data)} session(s).")

        # Step 3: Get session detail
        res_detail = client.get(
            f"/api/practice/sessions/{session_id}",
            headers=headers_s1,
        )
        assert res_detail.status_code == 200
        detail_data = res_detail.json()
        assert detail_data["id"] == session_id
        assert len(detail_data["questions"]) == 12
        assert detail_data["questions"][0]["is_answered"] is False
        print("PASS: GET /practice/sessions/{id} returned full session detail and questions.")

        # Step 4: Update session status to 'completed'
        res_status = client.patch(
            f"/api/practice/sessions/{session_id}/status",
            headers=headers_s1,
            json={"status": "completed"},
        )
        assert res_status.status_code == 200
        status_data = res_status.json()
        assert status_data["status"] == "completed"
        assert status_data["ended_at"] is not None
        print("PASS: PATCH /practice/sessions/{id}/status successfully marked session as completed.")

        # Step 5: Test Security - Unauthorized user access (s2)
        res_forbid_create = client.post(
            f"/api/projects/{project.id}/practice/sessions",
            headers=headers_s2,
            json={"mode": "question_answer", "target_questions": 12},
        )
        assert res_forbid_create.status_code == 403
        print("PASS: Access control blocked unauthorized session creation (403 Forbidden).")

        res_forbid_get = client.get(
            f"/api/practice/sessions/{session_id}",
            headers=headers_s2,
        )
        assert res_forbid_get.status_code == 403
        print("PASS: Access control blocked unauthorized session detail view (403 Forbidden).")

        # Step 6: Test 404 for non-existent session
        res_nf = client.get(
            "/api/practice/sessions/99999",
            headers=headers_s1,
        )
        assert res_nf.status_code == 404
        print("PASS: Non-existent session returned 404 Not Found.")

    finally:
        question_generator_service._call_ollama_generate_questions = orig_call
        embedding_service.embed_batch = orig_embed
        db.close()


if __name__ == "__main__":
    print("==================================================")
    print("RUNNING STEP 7.2 TESTS: PRACTICE SESSION API & REPO")
    print("==================================================")
    test_practice_session_lifecycle()
    print("\n==================================================")
    print(" ALL STEP 7.2 PRACTICE SESSION TESTS PASSED!")
    print("==================================================")
