"""Fast offline unit tests for streamlined QuestionGeneratorService (Hướng A)."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.schemas.question import QuestionDifficulty
from app.services.embedding_service import embedding_service
from app.services.question_generator import (
    QuestionGenerationError,
    QuestionGeneratorService,
)


def _make_chunks(count: int = 16):
    topics = [
        ("Chương 1: Tổng quan", "Hệ thống quản lý học vụ trực tuyến hỗ trợ đăng ký tín chỉ và theo dõi điểm số cho sinh viên đại học."),
        ("Chương 1: Phạm vi", "Phạm vi đồ án bao gồm cổng sinh viên, cổng giảng viên cố vấn và phân hệ quản trị đào tạo."),
        ("Chương 2: Kiến trúc", "Kiến trúc microservices phân tách dịch vụ xác thực JWT, dịch vụ học phần FastAPI và giao diện Next.js."),
        ("Chương 2: Cơ sở dữ liệu", "Cơ sở dữ liệu PostgreSQL chuẩn hóa 3NF dùng khóa giao dịch ACID để tránh xung đột đăng ký lớp học phần."),
        ("Chương 2: Lưu trữ tệp", "Tài liệu biểu mẫu và bảng điểm xuất PDF được lưu trữ an toàn trên dịch vụ AWS S3 có phân quyền truy cập."),
        ("Chương 3: Bộ nhớ đệm", "Redis được dùng làm bộ nhớ đệm danh sách môn mở giúp giảm 65% truy vấn đọc vào cơ sở dữ liệu chính."),
        ("Chương 3: Tìm kiếm", "Cơ chế lập chỉ mục toàn văn kết hợp lọc theo khoa và học kỳ rút ngắn thời gian tra cứu môn học dưới 80 ms."),
        ("Chương 3: Hàng đợi", "Hàng đợi bất đồng bộ xử lý gửi email xác nhận đăng ký và sinh báo cáo thống kê cuối kỳ không chặn giao diện."),
        ("Chương 4: Bảo mật", "Hệ thống áp dụng phân quyền RBAC ba vai trò, mã hóa mật khẩu bcrypt và giới hạn tần suất gọi API chống brute-force."),
        ("Chương 4: Kiểm thử tải", "Kiểm thử tải với 200 sinh viên đăng ký đồng thời đạt thời gian phản hồi trung bình 185 ms và tỷ lệ lỗi 0%."),
        ("Chương 4: Kiểm thử tích hợp", "Bộ kiểm thử tự động bao phủ 42 kịch bản nghiệp vụ đăng ký, hủy học phần và kiểm tra điều kiện tiên quyết."),
        ("Chương 5: Hạn chế", "Hạn chế hiện tại là chưa hỗ trợ đồng bộ trực tiếp với hệ thống kế toán học phí và chưa thử nghiệm cụm đa máy chủ."),
        ("Chương 5: Giám sát", "Hệ thống thu thập nhật ký truy vấn chậm và cảnh báo mức sử dụng CPU bộ nhớ qua bảng điều khiển vận hành."),
        ("Chương 5: Triển khai", "Toàn bộ dịch vụ đóng gói bằng Docker Compose có cấu hình sao lưu cơ sở dữ liệu tự động mỗi ngày."),
        ("Chương 6: Đánh giá người dùng", "Khảo sát 35 sinh viên dùng thử cho điểm hài lòng trung bình 4.4/5 về tốc độ thao tác trên điện thoại."),
        ("Chương 6: Hướng phát triển", "Hướng phát triển tiếp theo bổ sung gợi ý lộ trình học tập cá nhân hóa và ứng dụng di động thông báo lịch thi."),
    ]
    chunks = []
    for i in range(count):
        title, text = topics[i % len(topics)]
        full_text = f"{text} Chi tiết kỹ thuật phần {i + 1} trình bày rõ luồng xử lý, đánh giá hiệu năng và thiết kế triển khai."
        chunks.append(
            SimpleNamespace(
                id=100 + i,
                document_id=1,
                chunk_index=i,
                section_title=title,
                page_number=i + 1,
                text=full_text,
                embedding=embedding_service._fallback_embedding(full_text),
            )
        )
    return chunks


_DISTINCT_QUESTIONS = [
    "Em hãy nêu mục tiêu cốt lõi của hệ thống quản lý học vụ trực tuyến trong việc đăng ký tín chỉ và theo dõi điểm số?",
    "Phạm vi triển khai giữa cổng sinh viên, cổng giảng viên cố vấn và phân hệ quản trị đào tạo được phân định ra sao?",
    "Em hãy trình bày cách tách dịch vụ xác thực JWT, dịch vụ học phần FastAPI và giao diện Next.js trong kiến trúc microservices?",
    "Cơ chế chuẩn hóa 3NF và khóa giao dịch ACID trên PostgreSQL giúp ngăn xung đột đăng ký lớp học phần như thế nào?",
    "Quy trình lưu trữ biểu mẫu và bảng điểm PDF trên dịch vụ AWS S3 kiểm soát quyền truy cập bằng cơ chế nào?",
    "Vì sao việc dùng Redis làm bộ nhớ đệm cho danh sách môn mở lại giúp giảm tới 65% lượt đọc cơ sở dữ liệu chính?",
    "Cơ chế lập chỉ mục toàn văn kết hợp lọc theo khoa và học kỳ tối ưu thời gian tra cứu dưới 80 ms bằng cách nào?",
    "Luồng hàng đợi bất đồng bộ xử lý gửi email xác nhận và xuất báo cáo cuối kỳ tránh chặn giao diện ra sao?",
    "Sự kết hợp giữa phân quyền RBAC ba vai trò, băm mật khẩu bcrypt và giới hạn tần suất API phòng ngừa tấn công brute-force thế nào?",
    "Từ kết quả kiểm thử tải 200 sinh viên đồng thời đạt 185 ms và 0% lỗi, kịch bản nào vẫn cần đo kiểm thêm khi mở đăng ký toàn trường?",
    "42 kịch bản kiểm thử tích hợp tự động hiện tại xử lý rủi ro kiểm tra điều kiện tiên quyết khi sinh viên vừa đăng ký vừa hủy học phần ra sao?",
    "Hạn chế chưa đồng bộ với hệ thống kế toán học phí và chưa chạy cụm đa máy chủ tạo ra rủi ro vận hành nào nếu trường mở rộng quy mô?",
    "Nếu nhật ký truy vấn chậm phát hiện điểm nghẽn CPU đột biến vào giờ cao điểm đăng ký, hướng xử lý và tối ưu kiến trúc của em là gì?",
    "Đánh đổi kỹ thuật giữa triển khai bằng Docker Compose sao lưu hằng ngày so với nền tảng điều phối cụm lớn hơn nằm ở đâu?",
    "Dựa trên khảo sát 35 sinh viên đạt 4.4/5 trên di động, điểm yếu trải nghiệm nào còn tồn tại và cần cải thiện trước khi vận hành thật?",
    "Khi mở rộng thêm gợi ý lộ trình học tập cá nhân hóa và ứng dụng thông báo lịch thi, kiến trúc dữ liệu hiện tại cần thay đổi điều gì?",
]


def _make_raw_item(slot, difficulty: str, idx: int) -> dict:
    chunk_pos = (slot.chunk.id - 100) % len(_DISTINCT_QUESTIONS)
    snippet = slot.excerpt[:90]
    return {
        "source_ref": slot.ref,
        "question_text": _DISTINCT_QUESTIONS[chunk_pos],
        "difficulty": difficulty,
        "topic_competency": slot.chunk.section_title,
        "expected_answer_outline": [
            f"Bám sát nội dung: {snippet}",
            f"Phân tích rõ cơ sở kỹ thuật và đánh giá thực tế tại {slot.chunk.section_title}",
        ],
    }


def _run_with_mocked_deps(svc, project, chunks, mock_ollama):
    orig_embed = embedding_service.embed_batch
    embedding_service.embed_batch = lambda texts, batch_size=16: [
        embedding_service._fallback_embedding(t) for t in texts
    ]
    try:
        with (
            patch("app.services.question_generator.project_repo.get_by_id", return_value=project),
            patch("app.services.question_generator.chunk_repo.get_active_chunks_by_project", return_value=chunks),
            patch("app.services.question_generator.knowledge_profile_repo.get_by_project_id", return_value=None),
            patch.object(svc, "_call_ollama_generate_questions", side_effect=mock_ollama),
        ):
            return svc.generate_questions_for_project(MagicMock(), project_id=project.id, target_count=12)
    finally:
        embedding_service.embed_batch = orig_embed


def test_passage_selection_filters_boilerplate():
    svc = QuestionGeneratorService()
    boilerplate = [
        SimpleNamespace(id=1, document_id=1, chunk_index=0, section_title="Mục lục", page_number=1, text="Chương 1 ........ 5 Chương 2 ........ 15", embedding=None),
        SimpleNamespace(id=2, document_id=1, chunk_index=1, section_title="Tài liệu tham khảo", page_number=60, text="1. Author A, 2024. 2. Author B, 2025. " * 6, embedding=None),
        SimpleNamespace(id=3, document_id=1, chunk_index=2, section_title="Ngắn", page_number=2, text="Quá ngắn.", embedding=None),
    ]
    good = _make_chunks(14)
    primary, backup = svc._select_passage_slots(boilerplate + good, desired_count=12, exclude_chunk_ids=set())
    assert len(primary) == 12
    selected_ids = {s.chunk.id for s in primary}
    assert len(selected_ids) == 12
    assert not ({1, 2, 3} & selected_ids)
    assert len(backup) == 2
    print("PASS: test_passage_selection_filters_boilerplate")


def test_two_batches_accept_5_4_3_immediately():
    """Screenshot regression: 5 Easy / 4 Medium / 3 Hard MUST succeed in 2 calls with 0 top-up."""
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=10, student_id=7, title="Hệ thống Quản lý Học vụ Trực tuyến")
    chunks = _make_chunks(16)
    calls = []

    def mock_ollama(project, profile_data, slots, tier_plan, existing_questions):
        calls.append((len(slots), dict(tier_plan)))
        if len(calls) == 1:
            diffs = ["easy", "easy", "easy", "easy", "easy", "medium"]
        else:
            diffs = ["medium", "medium", "medium", "hard", "hard", "hard"]
        return [_make_raw_item(s, d, len(calls) * 10 + i) for i, (s, d) in enumerate(zip(slots, diffs))]

    qset = _run_with_mocked_deps(svc, project, chunks, mock_ollama)
    assert len(calls) == 2, f"Expected exactly 2 LLM calls, got {len(calls)}"
    assert qset.total_questions == 12
    assert (qset.easy_count, qset.medium_count, qset.hard_count) == (5, 4, 3)
    # Ordered Easy -> Medium -> Hard
    order = [q.difficulty for q in qset.questions]
    assert order == (
        [QuestionDifficulty.EASY] * 5
        + [QuestionDifficulty.MEDIUM] * 4
        + [QuestionDifficulty.HARD] * 3
    )
    assert all(len(q.source_chunk_ids) >= 1 for q in qset.questions)
    print("PASS: test_two_batches_accept_5_4_3_immediately")


def test_topup_fills_single_missing_hard_tier():
    """If 2 batches produce (5, 5, 1), 1 targeted top-up completes (5, 5, 2) = 12."""
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=11, student_id=7, title="Hệ thống Quản lý Học vụ")
    chunks = _make_chunks(16)
    calls = []

    def mock_ollama(project, profile_data, slots, tier_plan, existing_questions):
        calls.append(dict(tier_plan))
        if len(calls) == 1:
            diffs = ["easy"] * 5 + ["medium"]
        elif len(calls) == 2:
            # Drop 1 item (only 5 returned) -> total (5, 5, 1)
            diffs = ["medium"] * 4 + ["hard"]
            return [_make_raw_item(s, d, 20 + i) for i, (s, d) in enumerate(zip(slots[:5], diffs))]
        else:
            # Top-up specifically requested Hard
            assert tier_plan[QuestionDifficulty.HARD] >= 1
            return [_make_raw_item(s, "hard", 30 + i) for i, s in enumerate(slots)]
        return [_make_raw_item(s, d, 10 + i) for i, (s, d) in enumerate(zip(slots, diffs))]

    qset = _run_with_mocked_deps(svc, project, chunks, mock_ollama)
    assert len(calls) == 3
    assert qset.total_questions == 12
    assert qset.hard_count >= 2
    print("PASS: test_topup_fills_single_missing_hard_tier")


def test_hygiene_and_minimal_difficulty_guardrail():
    svc = QuestionGeneratorService()
    # Clean prefix & trailing question mark, including "Theo đoạn trích S2, " in question & outline
    assert svc._clean_question_text("Câu 1: Vì sao dùng AWS S3") == "Vì sao dùng AWS S3?"
    assert (
        svc._clean_question_text("Theo đoạn trích S2, hệ thống ứng dụng dựa trên những công nghệ nào?")
        == "Hệ thống ứng dụng dựa trên những công nghệ nào?"
    )
    cleaned_outline = svc._format_outline([
        "Trong đoạn S1, giải thích cơ chế lưu trữ đối tượng trên AWS S3.",
        "Theo nguồn [S2]: nêu cách phân quyền truy cập tệp PDF.",
    ])
    assert "S1" not in cleaned_outline and "[S2]" not in cleaned_outline and "AWS S3" in cleaned_outline
    assert svc._passes_hygiene(
        svc._clean_question_text("Theo đoạn trích S2, vì sao em chọn AWS S3 để lưu bảng điểm PDF?"),
        cleaned_outline,
    ) is True

    # Reject CJK & internal leaks, NEVER falsely reject AWS S3
    good_outline = "- Giải thích cơ chế lưu trữ đối tượng trên AWS S3.\n- Nêu cách phân quyền truy cập tệp PDF."
    assert svc._passes_hygiene("Vì sao em lựa chọn dịch vụ AWS S3 để lưu trữ bảng điểm PDF?", good_outline) is True
    assert svc._passes_hygiene("Câu hỏi có chữ 中文 trong nội dung bảo vệ đồ án?", good_outline) is False
    assert svc._passes_hygiene("Dựa theo chunk #4 em hãy trình bày kiến trúc hệ thống?", good_outline) is False
    assert svc._passes_hygiene("Theo [S2] em hãy giải thích cơ chế phân quyền RBAC?", good_outline) is False

    # Minimal difficulty guardrail respects LLM except blatant contradictions
    assert svc._normalize_difficulty("hard", "Hệ thống gồm những thành phần nào?") == QuestionDifficulty.EASY
    assert svc._normalize_difficulty("easy", "Đánh đổi kỹ thuật và rủi ro lớn nhất của kiến trúc này là gì?") == QuestionDifficulty.MEDIUM
    assert svc._normalize_difficulty("medium", "Em hãy giải thích cơ chế lưu bộ nhớ đệm Redis trong đồ án?") == QuestionDifficulty.MEDIUM
    assert svc._normalize_difficulty("hard", "Vì sao em chọn PostgreSQL thay vì MongoDB cho bài toán đăng ký tín chỉ?") == QuestionDifficulty.HARD
    print("PASS: test_hygiene_and_minimal_difficulty_guardrail")


def test_json_parser_recovers_truncated_output():
    truncated = (
        '```json\n{"questions": ['
        '{"source_ref": "S1", "question_text": "Câu hỏi 1 hợp lệ về kiến trúc hệ thống?", "difficulty": "easy", "topic_competency": "Kiến trúc", "expected_answer_outline": ["Ý 1 dài đủ chuẩn", "Ý 2 dài đủ chuẩn"]},'
        '{"source_ref": "S2", "question_text": "Câu bị cắt dở giữa chừ'
    )
    items = QuestionGeneratorService._parse_llm_items(truncated)
    assert len(items) == 1
    assert items[0]["source_ref"] == "S1"
    print("PASS: test_json_parser_recovers_truncated_output")


def test_transient_timeout_preserves_draft_and_resumes():
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=12, student_id=8, title="Hệ thống Quản lý Học vụ")
    chunks = _make_chunks(16)

    # Attempt 1: Batch 1 succeeds (6 items), Batch 2 times out -> 503 with verified=6 & can_resume=True
    attempt1_calls = 0

    def mock_fail_batch2(project, profile_data, slots, tier_plan, existing_questions):
        nonlocal attempt1_calls
        attempt1_calls += 1
        if attempt1_calls == 1:
            diffs = ["easy", "easy", "easy", "medium", "medium", "medium"]
            return [_make_raw_item(s, d, i) for i, (s, d) in enumerate(zip(slots, diffs))]
        raise httpx.ReadTimeout("Simulated Ollama timeout on batch 2")

    try:
        _run_with_mocked_deps(svc, project, chunks, mock_fail_batch2)
        raise AssertionError("Expected QuestionGenerationError (503)")
    except QuestionGenerationError as err:
        assert err.status_code == 503
        assert err.error_code == "ollama_unavailable"
        assert err.verified == 6
        assert err.can_resume is True

    # Attempt 2 (Resume): finishes remaining 6 items in 1 call and clears draft!
    attempt2_calls = 0

    def mock_resume(project, profile_data, slots, tier_plan, existing_questions):
        nonlocal attempt2_calls
        attempt2_calls += 1
        diffs = ["medium", "medium", "hard", "hard", "hard", "hard"][: len(slots)]
        return [_make_raw_item(s, d, 100 + i) for i, (s, d) in enumerate(zip(slots, diffs))]

    qset = _run_with_mocked_deps(svc, project, chunks, mock_resume)
    assert attempt2_calls == 1
    assert qset.total_questions == 12
    assert len(svc._preserved_candidates) == 0
    print("PASS: test_transient_timeout_preserves_draft_and_resumes")


def test_allow_fallback_returns_12_questions():
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=13, student_id=8, title="Đề tài AI")
    chunks = _make_chunks(4)
    with (
        patch("app.services.question_generator.project_repo.get_by_id", return_value=project),
        patch("app.services.question_generator.chunk_repo.get_active_chunks_by_project", return_value=chunks),
    ):
        qset = svc.generate_questions_for_project(MagicMock(), project_id=13, target_count=12, allow_fallback=True)
    assert qset.total_questions == 12
    assert (qset.easy_count, qset.medium_count, qset.hard_count) == (3, 5, 4)
    print("PASS: test_allow_fallback_returns_12_questions")


def test_boilerplate_never_reinjected_in_primary_or_backup():
    """2 clean chunks + 1 bibliography chunk requesting 3 slots must NEVER re-inject bibliography."""
    svc = QuestionGeneratorService()
    clean_chunks = _make_chunks(2)
    bib_chunk = SimpleNamespace(
        id=999,
        document_id=1,
        chunk_index=2,
        section_title="Tài liệu tham khảo",
        page_number=50,
        text="[1] Bootstrap Documentation, 2025. https://getbootstrap.com [2] Steve Krug, Don't Make Me Think, 3rd Edition, 2014.",
        embedding=None,
    )
    cam_doan_chunk = SimpleNamespace(
        id=998,
        document_id=1,
        chunk_index=3,
        section_title="Phần mở đầu",
        page_number=5,
        text="Em xin cam đoan đây là Đồ án tốt nghiệp của bản thân em, không sao chép lại của người khác. " * 3,
        embedding=None,
    )
    in_text_citation_chunk = SimpleNamespace(
        id=997,
        document_id=1,
        chunk_index=4,
        section_title="2.1 Kiến trúc hệ thống",
        page_number=15,
        text="[1] chỉ ra rằng kiến trúc phân tầng ba lớp giúp tách biệt giao diện, nghiệp vụ và dữ liệu để dễ bảo trì mở rộng hệ thống web thương mại điện tử.",
        embedding=None,
    )
    assert svc._is_boilerplate_chunk(bib_chunk) is True
    assert svc._is_boilerplate_chunk(cam_doan_chunk) is True
    assert svc._is_boilerplate_chunk(in_text_citation_chunk) is False

    # Primary branch with only 2 clean + 1 bibliography requesting 3 slots
    primary, backup = svc._select_passage_slots(
        clean_chunks + [bib_chunk, cam_doan_chunk], desired_count=3, exclude_chunk_ids=set()
    )
    assert len(primary) == 3
    assert all(s.chunk.id not in (999, 998) for s in primary)

    # Backup branch requesting 3 slots also never pulls in boilerplate
    taken = svc._take_backup_slots(
        backup_slots=backup,
        start_idx=0,
        count=3,
        fallback_chunks=clean_chunks + [bib_chunk, cam_doan_chunk],
        used_chunk_ids={clean_chunks[0].id},
    )
    assert len(taken) == 3
    assert all(s.chunk.id not in (999, 998) for s in taken)
    print("PASS: test_boilerplate_never_reinjected_in_primary_or_backup")


def test_a1_short_6_sources_reused_prompt_switches_angle_while_12_sources_stay_clean():
    """
    A1 (P1): With 6 short chunks, Batch 2 and resume slots preserve `reused_same_text=True`
    through reindexing (S1..S6) and inject concise tier-specific angle hints into the prompt,
    while >=12 distinct sources produce clean prompts with zero reuse hints.
    """
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=21, student_id=9, title="Hệ thống Đặt Lịch Khám Bệnh Trực Tuyến")

    # 1. 6 short chunks (each > 100 chars, < 600 chars -> alternate excerpt equals primary)
    short_6 = _make_chunks(6)
    primary_short, _ = svc._select_passage_slots(short_6, desired_count=12, exclude_chunk_ids=set())
    assert len(primary_short) == 12
    assert all(not s.reused_same_text for s in primary_short[:6])
    assert all(s.reused_same_text and s.reuse_pass == 1 for s in primary_short[6:12])

    batches_short = svc._plan_initial_batches(12, (0, 0, 0), primary_short)
    assert len(batches_short) == 2
    b1_slots, b1_plan = batches_short[0]
    b2_slots, b2_plan = batches_short[1]
    assert [s.ref for s in b2_slots] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert all(not s.reused_same_text for s in b1_slots)
    assert all(s.reused_same_text for s in b2_slots)

    _, b1_prompt = svc._build_generation_prompts(project, b1_slots, b1_plan)
    _, b2_prompt = svc._build_generation_prompts(project, b2_slots, b2_plan)
    assert "Góc hỏi yêu cầu" not in b1_prompt
    assert "Góc hỏi yêu cầu" in b2_prompt
    assert "mức Khó" in b2_prompt
    assert b1_prompt != b2_prompt

    # 2. Missing ONLY Hard tier on 6 already-used short chunks -> resume prompt injects Hard angle hints
    used_all_6 = {c.id for c in short_6}
    resume_hard_slots, _ = svc._select_passage_slots(short_6, desired_count=3, exclude_chunk_ids=used_all_6)
    assert len(resume_hard_slots) == 3
    assert all(s.reused_same_text for s in resume_hard_slots)
    hard_batches = svc._plan_initial_batches(12, (4, 6, 0), resume_hard_slots)
    assert len(hard_batches) == 1
    hb_slots, hb_plan = hard_batches[0]
    assert hb_plan[QuestionDifficulty.HARD] >= 2
    _, hard_prompt = svc._build_generation_prompts(project, hb_slots, hb_plan)
    assert "mức Khó" in hard_prompt
    assert "đánh đổi" in hard_prompt or "trade-off" in hard_prompt

    # 3. Document with >= 12 distinct chunks -> NO reuse hints in either batch
    long_14 = _make_chunks(14)
    primary_long, _ = svc._select_passage_slots(long_14, desired_count=12, exclude_chunk_ids=set())
    assert len(primary_long) == 12
    assert all(not s.reused_same_text for s in primary_long)
    batches_long = svc._plan_initial_batches(12, (0, 0, 0), primary_long)
    for slots_i, plan_i in batches_long:
        _, prompt_i = svc._build_generation_prompts(project, slots_i, plan_i)
        assert "Góc hỏi yêu cầu" not in prompt_i

    print("PASS: test_a1_short_6_sources_reused_prompt_switches_angle_while_12_sources_stay_clean")


def test_a1_short_6_sources_timeout_resume_and_clear_draft():
    """
    A1 (P1) end-to-end: On a 6-short-chunk document, Batch 2 times out leaving 6 valid
    questions in draft; resuming receives reused_same_text=True slots with Hard/Medium angle
    hints, completes 12/12 distinct questions, and clears the draft.
    """
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=22, student_id=9, title="Hệ thống Quản lý Học vụ Nhỏ")
    short_6 = _make_chunks(6)

    hard_angle_questions = [
        "Nếu lượng sinh viên đăng ký tín chỉ tăng gấp 10 lần vào đầu kỳ, hệ thống học vụ sẽ nghẽn ở đâu và xử lý ra sao?",
        "Đánh đổi giữa việc gộp chung và tách riêng cổng sinh viên, cổng cố vấn với phân hệ đào tạo là gì?",
        "Khi dịch vụ xác thực JWT bị trễ hoặc mất kết nối với FastAPI microservices, rủi ro và phương án dự phòng ra sao?",
        "Khóa giao dịch ACID trên PostgreSQL 3NF có thể gây deadlock khi nhiều sinh viên cùng đăng ký một lớp; em phòng ngừa thế nào?",
        "Khi lưu bảng điểm PDF trên AWS S3, lỗ hổng phân quyền hoặc rò rỉ đường dẫn tạm nào có thể xảy ra và cách khắc phục?",
        "Nếu bộ nhớ đệm Redis bị mất đồng bộ với cơ sở dữ liệu danh sách môn mở, em đảm bảo tính nhất quán dữ liệu bằng cách nào?",
    ]

    # Attempt 1: Batch 1 succeeds (6 Easy/Medium), Batch 2 times out -> 503 with 6 preserved
    call_idx = {"n": 0}

    def mock_attempt1(project, profile_data, slots, tier_plan, existing_questions):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            assert all(not s.reused_same_text for s in slots)
            diffs = ["easy", "easy", "easy", "medium", "medium", "medium"]
            return [_make_raw_item(s, d, i) for i, (s, d) in enumerate(zip(slots, diffs))]
        raise httpx.ReadTimeout("Simulated timeout on batch 2 of short doc")

    try:
        _run_with_mocked_deps(svc, project, short_6, mock_attempt1)
        raise AssertionError("Expected 503 timeout on Batch 2")
    except QuestionGenerationError as err:
        assert err.status_code == 503
        assert err.verified == 6
        assert err.can_resume is True

    # Attempt 2: Resume -> slots MUST carry reused_same_text=True and angle hints in prompt
    resume_prompts = []

    def mock_attempt2(project, profile_data, slots, tier_plan, existing_questions):
        assert all(s.reused_same_text for s in slots)
        _, user_prompt = svc._build_generation_prompts(project, slots, tier_plan)
        resume_prompts.append(user_prompt)
        diffs = ["medium", "medium", "hard", "hard", "hard", "hard"][: len(slots)]
        items = []
        for idx, (s, d) in enumerate(zip(slots, diffs)):
            chunk_pos = (s.chunk.id - 100) % len(hard_angle_questions)
            items.append(
                {
                    "source_ref": s.ref,
                    "question_text": hard_angle_questions[chunk_pos],
                    "difficulty": d,
                    "topic_competency": s.chunk.section_title,
                    "expected_answer_outline": [
                        f"Phân tích góc độ mới từ: {s.excerpt[:90]}",
                        f"Nêu rõ rủi ro kỹ thuật và phương án kiểm chứng cho {s.chunk.section_title}",
                    ],
                }
            )
        return items

    qset = _run_with_mocked_deps(svc, project, short_6, mock_attempt2)
    assert len(resume_prompts) == 1
    assert "Góc hỏi yêu cầu" in resume_prompts[0]
    assert qset.total_questions == 12
    assert qset.hard_count >= 2
    assert len(svc._preserved_candidates) == 0
    print("PASS: test_a1_short_6_sources_timeout_resume_and_clear_draft")


def test_a2_administrative_only_never_returns_and_short_tech_preserved():
    """
    A2 (P2):
    1. Purely administrative document (3 declarations) yields 0 primary & 0 backup slots and
       raises insufficient_document_substance (422) without calling Ollama.
    2. Clean chunks mixed with bibliography/cover/declaration keep in-text '[1] chỉ ra rằng...'
       while never returning boilerplate in primary or backup.
    3. Short technical chunks (< 100 chars, >= 30 chars) are retained when long chunks are absent,
       while administrative declarations remain excluded.
    """
    svc = QuestionGeneratorService()
    project = SimpleNamespace(id=23, student_id=9, title="Đề tài Kiểm thử A2")

    declarations_only = [
        SimpleNamespace(
            id=501 + i,
            document_id=1,
            chunk_index=i,
            section_title="Lời cam đoan",
            page_number=i + 1,
            text=f"Em xin cam đoan đây là công trình nghiên cứu độc lập của bản thân em (trang {i + 1}), không sao chép.",
            embedding=None,
        )
        for i in range(3)
    ]

    # 1. Purely administrative -> 0 primary, 0 backup, truthful 422 without invoking Ollama
    p_empty, b_empty = svc._select_passage_slots(declarations_only, desired_count=12, exclude_chunk_ids=set())
    assert p_empty == [] and b_empty == []
    backup_taken = svc._take_backup_slots([], 0, 6, declarations_only, set())
    assert backup_taken == []

    ollama_called = {"count": 0}

    def _should_not_be_called(*args, **kwargs):
        ollama_called["count"] += 1
        return []

    try:
        _run_with_mocked_deps(svc, project, declarations_only, _should_not_be_called)
        raise AssertionError("Expected insufficient_document_substance error")
    except QuestionGenerationError as err:
        assert err.status_code == 422
        assert err.error_code == "insufficient_document_substance"
        assert err.stop_reason == "insufficient_document_substance"
        assert err.can_resume is False
        assert ollama_called["count"] == 0

    # 2. Body in-text citation '[1] chỉ ra rằng...' preserved alongside bibliography exclusion
    in_text_cite = SimpleNamespace(
        id=601,
        document_id=1,
        chunk_index=0,
        section_title="Chương 2: Cơ sở lý thuyết",
        page_number=12,
        text="[1] chỉ ra rằng việc lập chỉ mục vector HNSW trong PostgreSQL giúp tăng tốc truy vấn ngữ nghĩa lên nhiều lần so với quét tuyến tính.",
        embedding=None,
    )
    bib_chunk = SimpleNamespace(
        id=602,
        document_id=1,
        chunk_index=1,
        section_title="Tài liệu tham khảo",
        page_number=65,
        text="[1] Malkov & Yashunin, HNSW Graphs, 2018. https://arxiv.org/abs/1603.09320 [2] Vaswani et al., Attention Is All You Need, 2017.",
        embedding=None,
    )
    p_mixed, b_mixed = svc._select_passage_slots(
        [in_text_cite, bib_chunk] + declarations_only, desired_count=4, exclude_chunk_ids=set()
    )
    assert len(p_mixed) == 4
    assert all(s.chunk.id == 601 for s in p_mixed)
    bk_mixed = svc._take_backup_slots(
        b_mixed, 0, 4, [in_text_cite, bib_chunk] + declarations_only, {601}
    )
    assert len(bk_mixed) == 4
    assert all(s.chunk.id == 601 for s in bk_mixed)

    # 3. Short technical snippets (< 100 chars, >= 30 chars) kept while declarations stay excluded
    short_tech = [
        SimpleNamespace(
            id=701,
            document_id=1,
            chunk_index=0,
            section_title="Kiến trúc",
            page_number=4,
            text="Backend FastAPI kết hợp PostgreSQL pgvector và Redis xử lý phản hồi 120ms.",
            embedding=None,
        ),
        SimpleNamespace(
            id=702,
            document_id=1,
            chunk_index=1,
            section_title="Thuật toán",
            page_number=5,
            text="Mô hình Faster-Whisper int8 nhận dạng tiếng Việt tối ưu trên laptop 16GB RAM.",
            embedding=None,
        ),
    ]
    assert all(len(c.text) < 100 for c in short_tech)
    p_short_tech, b_short_tech = svc._select_passage_slots(
        short_tech + declarations_only, desired_count=4, exclude_chunk_ids=set()
    )
    assert len(p_short_tech) == 4
    assert {s.chunk.id for s in p_short_tech} == {701, 702}
    bk_short_tech = svc._take_backup_slots(
        b_short_tech, 0, 4, short_tech + declarations_only, {701, 702}
    )
    assert len(bk_short_tech) == 4
    assert {s.chunk.id for s in bk_short_tech} == {701, 702}
    print("PASS: test_a2_administrative_only_never_returns_and_short_tech_preserved")


if __name__ == "__main__":
    test_passage_selection_filters_boilerplate()
    test_boilerplate_never_reinjected_in_primary_or_backup()
    test_two_batches_accept_5_4_3_immediately()
    test_topup_fills_single_missing_hard_tier()
    test_hygiene_and_minimal_difficulty_guardrail()
    test_json_parser_recovers_truncated_output()
    test_transient_timeout_preserves_draft_and_resumes()
    test_allow_fallback_returns_12_questions()
    test_a1_short_6_sources_reused_prompt_switches_angle_while_12_sources_stay_clean()
    test_a1_short_6_sources_timeout_resume_and_clear_draft()
    test_a2_administrative_only_never_returns_and_short_tech_preserved()
    print("ALL QUESTION GENERATOR TESTS PASSED!")
