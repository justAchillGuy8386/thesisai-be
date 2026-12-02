import json
import logging
import re
from typing import List, Optional, Dict, Any
import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.project import ThesisProject
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_profile import ProjectKnowledgeProfile
from app.schemas.question import (
    QuestionDifficulty,
    GeneratedQuestionItem,
    GeneratedQuestionSet,
)
from app.schemas.knowledge_profile import KnowledgeProfileData
from app.repositories.project_repo import project_repo
from app.repositories.chunk_repo import chunk_repo
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.services.knowledge_profile_service import knowledge_profile_service

logger = logging.getLogger(__name__)


class QuestionGeneratorService:
    """
    Service to generate balanced, academic graduation defense practice questions (12-15 questions)
    categorized into Easy, Medium, and Hard tiers, complete with expected answer outlines
    and grounded document chunk provenance.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 300.0,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.LLM_MODEL
        self.timeout = timeout_seconds

    def generate_questions_for_project(
        self,
        db: Session,
        project_id: int,
        target_count: int = 12,
    ) -> GeneratedQuestionSet:
        """
        Generates 12-14 defense questions for a thesis project based on its Knowledge Profile
        and representative document chunks.
        """
        project = project_repo.get_by_id(db, project_id)
        if not project:
            raise ValueError(f"Project #{project_id} không tồn tại.")

        # 1. Fetch active chunks
        active_chunks = chunk_repo.get_active_chunks_by_project(db, project_id)
        if not active_chunks:
            raise ValueError("Đề tài chưa có tài liệu nào được xử lý để sinh bộ câu hỏi.")

        # 2. Get or generate Knowledge Profile
        profile = knowledge_profile_repo.get_by_project_id(db, project_id)
        if not profile or profile.status != "ready" or not profile.profile_json:
            logger.info(f"Knowledge Profile for project {project_id} is not ready. Attempting to generate...")
            try:
                profile = knowledge_profile_service.generate_profile(db, project_id)
            except Exception as e:
                logger.warning(f"Failed to auto-generate Knowledge Profile: {e}")

        profile_data: Optional[KnowledgeProfileData] = None
        if profile and profile.profile_json:
            try:
                profile_data = KnowledgeProfileData(**profile.profile_json)
            except Exception as e:
                logger.warning(f"Error parsing profile JSON for project {project_id}: {e}")

        # 3. Select representative chunks for context & citation grounding
        sample_chunks = self._select_representative_chunks(active_chunks, max_chunks=12)

        # 4. Attempt LLM generation with fallback
        questions: List[GeneratedQuestionItem] = []
        try:
            questions = self._call_ollama_generate_questions(
                project=project,
                profile_data=profile_data,
                chunks=sample_chunks,
                target_count=target_count,
            )
        except Exception as e:
            logger.warning(f"Ollama question generation encountered error: {e}. Falling back to heuristic generator.")

        # 5. Deduplicate, balance difficulty quotas, and enforce strict Easy -> Medium -> Hard ordering
        heuristic_pool = self._build_heuristic_questions(
            project=project,
            profile_data=profile_data,
            chunks=sample_chunks,
            target_count=target_count,
        )

        if not questions or len(questions) < 6:
            logger.info(f"Using robust heuristic question generator for project #{project_id}.")
            questions = heuristic_pool
        else:
            questions = self._postprocess_questions(
                questions=questions,
                heuristic_pool=heuristic_pool,
                target_count=target_count,
            )

        # 6. Re-index orders contiguously and compile statistics
        for idx, q in enumerate(questions, start=1):
            q.order_index = idx

        easy_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.EASY)
        med_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.MEDIUM)
        hard_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.HARD)

        return GeneratedQuestionSet(
            project_id=project_id,
            questions=questions,
            total_questions=len(questions),
            easy_count=easy_cnt,
            medium_count=med_cnt,
            hard_count=hard_cnt,
        )

    def _is_non_substantive_chunk(self, chunk: DocumentChunk) -> bool:
        """
        Identify front-matter, table-of-contents, list-of-figures/tables, appendix captions,
        reference lists, or caption-only chunks that do not contain askable thesis content.
        """
        raw_text = (chunk.text or "").strip()
        clean_text = re.sub(r"\s+", " ", raw_text)
        if len(clean_text) < 120:
            return True

        text_lower = clean_text.lower()
        section_lower = (chunk.section_title or "").strip().lower()

        # 1. Explicit front/back-matter headings
        noise_sections = (
            "mục lục",
            "danh mục hình",
            "danh mục các hình",
            "danh mục bảng",
            "danh mục các bảng",
            "danh mục chữ viết tắt",
            "danh mục từ viết tắt",
            "danh mục ký hiệu",
            "lời cam đoan",
            "lời cảm ơn",
            "tài liệu tham khảo",
            "references",
            "phụ lục",
        )
        if any(ns in section_lower for ns in noise_sections):
            return True

        # 2. Dotted TOC leaders (".... 64")
        if len(re.findall(r"\.{4,}", clean_text)) >= 2:
            return True

        # 3. Dense list of figures / tables / diagrams (e.g. "Hình 2.11 ... 48 Hình 2.12 ... 49")
        fig_table_refs = re.findall(
            r"(?:hình|bảng|sơ đồ|biểu đồ)\s+(?:pl)?\d+(?:\.\d+)*",
            text_lower,
        )
        if len(fig_table_refs) >= 3:
            return True

        # 4. Cover page metadata (Page 1 institutional headers without substantive content)
        page_num = chunk.page_number or 0
        if page_num == 1 and len(clean_text) < 750:
            cover_markers = (
                "trường đại học",
                "đồ án tốt nghiệp",
                "khóa luận tốt nghiệp",
                "giảng viên hướng dẫn",
                "cộng hòa xã hội chủ nghĩa",
            )
            if sum(1 for m in cover_markers if m in text_lower) >= 2:
                return True

        # 5. Roman-numeral front-matter pages that mostly list schedule/abbreviations
        if re.fullmatch(r"[ivxlcdm]+", section_lower) and (
            "mục lục" in text_lower
            or "hình " in text_lower
            or "bảng " in text_lower
            or len(re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", clean_text)) >= 3
        ):
            return True

        return False

    def _score_chunk_askability(self, chunk: DocumentChunk) -> float:
        """
        Score a substantive chunk by how rich it is in defense-worthy evidence:
        design decisions, methods/algorithms, quantitative measurements, workflows, or limitations.
        Applicable across all academic disciplines.
        """
        text = re.sub(r"\s+", " ", (chunk.text or "").strip())
        text_lower = text.lower()
        section_lower = (chunk.section_title or "").lower()
        combined = f"{section_lower} {text_lower}"

        score = 0.0

        # Decisions, methodology & comparisons
        decision_terms = (
            "lựa chọn", "so sánh", "ưu điểm", "nhược điểm", "thay vì",
            "phương pháp", "thuật toán", "mô hình", "kiến trúc", "thiết kế",
            "phù hợp", "lý do", "đề xuất", "cơ sở lý thuyết",
        )
        score += min(3, sum(1 for t in decision_terms if t in combined)) * 1.2

        # Quantitative evidence, metrics, formulas, evaluations
        evidence_terms = (
            "kết quả", "kiểm thử", "thực nghiệm", "khảo sát", "đo lường",
            "thống kê", "hiệu năng", "thông lượng", "độ chính xác", "sai số",
            "mẫu", "chi phí", "tỷ lệ", "phần trăm", "đánh giá",
        )
        score += min(3, sum(1 for t in evidence_terms if t in combined)) * 1.4
        if re.search(r"\d+(?:[.,]\d+)?\s*(?:%|ms|req/s|giây|người|mẫu|bản ghi|mb|gb)", text_lower):
            score += 2.0
        if re.search(r"[a-zA-Z]'?\s*=\s*[^=\s]", text):
            score += 1.5

        # Mechanisms & core workflows
        mechanism_terms = (
            "quy trình", "luồng", "cơ chế", "xử lý", "bóc tách",
            "xác thực", "chuẩn hóa", "phân tích", "triển khai", "vận hành",
        )
        score += min(3, sum(1 for t in mechanism_terms if t in combined)) * 0.9

        # Scope, limitations, risks & conclusions
        limit_terms = (
            "hạn chế", "rủi ro", "khó khăn", "chưa ", "tồn tại",
            "giới hạn", "phạm vi", "hướng phát triển", "kết luận", "mục tiêu",
        )
        score += min(3, sum(1 for t in limit_terms if t in combined)) * 1.1

        # Prefer rich prose paragraphs over sparse fragments
        if 250 <= len(text) <= 1200:
            score += 1.0
        elif len(text) >= 180:
            score += 0.5

        return score

    def _select_representative_chunks(
        self,
        chunks: List[DocumentChunk],
        max_chunks: int = 12,
    ) -> List[DocumentChunk]:
        """
        Select an evenly stratified cross-section of substantive chunks spanning the entire
        document (from introduction through methods, implementation, results, and conclusion),
        filtering out TOC, list of figures/tables, cover pages, and caption-only noise.
        """
        if not chunks:
            return []

        # Ensure chronological document order
        ordered = sorted(
            chunks,
            key=lambda c: (
                c.page_number if c.page_number is not None else 10**9,
                c.chunk_index if c.chunk_index is not None else 10**9,
                c.id,
            ),
        )

        substantive = [c for c in ordered if not self._is_non_substantive_chunk(c)]
        # Graceful fallback for very tiny/short slide decks
        if len(substantive) < min(4, len(ordered)):
            substantive = [
                c for c in ordered if len(re.sub(r"\s+", " ", (c.text or "").strip())) >= 40
            ] or ordered

        if len(substantive) <= max_chunks:
            return substantive

        # Stratified sampling across max_chunks contiguous document slices
        total = len(substantive)
        selected: List[DocumentChunk] = []
        used_ids = set()
        used_pages = set()

        for slot in range(max_chunks):
            start_idx = (slot * total) // max_chunks
            end_idx = ((slot + 1) * total) // max_chunks
            if end_idx <= start_idx:
                end_idx = min(total, start_idx + 1)

            candidates = [c for c in substantive[start_idx:end_idx] if c.id not in used_ids]
            if not candidates:
                continue

            # Pick the most defense-worthy chunk in this slice, preferring unseen pages on close ties
            best = max(
                candidates,
                key=lambda c: (
                    self._score_chunk_askability(c)
                    + (0.6 if c.page_number is not None and c.page_number not in used_pages else 0.0),
                    len(c.text or ""),
                ),
            )
            selected.append(best)
            used_ids.add(best.id)
            if best.page_number is not None:
                used_pages.add(best.page_number)

        return selected

    def _call_ollama_generate_questions(
        self,
        project: ThesisProject,
        profile_data: Optional[KnowledgeProfileData],
        chunks: List[DocumentChunk],
        target_count: int = 12,
    ) -> List[GeneratedQuestionItem]:
        """Query local Ollama LLM to produce structured, diverse, difficulty-ordered question JSON."""
        easy_target = max(3, round(target_count * 0.25))
        hard_target = max(3, round(target_count * 0.33))
        medium_target = max(1, target_count - easy_target - hard_target)

        major_str = project.topic or "đào tạo Đại học"
        system_prompt = (
            f"Bạn là Chuyên gia Khảo thí của Hệ thống Luyện tập Bảo vệ Đồ Án / Khóa Luận Tốt Nghiệp chuyên ngành {major_str}.\n"
            f"Nhiệm vụ: Đọc kỹ CÁC ĐOẠN TRÍCH TÀI LIỆU (CHUNKS) trải dài từ đầu đến cuối đề tài để sinh bộ câu hỏi bảo vệ (mục tiêu {target_count} câu) "
            f"bám sát những gì tác giả THỰC SỰ đã làm, đã lựa chọn, đã mô tả, đã đo đạc hoặc tự thừa nhận hạn chế.\n"
            f"Xếp thứ tự độ khó tăng dần: khoảng {easy_target} câu 'easy' -> {medium_target} câu 'medium' -> {hard_target} câu 'hard'.\n\n"
            "6 KIỂU LẬP LUẬN HỘI ĐỒNG DÙNG CHUNG MỌI NGÀNH (CHỌN NỘI DUNG TỪ CHUNKS THẬT, KHÔNG ÉP HỎI CHỦ ĐỀ TÀI LIỆU KHÔNG CÓ):\n"
            "- Nhóm 'easy' (làm rõ bài toán & phạm vi): Bối cảnh thực tiễn, mục tiêu cốt lõi, đối tượng thụ hưởng hoặc ranh giới phạm vi được nêu trong tài liệu.\n"
            "- Nhóm 'medium' (kiểm tra quyết định & cơ chế thật):\n"
            "  + Căn cứ lựa chọn: Lý do chọn phương pháp, công cụ, thuật toán, mô hình hoặc thiết kế mẫu cụ thể có trong CHUNKS thay vì phương án khác.\n"
            "  + Cơ chế & quy trình: Cách vận hành, công thức, cấu trúc dữ liệu hoặc luồng xử lý cụ thể đã được mô tả trong CHUNKS.\n"
            "  + Bằng chứng & đo lường (chỉ hỏi nếu CHUNKS có kết quả/số liệu/khảo sát): Ý nghĩa của kết quả đo và cách thu thập dữ liệu.\n"
            "- Nhóm 'hard' (phản biện sâu & giới hạn bằng chứng):\n"
            "  + Giới hạn kết luận: Từ phạm vi mẫu, điều kiện thử nghiệm hoặc số liệu thực tế trong tài liệu, kết luận được đến đâu và cần đo thêm gì?\n"
            "  + Tình huống giả định & đánh đổi: Đặt giả định tường minh ('Nếu...', 'Giả sử...') gắn trực tiếp với cơ chế thật trong tài liệu, hoặc hỏi về hạn chế/rủi ro đã thừa nhận và hướng cải tiến.\n\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. TUYỆT ĐỐI KHÔNG BỊA TIỀN ĐỀ: Không mặc định tác giả đã làm kiểm thử, bảo mật, khảo sát hay đạt kết quả mà CHUNKS không hề nhắc tới. "
            "Nếu muốn hỏi vượt ra ngoài những gì tài liệu đã chứng minh, BẮT BUỘC diễn đạt rõ là tình huống giả định ('Nếu mở rộng...', 'Giả sử...').\n"
            "2. PHỦ ĐỀU TOÀN TÀI LIỆU: Khai thác đều các đoạn trích từ đầu đến cuối danh sách CHUNKS (cả phần giữa, cài đặt/thuật toán, kết quả và kết luận), tránh dồn nhiều câu vào cùng 1 chunk.\n"
            "3. KHÔNG LẶP CÂU TRẢ LỜI: Mỗi câu phải kiểm tra một vấn đề hoặc một loại bằng chứng khác nhau — sinh viên KHÔNG thể dùng cùng một câu trả lời cho 2 câu. "
            "Đa dạng cách mở đầu câu hỏi (không lặp quá 2 lần 'Bạn có thể...', 'Phân tích và đánh giá...'), xưng 'bạn' (tuyệt đối không xưng 'mình' hay 'tôi').\n"
            "4. Trường 'topic_competency': Cụm từ TIẾNG VIỆT ngắn gọn (2-5 từ) phản ánh ĐÚNG chủ đề của câu hỏi và dàn ý. "
            "Có thể có nhiều câu cùng chủ đề cốt lõi nếu chúng hỏi hai khía cạnh/bằng chứng khác nhau — KHÔNG gán nhãn sai chỉ để trông khác nhau.\n"
            "5. Trường 'expected_answer_outline' (BẮT BUỘC KHÔNG ĐƯỢC BỎ TRỐNG): Ghi 2-3 gạch đầu dòng (- Ý 1...\\n- Ý 2...) chỉ rõ luận điểm và dẫn chứng cụ thể cần nêu để trả lời câu đó.\n"
            "6. Trường 'source_chunk_ids': Mảng số nguyên chunk_id CÓ THẬT trong danh sách CHUNKS thực sự chứa nội dung liên quan trực tiếp đến câu hỏi đó.\n"
            f"7. TRẢ VỀ DUY NHẤT 1 ĐỐI TƯỢNG JSON có key 'questions' (mục tiêu {target_count} phần tử), đầy đủ mọi trường kể cả 'expected_answer_outline'. KHÔNG viết thêm chữ nào ngoài JSON.\n"
            "Định dạng JSON:\n"
            "{\n"
            '  "questions": [\n'
            '    {\n'
            '      "order_index": 1,\n'
            '      "question_text": "Từ phạm vi thực tế nêu trong báo cáo, ranh giới triển khai của đề tài được xác định như thế nào?",\n'
            '      "difficulty": "easy",\n'
            '      "topic_competency": "Phạm vi nghiên cứu",\n'
            '      "expected_answer_outline": "- Nêu rõ các hạng mục trọng tâm đã thực hiện.\\n- Chỉ rõ các nội dung nằm ngoài phạm vi và lý do giới hạn.",\n'
            '      "source_chunk_ids": [101],\n'
            '      "recommended_seconds": 120\n'
            '    }\n'
            '  ]\n'
            "}"
        )

        # Context builder
        context_parts = [
            f"=== THÔNG TIN ĐỀ TÀI ===",
            f"Tên đề tài: {project.title}",
            f"Chuyên ngành / Lĩnh vực: {project.topic or 'Chưa phân loại'}",
        ]

        if profile_data:
            context_parts.append("\n=== HỒ SƠ TRI THỨC ĐỒ ÁN (ĐÃ TỔNG HỢP) ===")
            context_parts.append(f"Tóm tắt: {profile_data.summary}")
            if profile_data.objectives:
                context_parts.append(f"Mục tiêu: {'; '.join(profile_data.objectives)}")
            if profile_data.methodology_and_tech:
                context_parts.append(f"Phương pháp & Công cụ: {'; '.join(profile_data.methodology_and_tech)}")
            if profile_data.defense_weaknesses:
                context_parts.append(f"Điểm yếu tiềm ẩn: {'; '.join(profile_data.defense_weaknesses)}")

        context_parts.append("\n=== CÁC ĐOẠN TRÍCH TÀI LIỆU CĂN CỨ (TRẢI ĐỀU TOÀN TÀI LIỆU) ===")
        valid_chunk_ids = set()
        for c in chunks:
            valid_chunk_ids.add(c.id)
            preview = re.sub(r"\s+", " ", (c.text or "").strip())[:360]
            context_parts.append(
                f"- [Chunk #{c.id} | Trang {c.page_number} | Mục: {c.section_title}]: {preview}"
            )

        user_content = (
            f"{chr(10).join(context_parts)}\n\n"
            f"Hãy đọc kỹ các CHUNKS từ đầu đến cuối và sinh tối đa {target_count} câu hỏi bảo vệ bám sát chi tiết có thật "
            f"(khoảng {easy_target} 'easy' -> {medium_target} 'medium' -> {hard_target} 'hard'). "
            f"Không bịa tiền đề ngoài tài liệu, mỗi câu trích đúng chunk_id tương ứng, dàn ý 'expected_answer_outline' (2-3 gạch đầu dòng) không được rỗng và không trùng lặp ý giữa các câu, dưới dạng JSON hợp lệ."
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "options": {
                "temperature": 0.65,
                "repeat_penalty": 1.1,
                "num_predict": 2800,
            },
        }

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            res_json = resp.json()
            raw_content = res_json.get("message", {}).get("content", "").strip()

        # Parse JSON from content
        parsed_data = self._extract_json(raw_content)
        if not parsed_data or "questions" not in parsed_data:
            logger.warning(f"LLM did not return 'questions' key. Raw output: {raw_content[:200]}")
            return []

        raw_questions = parsed_data.get("questions", [])
        validated_items: List[GeneratedQuestionItem] = []

        chunks_by_id = {c.id: c for c in chunks}
        for item in raw_questions:
            try:
                diff_str = str(item.get("difficulty", "medium")).lower().strip()
                if "easy" in diff_str or "dễ" in diff_str:
                    difficulty = QuestionDifficulty.EASY
                elif "hard" in diff_str or "khó" in diff_str or "cao" in diff_str:
                    difficulty = QuestionDifficulty.HARD
                else:
                    difficulty = QuestionDifficulty.MEDIUM

                # Sanitize source_chunk_ids against actual provided chunk IDs
                c_ids = item.get("source_chunk_ids", [])
                clean_chunk_ids = [
                    int(cid)
                    for cid in c_ids
                    if isinstance(cid, (int, str))
                    and str(cid).isdigit()
                    and (not valid_chunk_ids or int(cid) in valid_chunk_ids)
                ]
                if not clean_chunk_ids and chunks:
                    # Fallback proportionally across sample chunks by order
                    fallback_idx = len(validated_items) % len(chunks)
                    clean_chunk_ids = [chunks[fallback_idx].id]

                q_text = str(item.get("question_text") or "").strip()
                # Ensure clean academic phrasing: remove accidental informal self-reference
                q_text = re.sub(r"\b[Mm]ình (?:cần|muốn)\b", "Cần", q_text)

                raw_topic = str(item.get("topic_competency") or "").strip()
                topic_label = self._sanitize_topic_competency(raw_topic, q_text, difficulty)
                matched_chunks = [chunks_by_id[cid] for cid in clean_chunk_ids if cid in chunks_by_id]
                outline_text = self._extract_and_normalize_outline(
                    item=item,
                    question_text=q_text,
                    topic_competency=topic_label,
                    difficulty=difficulty,
                    matched_chunks=matched_chunks,
                )
                raw_order = item.get("order_index")
                order_idx = int(raw_order) if isinstance(raw_order, (int, str)) and str(raw_order).isdigit() else (len(validated_items) + 1)
                raw_secs = item.get("recommended_seconds")
                rec_secs = int(raw_secs) if isinstance(raw_secs, (int, str)) and str(raw_secs).isdigit() else 120

                q_item = GeneratedQuestionItem(
                    order_index=order_idx,
                    question_text=q_text,
                    difficulty=difficulty,
                    topic_competency=topic_label,
                    expected_answer_outline=outline_text,
                    source_chunk_ids=clean_chunk_ids,
                    recommended_seconds=rec_secs,
                )
                if q_item.question_text and len(q_item.question_text) > 10:
                    validated_items.append(q_item)
            except Exception as parse_err:
                logger.warning(f"Error parsing question item: {parse_err}")

        return validated_items

    def _sanitize_topic_competency(
        self,
        raw_topic: str,
        question_text: str,
        difficulty: QuestionDifficulty,
    ) -> str:
        """
        Validate LLM-provided topic_competency; replace placeholder IDs (e.g. Topic_Competency_01)
        or overly generic/empty values with an accurate Vietnamese topic derived from question_text.
        """
        cleaned = (raw_topic or "").strip()
        is_placeholder = (
            not cleaned
            or len(cleaned) < 3
            or len(cleaned) > 60
            or bool(re.search(r"topic[_\s-]*competency|chủ đề\s*\d+|nhãn chủ đề|<[^>]+>|^\d+$", cleaned, re.IGNORECASE))
        )
        if not is_placeholder:
            return cleaned

        q_lower = (question_text or "").lower()
        keyword_map = [
            (("bảo mật", "xác thực", "phân quyền", "mã hóa", "an toàn", "tuân thủ"), "An toàn & Bảo mật"),
            (("kiểm thử", "test", "kiểm chứng", "đo lường", "tiêu chí", "kpi"), "Kiểm thử & Kiểm chứng"),
            (("hiệu năng", "hiệu suất", "mở rộng", "chịu tải", "chi phí", "scalability"), "Hiệu năng & Mở rộng"),
            (("cơ sở dữ liệu", "mysql", "sql", "nosql", "dữ liệu", "khảo sát", "số liệu"), "Thiết kế & Xử lý dữ liệu"),
            (("kiến trúc", "mô hình", "mvc", "module", "thiết kế"), "Kiến trúc & Mô hình"),
            (("rủi ro", "ngoại lệ", "sự cố", "sai số", "biến động"), "Rủi ro & Xử lý ngoại lệ"),
            (("hạn chế", "điểm yếu", "phát triển", "nâng cấp", "cải tiến"), "Hạn chế & Hướng phát triển"),
            (("phạm vi", "giới hạn", "ranh giới"), "Phạm vi nghiên cứu"),
            (("mục tiêu", "cấp thiết", "bối cảnh", "đối tượng"), "Mục tiêu & Tính cấp thiết"),
            (("quy trình", "luồng", "nghiệp vụ", "thực nghiệm"), "Quy trình nghiệp vụ"),
            (("cloudinary", "phpmyadmin", "laravel", "framework", "công nghệ", "công cụ", "so sánh", "phương pháp"), "Phương pháp & Công cụ"),
        ]
        for keys, label in keyword_map:
            if any(k in q_lower for k in keys):
                return label

        if difficulty == QuestionDifficulty.EASY:
            return "Tổng quan đề tài"
        if difficulty == QuestionDifficulty.HARD:
            return "Phản biện & Đánh giá sâu"
        return "Nội dung chuyên môn"

    def _extract_and_normalize_outline(
        self,
        item: Dict[str, Any],
        question_text: str,
        topic_competency: str,
        difficulty: QuestionDifficulty,
        matched_chunks: List[DocumentChunk],
    ) -> str:
        """
        Extract expected_answer_outline (supporting key aliases & list values from small LLMs)
        and fall back to a concise, topic-aligned 3-bullet outline if the LLM omitted it.
        """
        raw_val = None
        for key in (
            "expected_answer_outline",
            "answer_outline",
            "expected_outline",
            "outline",
            "suggested_answer",
            "key_points",
            "expected_answer",
        ):
            val = item.get(key)
            if val is not None and val != "" and val != []:
                raw_val = val
                break

        outline_str = ""
        if isinstance(raw_val, list):
            lines = []
            for entry in raw_val:
                text = str(entry or "").strip().lstrip("-•* ").strip()
                if text:
                    lines.append(f"- {text}")
            outline_str = "\n".join(lines)
        elif isinstance(raw_val, str):
            normalized = raw_val.replace("\\n", "\n").strip()
            lines = [ln.strip() for ln in normalized.splitlines() if ln.strip()]
            if len(lines) > 1:
                outline_str = "\n".join(
                    ln if ln.startswith(("-", "•", "*")) else f"- {ln}" for ln in lines
                )
            elif lines:
                outline_str = lines[0]

        is_placeholder = (
            not outline_str
            or len(outline_str) < 20
            or bool(re.search(r"<[^>]+>|expected_answer_outline", outline_str, re.IGNORECASE))
        )
        if not is_placeholder:
            return outline_str

        # Fallback: generate a concise 3-bullet academic outline aligned to the question & matched chunk
        q_lower = (question_text or "").lower()
        chunk_hint = ""
        if matched_chunks:
            first = matched_chunks[0]
            parts = []
            if first.section_title:
                parts.append(f"mục '{first.section_title}'")
            if first.page_number:
                parts.append(f"trang/slide {first.page_number}")
            if parts:
                chunk_hint = f" (đối chiếu tài liệu tại {', '.join(parts)})"

        if any(k in q_lower for k in ("bảo mật", "xác thực", "phân quyền", "an toàn", "mã hóa", "tuân thủ")):
            return (
                f"- Trình bày cụ thể cơ chế bảo vệ, xác thực hoặc quy chuẩn an toàn đã áp dụng trong đề tài{chunk_hint}.\n"
                "- Giải thích cách ngăn chặn các mối đe dọa, truy cập trái phép hoặc sai lệch dữ liệu trọng yếu.\n"
                "- Nêu rõ cách kiểm chứng mức độ an toàn và điểm cần gia cố thêm trong thực tế."
            )
        if any(k in q_lower for k in ("kiểm thử", "kiểm chứng", "đo lường", "test", "khả thi")):
            return (
                f"- Nêu rõ phương pháp kiểm thử/kiểm chứng và bộ tiêu chí đánh giá đã sử dụng{chunk_hint}.\n"
                "- Trình bày số liệu kết quả thực nghiệm hoặc kịch bản kiểm tra tiêu biểu đã đạt được.\n"
                "- Nhận xét khách quan về độ tin cậy của kết quả và các trường hợp biên chưa bao phủ hết."
            )
        if any(k in q_lower for k in ("hiệu năng", "hiệu suất", "chi phí", "mở rộng", "chịu tải")):
            return (
                f"- Đánh giá hiệu năng, chi phí vận hành hoặc khả năng mở rộng dựa trên dữ liệu thực tế của đề tài{chunk_hint}.\n"
                "- Chỉ ra điểm nghẽn tiềm ẩn khi quy mô sử dụng hoặc tải dữ liệu tăng cao.\n"
                "- Đề xuất giải pháp tối ưu tài nguyên và phương án nâng cấp khả năng chịu tải."
            )
        if any(k in q_lower for k in ("cơ sở dữ liệu", "mysql", "dữ liệu", "số liệu", "chuẩn hóa", "toàn vẹn")):
            return (
                f"- Mô tả cấu trúc tổ chức dữ liệu, mối quan hệ chính và quy tắc đảm bảo tính toàn vẹn{chunk_hint}.\n"
                "- Giải thích lý do thiết kế mô hình dữ liệu phù hợp với bài toán nghiệp vụ và nhu cầu truy vấn.\n"
                "- Nêu cách xử lý bất thường, sao lưu hoặc tránh dư thừa/xung đột dữ liệu."
            )
        if any(k in q_lower for k in ("rủi ro", "ngoại lệ", "sự cố", "sai số")):
            return (
                f"- Chỉ rõ 1-2 tình huống rủi ro hoặc ngoại lệ nghiêm trọng nhất có thể phát sinh{chunk_hint}.\n"
                "- Trình bày cơ chế phát hiện sớm, cô lập lỗi và phương án khắc phục/phục hồi an toàn.\n"
                "- Đánh giá mức độ chủ động của giải pháp phòng ngừa hiện tại."
            )
        if any(k in q_lower for k in ("hạn chế", "điểm yếu", "phát triển", "nâng cấp", "cải tiến")):
            return (
                f"- Thẳng thắn chỉ ra 1-2 hạn chế cốt lõi mà đề tài chưa giải quyết triệt để{chunk_hint}.\n"
                "- Phân tích nguyên nhân khách quan (thời gian, nguồn lực, phạm vi dữ liệu).\n"
                "- Đề xuất lộ trình nâng cấp cụ thể, khả thi cho giai đoạn tiếp theo."
            )
        if any(k in q_lower for k in ("phạm vi", "giới hạn", "thiếu", "ranh giới")):
            return (
                f"- Xác định rõ ranh giới nghiên cứu/triển khai về đối tượng, chức năng và bối cảnh áp dụng{chunk_hint}.\n"
                "- Liệt kê các hạng mục trọng tâm đã hoàn thành đúng mục tiêu.\n"
                "- Nêu rõ các phần chưa thực hiện nằm ngoài phạm vi và lý do giới hạn."
            )
        if any(k in q_lower for k in ("bối cảnh", "cấp thiết", "mục tiêu", "thụ hưởng", "đối tượng")):
            return (
                f"- Trình bày bối cảnh thực tế và vấn đề tồn đọng thúc đẩy việc thực hiện đề tài{chunk_hint}.\n"
                "- Nêu rõ 2-3 mục tiêu cốt lõi và nhóm đối tượng trực tiếp hưởng lợi.\n"
                "- Khẳng định giá trị ứng dụng và ý nghĩa khoa học/thực tiễn của kết quả đạt được."
            )
        if any(k in q_lower for k in ("so sánh", "tại sao", "vì sao", "lựa chọn", "công cụ", "công nghệ", "phương pháp", "kiến trúc")):
            return (
                f"- Giải thích căn cứ lựa chọn phương pháp/công cụ hoặc kiến trúc dựa trên yêu cầu cốt lõi của đề tài{chunk_hint}.\n"
                "- So sánh ưu và nhược điểm so với 1-2 phương án thay thế phổ biến trong ngành.\n"
                "- Chứng minh sự phù hợp thông qua kết quả áp dụng thực tế trong báo cáo."
            )

        return (
            f"- Trả lời trực tiếp vào trọng tâm chủ đề '{topic_competency}' với dẫn chứng cụ thể từ đề tài{chunk_hint}.\n"
            "- Phân tích rõ cơ chế/quy trình thực hiện và lý do lựa chọn phương án của bạn.\n"
            "- Đánh giá ngắn gọn ưu điểm đạt được cùng lưu ý quan trọng khi áp dụng thực tế."
        )

    def _question_content_tokens(self, text: str) -> set:
        """Extract normalized meaningful words from a question for near-duplicate detection."""
        core_text = (text or "").lower()
        # Strip parenthetical example lists "(ví dụ: ...)" while keeping technical acronyms like "(ORM)", "(API)"
        core_text = re.sub(r"\(\s*(?:ví dụ|vd|chẳng hạn|bao gồm)[^)]*\)", " ", core_text)
        # Strip common boilerplate question-opener phrases without corrupting nouns like "mô hình" / "quy trình"
        boilerplate_phrases = (
            "bạn có thể", "trình bày", "mô tả", "giải thích", "cho biết",
            "như thế nào", "ra sao", "phân tích", "đánh giá", "tổng hợp",
            "sử dụng", "cụ thể", "vui lòng", "chia sẻ",
            "lý do gì", "lý do tại sao", "tại sao", "vì sao", "thúc đẩy",
            "lựa chọn", "dựa trên", "trong dự án", "trong giải pháp",
            "trong ứng dụng", "hệ thống ứng dụng",
        )
        for phrase in boilerplate_phrases:
            core_text = core_text.replace(phrase, " ")

        stopwords = {
            "bạn", "có", "thể", "hãy", "và", "về", "việc", "các", "những", "của",
            "trong", "hệ", "thống", "đề", "tài", "đồ", "án", "này", "là", "gì",
            "được", "đã", "để", "một", "cách", "rõ", "hơn", "tại", "vì", "khi",
            "với", "từ", "đến", "làm", "nêu", "chọn", "giải", "pháp", "dự", "ứng", "dụng",
        }
        tokens = re.findall(r"\w{2,}", core_text)
        return {t for t in tokens if t not in stopwords}

    def _is_near_duplicate(
        self,
        candidate_text: str,
        existing_token_sets: List[set],
        jaccard_threshold: float = 0.55,
        overlap_threshold: float = 0.78,
    ) -> bool:
        """
        Return True if candidate question has high lexical overlap with an existing question.
        Uses both Jaccard similarity and Szymkiewicz-Simpson overlap coefficient so that
        parenthetical/extended variations and short subset paraphrases are also caught
        without false-positiving on distinct questions sharing a domain term.
        """
        cand_tokens = self._question_content_tokens(candidate_text)
        if not cand_tokens:
            return False
        for existing in existing_token_sets:
            if not existing:
                continue
            intersection = len(cand_tokens & existing)
            union = len(cand_tokens | existing)
            min_len = min(len(cand_tokens), len(existing))
            if union > 0 and (intersection / union) >= jaccard_threshold:
                return True
            if min_len >= 4 and (intersection / min_len) >= overlap_threshold:
                return True
            if 2 <= min_len <= 3 and intersection == min_len:
                return True
        return False

    def _postprocess_questions(
        self,
        questions: List[GeneratedQuestionItem],
        heuristic_pool: List[GeneratedQuestionItem],
        target_count: int = 12,
    ) -> List[GeneratedQuestionItem]:
        """
        1. Remove near-duplicate questions within the same session.
        2. Enforce balanced difficulty quotas (e.g., 3 Easy, 5 Medium, 4 Hard for 12 questions)
           by topping up under-represented tiers from the universal heuristic pool if needed.
        3. Strictly sort Easy -> Medium -> Hard before contiguous re-indexing.
        """
        # Step 1: Deduplicate LLM questions
        deduped: List[GeneratedQuestionItem] = []
        seen_token_sets: List[set] = []
        for q in questions:
            if not self._is_near_duplicate(q.question_text, seen_token_sets):
                deduped.append(q)
                seen_token_sets.append(self._question_content_tokens(q.question_text))

        # Step 2: Bucket by difficulty
        buckets: Dict[QuestionDifficulty, List[GeneratedQuestionItem]] = {
            QuestionDifficulty.EASY: [],
            QuestionDifficulty.MEDIUM: [],
            QuestionDifficulty.HARD: [],
        }
        for q in deduped:
            buckets[q.difficulty].append(q)

        # Ideal targets & minimum floors (for 12 -> targets 3/5/4, mins 3/4/3)
        easy_target = max(1, round(target_count * 0.25))
        hard_target = max(1, round(target_count * 0.33))
        med_target = max(1, target_count - easy_target - hard_target)

        min_easy = easy_target
        min_hard = max(1, round(target_count * 0.25))
        min_med = max(1, min(med_target, target_count - min_easy - hard_target))

        # Top up any under-represented tier from the universal heuristic pool
        tier_mins = [
            (QuestionDifficulty.EASY, min_easy),
            (QuestionDifficulty.MEDIUM, min_med),
            (QuestionDifficulty.HARD, min_hard),
        ]
        for tier, min_needed in tier_mins:
            if len(buckets[tier]) < min_needed:
                for hq in heuristic_pool:
                    if hq.difficulty == tier and len(buckets[tier]) < min_needed:
                        if not self._is_near_duplicate(hq.question_text, seen_token_sets):
                            buckets[tier].append(hq)
                            seen_token_sets.append(self._question_content_tokens(hq.question_text))

        # Top up total count if deduplication left fewer than target_count
        total_now = sum(len(v) for v in buckets.values())
        if total_now < target_count:
            for hq in heuristic_pool:
                if total_now >= target_count:
                    break
                if not self._is_near_duplicate(hq.question_text, seen_token_sets):
                    buckets[hq.difficulty].append(hq)
                    seen_token_sets.append(self._question_content_tokens(hq.question_text))
                    total_now += 1

        # If over target_count, trim from the tier with the largest surplus over its target
        targets = {
            QuestionDifficulty.EASY: easy_target,
            QuestionDifficulty.MEDIUM: med_target,
            QuestionDifficulty.HARD: hard_target,
        }
        while sum(len(v) for v in buckets.values()) > target_count:
            trim_tier = max(
                (QuestionDifficulty.MEDIUM, QuestionDifficulty.HARD, QuestionDifficulty.EASY),
                key=lambda t: (len(buckets[t]) - targets[t], len(buckets[t])),
            )
            if buckets[trim_tier]:
                buckets[trim_tier].pop()
            else:
                break

        # Combine strictly Easy -> Medium -> Hard
        ordered = (
            buckets[QuestionDifficulty.EASY]
            + buckets[QuestionDifficulty.MEDIUM]
            + buckets[QuestionDifficulty.HARD]
        )

        # Final guaranteed sort: Easy (0) -> Medium (1) -> Hard (2)
        rank = {
            QuestionDifficulty.EASY: 0,
            QuestionDifficulty.MEDIUM: 1,
            QuestionDifficulty.HARD: 2,
        }
        ordered.sort(key=lambda item: rank.get(item.difficulty, 1))
        return ordered[:target_count]

    def _build_heuristic_questions(
        self,
        project: ThesisProject,
        profile_data: Optional[KnowledgeProfileData],
        chunks: List[DocumentChunk],
        target_count: int = 12,
    ) -> List[GeneratedQuestionItem]:
        """
        Guaranteed academic question set derived deterministically from project topic,
        knowledge profile, and grounded chunks.
        """
        title = project.title
        major = project.topic or "chuyên ngành"
        method_list = profile_data.methodology_and_tech if profile_data and profile_data.methodology_and_tech else []
        short_methods: List[str] = []
        for m in method_list[:3]:
            cleaned_m = m.strip().rstrip(".")
            if ":" in cleaned_m and len(cleaned_m) > 45:
                cleaned_m = cleaned_m.split(":", 1)[0].strip()
            if cleaned_m:
                short_methods.append(cleaned_m)
        method_str = (
            f"các phương pháp và công cụ cốt lõi ({', '.join(short_methods)})"
            if short_methods
            else "phương pháp luận và công cụ chuyên ngành đã lựa chọn"
        )
        weakness_list = profile_data.defense_weaknesses if profile_data and profile_data.defense_weaknesses else []
        weakness_str = (
            weakness_list[0].strip().rstrip(".")
            if weakness_list
            else "phạm vi dữ liệu khảo sát và điều kiện kiểm thử thực tế"
        )

        chunk_ids = [c.id for c in chunks]
        c_p1 = chunk_ids[:2] if len(chunk_ids) >= 2 else chunk_ids
        c_p2 = chunk_ids[2:5] if len(chunk_ids) >= 5 else chunk_ids
        c_p3 = chunk_ids[5:8] if len(chunk_ids) >= 8 else chunk_ids
        c_p4 = chunk_ids[8:] if len(chunk_ids) >= 9 else chunk_ids

        # 12 Universal Academic Defense Questions (Applicable to IT, Economics, Construction, Medicine, Social Sciences, etc.)
        templates = [
            # --- EASY (3 câu) ---
            {
                "difficulty": QuestionDifficulty.EASY,
                "topic": "Tổng quan & Tính cấp thiết",
                "text": f"Bạn hãy trình bày tóm tắt mục tiêu nghiên cứu và tính cấp thiết thực tiễn của đề tài '{title}' trong bối cảnh ngành {major}?",
                "outline": (
                    "- Nêu rõ bối cảnh thực tiễn và lý do lựa chọn nghiên cứu đề tài.\n"
                    "- Nêu 2-3 mục tiêu cốt lõi mà đề tài/sản phẩm hướng tới giải quyết.\n"
                    "- Khẳng định giá trị thực tiễn mang lại cho đối tượng thụ hưởng hoặc đơn vị ứng dụng."
                ),
                "chunks": c_p1,
            },
            {
                "difficulty": QuestionDifficulty.EASY,
                "topic": "Phạm vi & Đối tượng nghiên cứu",
                "text": "Phạm vi nghiên cứu của đề tài được giới hạn như thế nào? Những nội dung nào nằm trong phạm vi thực hiện và nội dung nào nằm ngoài phạm vi nghiên cứu?",
                "outline": (
                    "- Xác định rõ ranh giới nghiên cứu (không gian, thời gian, đối tượng khảo sát/thực nghiệm).\n"
                    "- Nêu các phần việc/nội dung trọng tâm đã hoàn thành tốt.\n"
                    "- Thẳng thắn chỉ ra các khía cạnh chưa thực hiện do giới hạn nguồn lực và thời gian."
                ),
                "chunks": c_p1,
            },
            {
                "difficulty": QuestionDifficulty.EASY,
                "topic": "Tổng quan nghiên cứu & So sánh",
                "text": "Trong quá trình khảo sát thực tế, bạn nhận thấy các nghiên cứu hoặc giải pháp hiện có có những ưu nhược điểm gì dẫn đến việc bạn đề xuất hướng tiếp cận này?",
                "outline": (
                    "- Chỉ ra 1-2 mô hình/giải pháp hoặc nghiên cứu tương tự đã có trên thực tế.\n"
                    "- Phân tích ưu/nhược điểm hoặc khoảng trống nghiên cứu của các giải pháp đó.\n"
                    "- Nêu rõ điểm mới, cải tiến hoặc tính phù hợp vượt trội mà đề tài mang lại."
                ),
                "chunks": c_p1,
            },

            # --- MEDIUM (6 câu) ---
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Cơ sở lý thuyết & Phương pháp luận",
                "text": f"Hãy phân tích cơ sở lý thuyết nền tảng và lý do bạn lựa chọn {method_str} để thực hiện đề tài thay vì các hướng tiếp cận khác?",
                "outline": (
                    "- Trình bày khung lý thuyết và phương pháp luận chuyên ngành đã áp dụng.\n"
                    "- Giải thích căn cứ khoa học của việc lựa chọn phương pháp/công cụ này.\n"
                    "- Nêu được sự đánh đổi (Trade-offs) hoặc thách thức khi áp dụng phương pháp này."
                ),
                "chunks": c_p2,
            },
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Thu thập & Xử lý số liệu",
                "text": "Quy trình thu thập số liệu, khảo sát mẫu hoặc tiến hành thực nghiệm của đề tài được tổ chức như thế nào để đảm bảo tính khách quan và tin cậy?",
                "outline": (
                    "- Mô tả phương pháp chọn mẫu, quy mô mẫu hoặc điều kiện thực nghiệm.\n"
                    "- Trình bày các bước làm sạch, xử lý và chuẩn hóa dữ liệu/số liệu.\n"
                    "- Nêu biện pháp kiểm soát sai số và độ tin cậy của kết quả thu thập."
                ),
                "chunks": c_p2,
            },
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Mô hình hóa & Quy trình giải pháp",
                "text": "Trình bày chi tiết luồng xử lý hoặc quy trình thực hiện một nghiệp vụ/nội dung quan trọng nhất trong đề tài từ khâu tiếp nhận thông tin đến kết quả cuối cùng?",
                "outline": (
                    "- Mô tả từng bước của quy trình theo trình tự logic thời gian.\n"
                    "- Giải thích các quy tắc kiểm tra tính hợp lệ và xử lý tại từng giai đoạn.\n"
                    "- Nêu rõ kết quả đầu ra và cách thức chuyển giao thông tin/dữ liệu."
                ),
                "chunks": c_p3,
            },
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Đo lường & Kiểm chứng kết quả",
                "text": "Bạn đã sử dụng các chỉ số, tiêu chí định lượng hoặc công cụ nào để kiểm chứng và đánh giá mức độ hoàn thành mục tiêu nghiên cứu?",
                "outline": (
                    "- Liệt kê các chỉ số đo lường hiệu quả (KPI, độ chính xác, tỷ lệ cải thiện...).\n"
                    "- Trình bày phương pháp so sánh đối chứng trước và sau khi áp dụng giải pháp.\n"
                    "- Đưa ra nhận xét khách quan về kết quả thực nghiệm/khảo sát đạt được."
                ),
                "chunks": c_p3,
            },
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Tuân thủ quy chuẩn & Tiêu chuẩn ngành",
                "text": f"Giải pháp hoặc mô hình nghiên cứu của bạn tuân thủ các quy chuẩn, tiêu chuẩn kỹ thuật hoặc nguyên tắc đạo đức chuyên môn nào trong ngành {major}?",
                "outline": (
                    "- Nêu các quy chuẩn/tiêu chuẩn ngành hoặc quy định pháp lý/đạo đức liên quan.\n"
                    "- Giải thích cách đề tài hiện thực hóa việc đáp ứng các tiêu chuẩn đó.\n"
                    "- Phân tích biện pháp bảo vệ tính toàn vẹn, bảo mật hoặc an toàn của dữ liệu/kết quả."
                ),
                "chunks": c_p3,
            },
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Tính khả thi & Điều kiện triển khai",
                "text": "Để đưa giải pháp/mô hình của bạn ứng dụng vào thực tế tại cơ quan, doanh nghiệp hoặc thị trường, cần những điều kiện tiên quyết nào về nguồn lực và hạ tầng?",
                "outline": (
                    "- Đánh giá yêu cầu về nhân sự, kinh phí và trang thiết bị/hạ tầng cần thiết.\n"
                    "- Phân tích tính khả thi về mặt chi phí - hiệu quả hoặc thời gian hoàn vốn/triển khai.\n"
                    "- Đề xuất phương án thích ứng khi triển khai vào môi trường thực tế."
                ),
                "chunks": c_p3,
            },

            # --- HARD (3 câu) ---
            {
                "difficulty": QuestionDifficulty.HARD,
                "topic": "Độ tin cậy & Độ nhạy của mô hình",
                "text": f"Đề tài có giả định những điều kiện lý tưởng nào? Điểm yếu tiềm ẩn là '{weakness_str}', vậy nếu các điều kiện thực tế biến động bất lợi thì tính ổn định của giải pháp sẽ ra sao?",
                "outline": (
                    "- Thừa nhận các giả định nền tảng và giới hạn hiện tại của mô hình/nghiên cứu.\n"
                    "- Phân tích tác động khi các biến số ngoại cảnh hoặc số liệu đầu vào biến động bất thường.\n"
                    "- Đề xuất kịch bản dự phòng và phương án tăng cường độ bền vững của giải pháp."
                ),
                "chunks": c_p4,
            },
            {
                "difficulty": QuestionDifficulty.HARD,
                "topic": "Kiểm soát rủi ro & Xử lý ngoại lệ",
                "text": "Bạn đã dự liệu những rủi ro kỹ thuật, sai số dữ liệu hoặc tình huống ngoại lệ (Edge Cases) nào nghiêm trọng nhất và giải pháp xử lý ứng phó ra sao?",
                "outline": (
                    "- Nêu 1-2 tình huống rủi ro hoặc ca lỗi ngoại lệ có thể làm gián đoạn/sai lệch kết quả.\n"
                    "- Giải thích cơ chế cảnh báo sớm, cô lập sự cố và phục hồi trạng thái ổn định.\n"
                    "- Chứng minh phương án phòng ngừa chủ động đã được tính toán trong đề tài."
                ),
                "chunks": c_p4,
            },
            {
                "difficulty": QuestionDifficulty.HARD,
                "topic": "Hạn chế & Hướng phát triển đồ án",
                "text": "Nếu được đánh giá một cách khắt khe và khách quan nhất, hạn chế lớn nhất mà đề tài của bạn chưa giải quyết triệt để là gì và lộ trình nâng cấp trong 6 tháng tới ra sao?",
                "outline": (
                    "- Thành thật và tự tin chỉ ra 1 hạn chế cốt lõi của nghiên cứu (không giấu khuyết điểm trước Hội đồng).\n"
                    "- Phân tích nguyên nhân khách quan và bài học học thuật rút ra.\n"
                    "- Trình bày lộ trình phát triển rõ ràng với 2-3 nội dung nâng cao cụ thể."
                ),
                "chunks": c_p4,
            },
        ]

        questions: List[GeneratedQuestionItem] = []
        for i, t in enumerate(templates[:target_count], start=1):
            questions.append(
                GeneratedQuestionItem(
                    order_index=i,
                    question_text=t["text"],
                    difficulty=t["difficulty"],
                    topic_competency=t["topic"],
                    expected_answer_outline=t["outline"],
                    source_chunk_ids=t["chunks"] if t["chunks"] else (chunk_ids[:2] if chunk_ids else []),
                    recommended_seconds=120,
                )
            )

        return questions

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract and parse JSON object from raw LLM output string."""
        if not text:
            return None

        # 1. Clean markdown code fence if present
        cleaned = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidate = cleaned[start : end + 1]
            else:
                candidate = cleaned

        # 2. Try direct load
        try:
            return json.loads(candidate)
        except Exception:
            pass

        # 3. Clean trailing commas and try again
        try:
            sanitized = re.sub(r",\s*([\]}])", r"\1", candidate)
            return json.loads(sanitized)
        except Exception:
            pass

        # 4. If truncated at the end, attempt emergency balance of brackets
        try:
            if candidate.startswith("{") and not candidate.endswith("}"):
                # Count open brackets and braces
                open_braces = candidate.count("{") - candidate.count("}")
                open_brackets = candidate.count("[") - candidate.count("]")
                balanced = candidate.rstrip(", \n\r\t") + ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces))
                return json.loads(balanced)
        except Exception:
            pass

        return None


# Global service instance
question_generator_service = QuestionGeneratorService()

