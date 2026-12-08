import json
import logging
import math
import random
import re
import time
import uuid
from typing import List, Optional, Dict, Any, Tuple, Set, Literal
import httpx
from pydantic import BaseModel, Field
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
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)


class QuestionGenerationError(RuntimeError):
    """Structured domain error raised when personalized question generation cannot succeed."""

    def __init__(
        self,
        message: str,
        error_code: str = "generation_failed",
        status_code: int = 422,
        generation_id: str = "",
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.generation_id = generation_id


class LLMQuestionSchema(BaseModel):
    """Pydantic schema passed to Ollama Structured Outputs (format) for reliable JSON."""

    question_text: str
    difficulty: Literal["easy", "medium", "hard"]
    topic_competency: str
    expected_answer_outline: List[str] = Field(min_length=2, max_length=3)
    source_refs: List[str] = Field(min_length=1)


class LLMQuestionBatchSchema(BaseModel):
    questions: List[LLMQuestionSchema]


class LLMRewriteItemSchema(BaseModel):
    idx: int
    question_text: str
    expected_answer_outline: List[str] = Field(min_length=2, max_length=3)


class LLMRewriteBatchSchema(BaseModel):
    rewritten: List[LLMRewriteItemSchema]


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
        self._last_generation_report: Dict[str, Any] = {}
        self._active_run_metrics: Optional[Dict[str, Any]] = None

    def _record_drop(self, reason: str) -> None:
        if self._active_run_metrics is None:
            return
        drops = self._active_run_metrics.setdefault("drop_reasons", {})
        drops[reason] = drops.get(reason, 0) + 1

    @staticmethod
    def _is_ollama_transport_error(exc: Exception) -> bool:
        return isinstance(
            exc,
            (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.WriteTimeout,
                httpx.PoolTimeout,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                httpx.HTTPStatusError,
            ),
        )

    @staticmethod
    def _plan_micro_batches(
        sample_chunks: List[DocumentChunk],
        round1_target: int,
        is_full_thesis: bool,
    ) -> List[Tuple[List[DocumentChunk], int]]:
        """
        Split a full-thesis generation into 3 compact micro-batches (e.g., 4+4+4 or 5+5+4)
        so Qwen 2.5 3B stays fast, adheres tightly to JSON schema, and isolates failures per batch.
        """
        if not is_full_thesis or len(sample_chunks) < 9 or round1_target <= 6:
            return [(sample_chunks, round1_target)]

        num_batches = 3
        base_q = round1_target // num_batches
        rem_q = round1_target % num_batches
        batch_targets = [base_q + (1 if i < rem_q else 0) for i in range(num_batches)]

        n_chunks = len(sample_chunks)
        batches: List[Tuple[List[DocumentChunk], int]] = []
        for idx, b_target in enumerate(batch_targets):
            c_start = (idx * n_chunks) // num_batches
            c_end = ((idx + 1) * n_chunks) // num_batches
            b_chunks = sample_chunks[c_start:c_end]
            # Ensure every batch has enough context chunks (>= b_target when available)
            if len(b_chunks) < b_target and c_start > 0:
                b_chunks = sample_chunks[max(0, c_end - b_target) : c_end]
            if b_chunks:
                batches.append((b_chunks, b_target))
        return batches or [(sample_chunks, round1_target)]

    def generate_questions_for_project(
        self,
        db: Session,
        project_id: int,
        target_count: int = 12,
        allow_fallback: bool = False,
    ) -> GeneratedQuestionSet:
        """
        Generates 12-15 evidence-grounded defense questions for a thesis project using
        structured Ollama outputs, resilient micro-batches, spoken-aloud auditing, and
        embedding-based verification. Never silently substitutes generic templates unless
        allow_fallback=True is explicitly requested.
        """
        generation_id = uuid.uuid4().hex[:12]
        t_start = time.monotonic()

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

        # 3. Select representative chunks spanning the whole document and plan micro-batches
        substantive_chunks = self._get_substantive_chunks(active_chunks)
        is_full_thesis = len(substantive_chunks) >= 12 and target_count >= 12
        effective_target = min(target_count, max(4, len(substantive_chunks)))
        # Request 12-14 candidates on a full thesis (e.g. 5+5+4 or 4+4+4) so 1-2 drops still yield ~12 grounded questions
        round1_target = min(14, max(effective_target + 2, 12)) if is_full_thesis else effective_target
        max_final_count = min(15, max(effective_target, 14)) if is_full_thesis else effective_target
        sample_chunks = self._select_representative_chunks(
            active_chunks,
            max_chunks=min(15, max(round1_target, 12)),
            vary_selection=is_full_thesis,
        )
        planned_batches = self._plan_micro_batches(sample_chunks, round1_target, is_full_thesis)

        run_metrics: Dict[str, Any] = {
            "generation_id": generation_id,
            "project_id": project_id,
            "model": self.model,
            "requested_questions": target_count,
            "effective_target": effective_target,
            "batch_sizes": [b_target for _, b_target in planned_batches],
            "batches": [],
            "parsed_items": 0,
            "passed_item_validation": 0,
            "passed_spoken_audit": 0,
            "passed_grounding": 0,
            "after_deduplication": 0,
            "final_questions": 0,
            "drop_reasons": {},
            "status": "running",
            "fallback_used": False,
        }
        self._active_run_metrics = run_metrics

        def _emit_summary(status_label: str, fallback_used: bool = False, error_detail: Optional[str] = None) -> None:
            run_metrics["status"] = status_label
            run_metrics["fallback_used"] = fallback_used
            run_metrics["generation_seconds"] = round(time.monotonic() - t_start, 2)
            if error_detail:
                run_metrics["error"] = error_detail
            self._last_generation_report = dict(run_metrics)
            logger.info("question_generation_summary %s", json.dumps(run_metrics, ensure_ascii=False))

        try:
            # 4. Round 1: Generate questions across resilient micro-batches (each batch maps S1..Sk -> real chunk_id immediately)
            raw_questions: List[GeneratedQuestionItem] = []
            ollama_transport_failures = 0
            last_transport_err: Optional[Exception] = None

            for b_idx, (batch_chunks, batch_target) in enumerate(planned_batches):
                batch_ok = False
                for b_retry in range(2):
                    try:
                        batch_items = self._call_ollama_generate_questions(
                            project=project,
                            profile_data=profile_data,
                            chunks=batch_chunks,
                            target_count=batch_target,
                            existing_questions=raw_questions if raw_questions else None,
                        )
                        if batch_items:
                            raw_questions.extend(batch_items)
                            batch_ok = True
                            break
                        if b_retry == 0 and len(planned_batches) > 1:
                            logger.warning(
                                f"[{generation_id}] Batch {b_idx + 1}/{len(planned_batches)} returned 0 items; retrying batch once."
                            )
                        else:
                            break
                    except Exception as e:
                        logger.warning(
                            f"[{generation_id}] Batch {b_idx + 1}/{len(planned_batches)} attempt {b_retry + 1} failed: {type(e).__name__}: {e}"
                        )
                        if self._is_ollama_transport_error(e):
                            last_transport_err = e
                            # Don't waste another full timeout cycle on hard connection refusal
                            if isinstance(e, httpx.ConnectError):
                                break
                        else:
                            break
                if not batch_ok and last_transport_err is not None:
                    ollama_transport_failures += 1

            run_metrics["passed_item_validation"] = len(raw_questions)

            # 5. Audit spoken-aloud quality (rewriting salvageable flaws via source text), verify premises & re-ground
            audited_questions = self._audit_and_refine_spoken_questions(
                project=project,
                questions=raw_questions,
                active_chunks=active_chunks,
                allow_llm_rewrite=True,
            )
            run_metrics["passed_spoken_audit"] = len(audited_questions)

            verified_scored = self._verify_and_reground_questions(
                db=db,
                project=project,
                questions=audited_questions,
                active_chunks=active_chunks,
            )
            run_metrics["passed_grounding"] = len(verified_scored)

            deduped_scored = self._deduplicate_by_answer_equivalence(verified_scored)
            run_metrics["after_deduplication"] = len(deduped_scored)

            # 6. Targeted top-up (max 1 extra compact batch) if short of target OR lacking HARD questions on a full thesis
            for q_item, _ in deduped_scored:
                q_item.difficulty = self._classify_cognitive_difficulty(
                    q_item.question_text, q_item.expected_answer_outline
                )
            hard_now = sum(1 for q_item, _ in deduped_scored if q_item.difficulty == QuestionDifficulty.HARD)
            min_hard_goal = max(2, round(effective_target * 0.25)) if is_full_thesis else 1
            topup_count_goal = effective_target if is_full_thesis else max(6, round(effective_target * 0.67))
            needs_topup = (
                0 < len(deduped_scored)
                and len(substantive_chunks) >= effective_target
                and (len(deduped_scored) < topup_count_goal or (is_full_thesis and hard_now < min_hard_goal))
            )
            if needs_topup:
                covered_chunk_ids = {
                    cid for q, _ in deduped_scored for cid in q.source_chunk_ids
                }
                covered_pages = {
                    c.page_number
                    for c in active_chunks
                    if c.id in covered_chunk_ids and c.page_number is not None
                }
                count_deficit = max(0, effective_target - len(deduped_scored))
                hard_deficit = max(0, min_hard_goal - hard_now) if is_full_thesis else 0
                needed = max(2, min(5, max(count_deficit, hard_deficit + 1)))
                uncovered_chunks = self._select_uncovered_chunks(
                    substantive_chunks=substantive_chunks,
                    covered_chunk_ids=covered_chunk_ids,
                    covered_pages=covered_pages,
                    max_chunks=min(7, needed + 2),
                )
                if len(uncovered_chunks) < 2 and len(substantive_chunks) >= 4:
                    uncovered_chunks = [
                        c for c in substantive_chunks if c.id not in covered_chunk_ids
                    ][: min(6, needed + 2)] or sample_chunks[-min(5, len(sample_chunks)) :]
                if len(uncovered_chunks) >= 2:
                    try:
                        extra_raw = self._call_ollama_generate_questions(
                            project=project,
                            profile_data=profile_data,
                            chunks=uncovered_chunks,
                            target_count=needed,
                            existing_questions=[q for q, _ in deduped_scored],
                        )
                        if extra_raw:
                            run_metrics["passed_item_validation"] += len(extra_raw)
                            extra_audited = self._audit_and_refine_spoken_questions(
                                project=project,
                                questions=extra_raw,
                                active_chunks=active_chunks,
                                allow_llm_rewrite=True,
                            )
                            run_metrics["passed_spoken_audit"] += len(extra_audited)
                            extra_verified = self._verify_and_reground_questions(
                                db=db,
                                project=project,
                                questions=extra_audited,
                                active_chunks=active_chunks,
                            )
                            run_metrics["passed_grounding"] += len(extra_verified)
                            deduped_scored = self._deduplicate_by_answer_equivalence(
                                deduped_scored + extra_verified
                            )
                            run_metrics["after_deduplication"] = len(deduped_scored)
                    except Exception as topup_err:
                        logger.warning(f"[{generation_id}] Uncovered-section top-up skipped due to error: {topup_err}")

            # 7. Truthful handling when 0 verified LLM questions survived (P0.3)
            if not deduped_scored:
                if not allow_fallback:
                    if ollama_transport_failures >= len(planned_batches) and last_transport_err is not None:
                        msg = (
                            "Dịch vụ AI local (Ollama) đang gián đoạn hoặc phản hồi quá chậm. "
                            "Tài liệu đồ án của bạn vẫn được giữ nguyên — hãy kiểm tra Ollama và bấm Thử lại."
                        )
                        _emit_summary("failed", fallback_used=False, error_detail=f"ollama_unavailable:{type(last_transport_err).__name__}")
                        raise QuestionGenerationError(
                            message=msg,
                            error_code="ollama_unavailable",
                            status_code=503,
                            generation_id=generation_id,
                        )
                    msg = (
                        "Hệ thống chưa tạo được câu hỏi đạt chuẩn căn cứ từ tài liệu trong lượt này "
                        f"(mã phiên sinh: {generation_id}). Tài liệu của bạn vẫn được giữ nguyên — vui lòng bấm Thử lại."
                    )
                    _emit_summary("failed", fallback_used=False, error_detail="no_verified_questions")
                    raise QuestionGenerationError(
                        message=msg,
                        error_code="generation_empty",
                        status_code=422,
                        generation_id=generation_id,
                    )

                logger.info(
                    f"[{generation_id}] Explicit fallback mode enabled for project #{project_id}; building general defense questions."
                )
                fallback_raw = self._build_heuristic_questions(
                    project=project,
                    profile_data=profile_data,
                    chunks=sample_chunks,
                    target_count=effective_target,
                )
                questions = self._audit_and_refine_spoken_questions(
                    project=project,
                    questions=fallback_raw,
                    active_chunks=active_chunks,
                    allow_llm_rewrite=False,
                )
                for q in questions:
                    q.difficulty = self._classify_cognitive_difficulty(
                        q.question_text, q.expected_answer_outline
                    )
                rank = {
                    QuestionDifficulty.EASY: 0,
                    QuestionDifficulty.MEDIUM: 1,
                    QuestionDifficulty.HARD: 2,
                }
                questions.sort(key=lambda item: rank.get(item.difficulty, 1))
                final_status = "fallback"
                used_fallback = True
            else:
                questions = self._finalize_verified_questions(
                    scored_questions=deduped_scored,
                    active_chunks=active_chunks,
                    target_count=max_final_count,
                )
                final_status = "completed" if len(questions) >= effective_target else "partial"
                used_fallback = False

            # 8. Re-index orders contiguously and compile statistics
            for idx, q in enumerate(questions, start=1):
                q.order_index = idx

            easy_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.EASY)
            med_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.MEDIUM)
            hard_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.HARD)

            run_metrics["final_questions"] = len(questions)
            run_metrics["tier_counts"] = {"easy": easy_cnt, "medium": med_cnt, "hard": hard_cnt}
            _emit_summary(final_status, fallback_used=used_fallback)

            return GeneratedQuestionSet(
                project_id=project_id,
                questions=questions,
                total_questions=len(questions),
                easy_count=easy_cnt,
                medium_count=med_cnt,
                hard_count=hard_cnt,
            )
        finally:
            self._active_run_metrics = None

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

    def _get_substantive_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Return chronologically ordered substantive chunks, with safe fallback for tiny slide decks."""
        if not chunks:
            return []

        ordered = sorted(
            chunks,
            key=lambda c: (
                c.page_number if c.page_number is not None else 10**9,
                c.chunk_index if c.chunk_index is not None else 10**9,
                c.id,
            ),
        )

        substantive = [c for c in ordered if not self._is_non_substantive_chunk(c)]
        if len(substantive) < min(4, len(ordered)):
            substantive = [
                c for c in ordered if len(re.sub(r"\s+", " ", (c.text or "").strip())) >= 40
            ] or ordered
        return substantive

    def _select_uncovered_chunks(
        self,
        substantive_chunks: List[DocumentChunk],
        covered_chunk_ids: Set[int],
        covered_pages: Set[int],
        max_chunks: int = 6,
    ) -> List[DocumentChunk]:
        """Select substantive chunks from parts of the thesis that have not been asked about yet."""
        uncovered = [c for c in substantive_chunks if c.id not in covered_chunk_ids]
        if not uncovered:
            return []

        unseen_page_chunks = [
            c for c in uncovered if c.page_number is None or c.page_number not in covered_pages
        ]
        pool = unseen_page_chunks if len(unseen_page_chunks) >= 2 else uncovered
        return self._select_representative_chunks(pool, max_chunks=max_chunks)

    @staticmethod
    def _effective_section_title(chunk: DocumentChunk) -> str:
        """
        Return a meaningful section title for a chunk. If chunk.section_title is missing or just
        a bare page number / Roman numeral (e.g. 'vi', '2', '64' from PDF headers), extract the
        first heading-like line from chunk.text if present.
        """
        raw_sec = re.sub(
            r"^\s*(?:chương|mục|phần)\s*\d+(?:\.\d+)*[:.\s-]*",
            "",
            (chunk.section_title or "").strip(),
            flags=re.IGNORECASE,
        ).strip(" .:-")
        if len(raw_sec) >= 4 and not re.fullmatch(r"(?:[0-9]+|[ivxlcdm]+)", raw_sec, re.IGNORECASE):
            return raw_sec[:70]

        lines = [ln.strip() for ln in (chunk.text or "").splitlines() if ln.strip()]
        for ln in lines[:3]:
            if re.fullmatch(r"(?:[0-9]+|[ivxlcdm]+)", ln, re.IGNORECASE):
                continue
            cleaned_ln = re.sub(
                r"^\s*(?:chương|mục|phần)?\s*\d+(?:\.\d+)*[:.\s-]*",
                "",
                ln,
                flags=re.IGNORECASE,
            ).strip(" .:-•*")
            is_heading = (
                4 <= len(cleaned_ln) <= 70
                and not cleaned_ln.endswith((".", ",", ";", "?"))
                and (
                    ln.isupper()
                    or bool(re.match(r"^\s*(?:chương|mục|phần|\d+\.\d+|bảng\s+\d|hình\s+\d)", ln, re.IGNORECASE))
                )
            )
            if is_heading:
                return cleaned_ln
        return ""

    @staticmethod
    def _clean_chunk_body_for_prompt(chunk: DocumentChunk, max_chars: int = 260) -> str:
        """Strip leading bare page numbers (e.g. '64 \\n \\n') and compact whitespace for fast LLM context."""
        raw = (chunk.text or "").strip()
        raw = re.sub(r"^\s*(?:[0-9]{1,4}|[ivxlcdm]{1,6})\s*\n+", "", raw, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", raw).strip()[:max_chars]

    def _select_representative_chunks(
        self,
        chunks: List[DocumentChunk],
        max_chunks: int = 12,
        vary_selection: bool = False,
    ) -> List[DocumentChunk]:
        """
        Select an evenly stratified cross-section of substantive chunks spanning the entire
        document (from introduction through methods, implementation, results, and conclusion),
        filtering out TOC, list of figures/tables, cover pages, and caption-only noise.
        When vary_selection=True, rotates among top-scoring candidates in each slice so repeated
        sessions on the same thesis explore diverse paragraphs across every chapter.
        """
        substantive = self._get_substantive_chunks(chunks)
        if not substantive:
            return []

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

            scored_cands = sorted(
                candidates,
                key=lambda c: (
                    self._score_chunk_askability(c)
                    + (0.6 if c.page_number is not None and c.page_number not in used_pages else 0.0),
                    len(c.text or ""),
                ),
                reverse=True,
            )
            if vary_selection and len(scored_cands) >= 2:
                top_score = self._score_chunk_askability(scored_cands[0])
                near_top = [
                    c for c in scored_cands[:3]
                    if self._score_chunk_askability(c) >= (top_score - 2.2)
                ]
                best = random.choice(near_top) if near_top else scored_cands[0]
            else:
                best = scored_cands[0]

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
        existing_questions: Optional[List[GeneratedQuestionItem]] = None,
    ) -> List[GeneratedQuestionItem]:
        """Query local Ollama LLM to produce structured, evidence-grounded question JSON."""
        easy_target = max(1, round(target_count * 0.25))
        hard_target = max(1, round(target_count * 0.33))
        medium_target = max(1, target_count - easy_target - hard_target)

        major_str = project.topic or "đào tạo Đại học"
        system_prompt = (
            f"Bạn là Giảng viên Phản biện trong Hội đồng Bảo vệ Đồ Án / Khóa Luận Tốt Nghiệp chuyên ngành {major_str}.\n"
            f"Nhiệm vụ: Đọc các đoạn nội dung trích từ đồ án của sinh viên và đặt bộ câu hỏi vấn đáp trực tiếp (mục tiêu {target_count} câu) "
            f"để sinh viên bảo vệ những lựa chọn, cơ chế, kết quả thực nghiệm và giới hạn thực tế trong công trình của mình.\n\n"
            "NGUYÊN TẮC CỐT LÕI KHI ĐẶT CÂU HỎI VẤN ĐÁP (ĐỌC THÀNH TIẾNG TRƯỚC HỘI ĐỒNG):\n"
            "1. HỎI ĐỂ BẢO VỆ ĐỒ ÁN, KHÔNG HỎI ĐỌC CHÉP LẠI VĂN BẢN:\n"
            "   - Tránh các câu bắt sinh viên kể lại hoặc định nghĩa lại đoạn văn ('Mô tả công nghệ X và lợi ích của nó', 'Mô tả công thức 2.2', 'Trình bày kết quả kiểm thử').\n"
            "   - Hãy chuyển sang câu hỏi lập luận:\n"
            "     + Về khảo sát/bối cảnh: 'Qua khảo sát thực tế, phát hiện nào ảnh hưởng nhiều nhất đến thiết kế giải pháp của bạn và thể hiện cụ thể ở đâu?'\n"
            "     + Về lựa chọn phương pháp/công cụ: 'Yêu cầu dữ liệu hoặc bài toán cụ thể nào khiến bạn quyết định chọn [phương pháp/công cụ X]? Hãy lấy một chức năng hoặc trường hợp cụ thể để giải thích?'\n"
            "     + Về công thức/quy trình: 'Hãy lấy một trường hợp đầu vào cụ thể và giải thích cách cơ chế/phương pháp tính của bạn xử lý trường hợp đó?'\n"
            "     + Về kết quả đo/mẫu khảo sát: 'Từ kết quả thử nghiệm/khảo sát hiện có, bạn có thể khẳng định chắc chắn kết luận nào và kết luận nào vẫn cần đo kiểm thêm?'\n"
            "     + Về giả định/đánh đổi: 'Nếu [điều kiện biên/quy mô thay đổi], khâu nào chịu ảnh hưởng đầu tiên và bạn ưu tiên đánh đổi yếu tố nào?'\n"
            "2. TIÊU CHUẨN ĐỌC THÀNH TIẾNG (CỰC KỲ QUAN TRỌNG):\n"
            "   - Giảng viên đọc thẳng câu hỏi cho sinh viên nghe mà không cần mở tài liệu tra số hiệu.\n"
            "   - TUYỆT ĐỐI CẤM viết mã nguồn ('S1', 'S2', 'chunk', '#123', 'đoạn trích'), cấm lấy tên mục làm chủ ngữ ('Mục Lý do chọn đề tài đã...', 'Mục 2 nói gì', 'Chương 1 trình bày gì'), cấm gọi số hiệu trơ trọi ('công thức 2.2', 'công thức tính điểm (2.2)', 'bảng 3.3', 'hình 2.1') mà không nêu nội dung của nó, và TUYỆT ĐỐI CẤM hỏi ngôi thứ ba ('tác giả đã...').\n"
            "   - Luôn hỏi trực tiếp sinh viên bằng ngôi 'bạn', 100% tiếng Việt tự nhiên (tuyệt đối không dùng chữ Hán).\n"
            "3. KHÔNG BỊA TIỀN ĐỀ & KHÔNG LẶP ĐÁP ÁN:\n"
            "   - Chỉ dựa trên việc sinh viên thực sự đã làm trong các đoạn nguồn; nếu hỏi mở rộng vượt phạm vi đã làm, bắt buộc mở đầu bằng giả định ('Nếu...', 'Giả sử...').\n"
            "   - Không đặt hai câu mà sinh viên có thể dùng cùng một câu trả lời.\n"
            "4. Cấu trúc JSON trả về:\n"
            "   - 'question_text': Lời hỏi trực tiếp, tự nhiên, đầy đủ ngữ cảnh khi nghe bằng tai, kết thúc bằng dấu '?'.\n"
            "   - 'difficulty': 'easy' | 'medium' | 'hard'.\n"
            "   - 'topic_competency': Danh từ chỉ chủ đề chuyên môn ngắn gọn 2-4 từ (ví dụ: 'Phạm vi đề tài', 'Cơ chế tính điểm', 'Lựa chọn PostgreSQL', 'Độ tin cậy kiểm thử') — KHÔNG ghi động từ hướng dẫn như 'Giải thích cơ chế...'.\n"
            "   - 'expected_answer_outline': BẮT BUỘC 2-3 gạch đầu dòng (- Ý 1...\\n- Ý 2...) nêu luận điểm và bằng chứng sinh viên cần trình bày.\n"
            "   - 'source_refs': Mảng mã đoạn nguồn tương ứng (ví dụ ['S1', 'S4']) — chỉ điền ở trường JSON này, TUYỆT ĐỐI không viết vào 'question_text'.\n"
            "   - 'recommended_seconds': 120\n"
            f"5. TRẢ VỀ DUY NHẤT 1 ĐỐI TƯỢNG JSON có key 'questions' (mục tiêu {target_count} phần tử), KHÔNG viết chữ nào ngoài JSON.\n"
            "Ví dụ định dạng JSON:\n"
            "{\n"
            '  "questions": [\n'
            '    {\n'
            '      "order_index": 1,\n'
            '      "question_text": "Với trường hợp dữ liệu đầu vào bị thiếu thông tin phụ trợ, vì sao bạn chọn giải pháp xử lý qua dịch vụ bên ngoài thay vì tự xây dựng mô hình riêng?",\n'
            '      "difficulty": "medium",\n'
            '      "topic_competency": "Lựa chọn giải pháp xử lý",\n'
            '      "expected_answer_outline": "- Phân tích giới hạn của nguồn dữ liệu ban đầu.\\n- Giải thích đánh đổi về chi phí, độ chính xác và thời gian phát triển khi dùng dịch vụ ngoài.",\n'
            '      "source_refs": ["S3"],\n'
            '      "recommended_seconds": 120\n'
            '    }\n'
            '  ]\n'
            "}"
        )

        # Context builder using clean S1..Sn aliases (hides internal DB chunk IDs completely)
        context_parts = [
            f"=== THÔNG TIN ĐỀ TÀI ===",
            f"Tên đề tài: {project.title}",
            f"Chuyên ngành / Lĩnh vực: {project.topic or 'Chưa phân loại'}",
        ]

        if profile_data and not existing_questions:
            context_parts.append("\n=== TÓM TẮT ĐỀ TÀI ===")
            context_parts.append(f"Tóm tắt: {profile_data.summary}")
            if profile_data.objectives:
                context_parts.append(f"Mục tiêu: {'; '.join(profile_data.objectives[:3])}")

        if existing_questions:
            context_parts.append("\n=== CÁC CÂU HỎI ĐÃ CÓ (TUYỆT ĐỐI KHÔNG HỎI TRÙNG Ý HOẶC TRÙNG DÀN Ý) ===")
            for idx, eq in enumerate(existing_questions, start=1):
                context_parts.append(f"- Đã hỏi #{idx}: {eq.question_text}")

        context_parts.append("\n=== NỘI DUNG TRÍCH TỪ ĐỒ ÁN CỦA SINH VIÊN ===")
        alias_to_chunk: Dict[str, DocumentChunk] = {}
        valid_chunk_ids = set()
        for idx, c in enumerate(chunks, start=1):
            alias = f"S{idx}"
            alias_to_chunk[alias] = c
            valid_chunk_ids.add(c.id)
            preview = self._clean_chunk_body_for_prompt(c, max_chars=260)
            sec_clean = self._effective_section_title(c)
            sec_prefix = f"({sec_clean}) " if sec_clean and sec_clean.lower() not in preview.lower()[:80] else ""
            context_parts.append(
                f"- [{alias} | Trang {c.page_number}]: {sec_prefix}{preview}"
            )

        if existing_questions:
            cur_easy = sum(1 for eq in existing_questions if eq.difficulty == QuestionDifficulty.EASY)
            cur_med = sum(1 for eq in existing_questions if eq.difficulty == QuestionDifficulty.MEDIUM)
            cur_hard = sum(1 for eq in existing_questions if eq.difficulty == QuestionDifficulty.HARD)
            want_hard = max(1, min(target_count, max(3 - cur_hard, round(target_count * 0.45))))
            want_easy = max(0, min(target_count - want_hard, 3 - cur_easy))
            want_med = max(0, target_count - want_hard - want_easy)
            tier_req = (
                f"Ưu tiên bổ sung khoảng {want_hard} câu 'hard' (hỏi về giới hạn bằng chứng thực nghiệm, kịch bản giả định 'Nếu...', đánh đổi kỹ thuật/nghiệp vụ hoặc xử lý rủi ro/ngoại lệ), "
                f"{want_med} câu 'medium' và {want_easy} câu 'easy'. "
            )
            user_content = (
                f"{chr(10).join(context_parts)}\n\n"
                f"Hãy đặt thêm đúng {target_count} câu hỏi vấn đáp MỚI trực tiếp cho sinh viên ('bạn') từ các đoạn nội dung trên. "
                f"{tier_req}"
                f"KHÔNG trùng đáp án với các câu đã hỏi, KHÔNG lấy tên mục làm chủ ngữ ('Mục ... đã'), KHÔNG nhắc mã S1/S2 hay số hiệu công thức/bảng trơ trọi trong 'question_text', điền đủ 'expected_answer_outline' và 'source_refs' dưới dạng JSON hợp lệ."
            )
        else:
            user_content = (
                f"{chr(10).join(context_parts)}\n\n"
                f"Hãy đặt đủ {target_count} câu hỏi vấn đáp bảo vệ trực tiếp cho sinh viên ('bạn') trải đều các đoạn nội dung từ đầu đến cuối "
                f"(bắt buộc phân bổ đủ khoảng {easy_target} câu 'easy', {medium_target} câu 'medium', và ít nhất {hard_target} câu 'hard' phản biện sâu về giới hạn kết quả đo/mẫu, đánh đổi thiết kế hoặc tình huống giả định 'Nếu...'). "
                f"Câu hỏi phải tự nhiên khi đọc thành tiếng (tuyệt đối không viết mã S1/S2, chữ 'chunk', chữ 'tác giả', 'Mục ... đã', hay số hiệu công thức/bảng như '(2.2)' vào 'question_text'), "
                f"điền đầy đủ 'expected_answer_outline' (2-3 gạch đầu dòng) và 'source_refs' dưới dạng JSON hợp lệ."
            )

        raw_questions: List[Dict[str, Any]] = []
        raw_content = ""
        question_json_schema = LLMQuestionBatchSchema.model_json_schema()
        batch_num_predict = max(1200, min(2800, target_count * 260 + 350))

        for attempt in range(2):
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "stream": False,
                "options": {
                    "num_ctx": 16384,
                    "temperature": 0.45 if attempt == 0 else 0.35,
                    "repeat_penalty": 1.1,
                    "num_predict": batch_num_predict,
                },
            }
            # P0.2: Enforce Pydantic Structured Outputs schema from attempt 0; fall back to unconstrained JSON if schema rejected
            if attempt == 0:
                payload["format"] = question_json_schema
            else:
                payload["format"] = "json"

            batch_stat: Dict[str, Any] = {
                "target": target_count,
                "attempt": attempt + 1,
                "used_schema": attempt == 0,
            }
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    resp.raise_for_status()
                    res_json = resp.json()
                    raw_content = res_json.get("message", {}).get("content", "").strip()

                batch_stat["done_reason"] = res_json.get("done_reason")
                batch_stat["eval_count"] = res_json.get("eval_count")
                batch_stat["prompt_eval_seconds"] = round((res_json.get("prompt_eval_duration") or 0) / 1e9, 2)
                batch_stat["eval_seconds"] = round((res_json.get("eval_duration") or 0) / 1e9, 2)

                extracted_items, json_shape = self._extract_items(raw_content, key="questions")
                batch_stat["json_shape"] = json_shape
                batch_stat["parsed_items"] = len(extracted_items)
                if self._active_run_metrics is not None:
                    self._active_run_metrics["batches"].append(batch_stat)

                if extracted_items:
                    raw_questions = extracted_items
                    if self._active_run_metrics is not None:
                        self._active_run_metrics["parsed_items"] += len(extracted_items)
                    break

                logger.warning(
                    f"Ollama question JSON yielded 0 items on attempt {attempt + 1}/2 (shape={json_shape}). Raw snippet: {raw_content[:180]}"
                )
            except Exception as req_err:
                batch_stat["error"] = f"{type(req_err).__name__}: {str(req_err)[:160]}"
                if self._active_run_metrics is not None:
                    self._active_run_metrics["batches"].append(batch_stat)
                # If Ollama returned 400 on JSON schema, retry cleanly with plain JSON format; on ConnectError fail fast
                if attempt == 0 and not isinstance(req_err, httpx.ConnectError):
                    logger.warning(f"Ollama question request failed on attempt 1/2 ({req_err}); retrying once...")
                else:
                    raise

        if not raw_questions:
            logger.warning(f"LLM returned 0 parseable questions after retries. Raw output: {raw_content[:200]}")
            return []

        validated_items: List[GeneratedQuestionItem] = []

        chunks_by_id = {c.id: c for c in chunks}
        for item in raw_questions:
            if not isinstance(item, dict):
                self._record_drop("item_not_dict")
                continue
            try:
                diff_str = str(item.get("difficulty", "medium")).lower().strip()
                if "easy" in diff_str or "dễ" in diff_str:
                    difficulty = QuestionDifficulty.EASY
                elif "hard" in diff_str or "khó" in diff_str or "cao" in diff_str:
                    difficulty = QuestionDifficulty.HARD
                else:
                    difficulty = QuestionDifficulty.MEDIUM

                # Resolve S1..Sn source_refs (or legacy source_chunk_ids) to real chunk IDs inside THIS batch before merging
                raw_refs = item.get("source_refs")
                if raw_refs is None:
                    raw_refs = item.get("source_chunk_ids", [])
                if not isinstance(raw_refs, list):
                    raw_refs = [raw_refs] if raw_refs is not None else []

                clean_chunk_ids: List[int] = []
                for ref in raw_refs:
                    ref_str = str(ref or "").strip().upper().lstrip("#")
                    if ref_str in alias_to_chunk:
                        cid_val = alias_to_chunk[ref_str].id
                        if cid_val not in clean_chunk_ids:
                            clean_chunk_ids.append(cid_val)
                    elif ref_str.isdigit():
                        cid_int = int(ref_str)
                        if (not valid_chunk_ids or cid_int in valid_chunk_ids) and cid_int not in clean_chunk_ids:
                            clean_chunk_ids.append(cid_int)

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
                else:
                    self._record_drop("item_too_short")
            except Exception as parse_err:
                self._record_drop("item_validation_error")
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
            or bool(
                re.search(
                    r"topic[_\s-]*competency|chủ đề\s*\d+|nhãn chủ đề|<[^>]+>|^\d+$|"
                    r"^(?:nâng cao|rèn luyện|củng cố|kiểm tra)\s+(?:kiến thức|hiểu biết|kỹ năng)",
                    cleaned,
                    re.IGNORECASE,
                )
            )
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
        # Strip long quoted thesis titles so repeating the project title doesn't distort similarity
        core_text = re.sub(r"['\"‘“][^'\"’”]{15,}['\"’”]", " ", core_text)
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

    @staticmethod
    def _cosine_similarity(vec_a: Any, vec_b: Any) -> float:
        """Compute cosine similarity between two numeric vectors safely."""
        if vec_a is None or vec_b is None:
            return 0.0
        try:
            a = list(vec_a)
            b = list(vec_b)
        except TypeError:
            return 0.0
        if not a or len(a) != len(b):
            return 0.0
        dot = sum(float(x) * float(y) for x, y in zip(a, b))
        norm_a = math.sqrt(sum(float(x) * float(x) for x in a))
        norm_b = math.sqrt(sum(float(y) * float(y) for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _normalize_number_str(num_str: str) -> str:
        """Normalize Vietnamese/English thousand-separated integers like '1.000' or '1,000' -> '1000'."""
        cleaned = num_str.strip()
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", cleaned):
            return re.sub(r"[.,]", "", cleaned)
        return cleaned.replace(",", ".")

    def _has_unsupported_premise(
        self,
        question_text: str,
        corpus_lower: str,
        corpus_numbers: Set[str],
    ) -> Tuple[bool, str]:
        """
        Check whether a question asserts a concrete proper technology/acronym or measured number
        that does not exist anywhere in the thesis corpus.
        Explicitly hypothetical questions ('Nếu...', 'Giả sử...') and contrast/gap mentions
        ('thay vì X', 'chưa triển khai X') are allowed as valid academic critique.
        """
        q_text = (question_text or "").strip()
        q_lower = q_text.lower()

        is_hypothetical = bool(
            re.search(
                r"\b(?:nếu|giả sử|giả định|trong trường hợp|khi mở rộng|khi có|khi lượng|khi số lượng|khi quy mô|nếu tăng|nếu mở rộng|giả thiết)\b",
                q_lower,
            )
        )

        # Strip contrast/negative clauses ("thay vì ...", "chưa triển khai ...", "không sử dụng ...")
        # so comparing against or asking about an unimplemented alternative isn't falsely flagged.
        asserted_text = re.sub(
            r"(?:thay vì|so với|chưa\s+(?:triển khai|áp dụng|hỗ trợ|kiểm thử|sử dụng|tích hợp)|không\s+(?:sử dụng|dùng|áp dụng))[^,?.:;]*",
            " ",
            q_text,
            flags=re.IGNORECASE,
        )

        # 1. Check explicit quantitative claims with units (unless hypothetical)
        if not is_hypothetical:
            unit_matches = re.findall(
                r"\b(\d+(?:[.,]\d+)?)\s*(?:%|ms|req/s|người dùng|users?|mẫu|chi nhánh|bản ghi|khách hàng|bệnh nhân|gb|mb|triệu|nghìn)\b",
                asserted_text.lower(),
            )
            for raw_num in unit_matches:
                norm_num = self._normalize_number_str(raw_num)
                if len(norm_num) >= 2 and norm_num not in corpus_numbers and raw_num not in corpus_lower:
                    return True, f"unsupported_metric:{raw_num}"

        # 2. Check concrete non-Vietnamese proper technical acronyms / CamelCase / named tech tools
        # (only on asserted text, not hypothetical/contrast clauses)
        if not is_hypothetical:
            allowed_generic = {
                "ai", "it", "ui", "ux", "db", "qa", "kpi", "web", "app", "url", "http", "https",
                "pdf", "docx", "pptx", "json", "html", "css", "ram", "cpu", "gpu", "os", "api",
                "csdl", "cntt", "nckh", "sv", "gv", "vn", "tp", "uc", "erd", "mvc", "mvvm",
                "orm", "crud", "rest", "restful", "jwt", "cors", "csrf", "xss", "sql", "nosql",
                "oop", "solid", "agile", "scrum", "sdk", "cli", "ide", "ssl", "tls", "dns",
                "backend", "frontend", "fullstack", "client", "server", "database", "framework",
                "library", "module", "modules", "service", "services", "system", "token", "session",
                "cookie", "cache", "caching", "user", "users", "admin", "model", "models", "data",
                "dataset", "schema", "table", "query", "index", "queue", "worker", "async",
                "webhook", "endpoint", "router", "controller", "middleware", "component",
                "interface", "script", "pipeline", "cloud", "online", "offline", "website",
                "webapp", "mobile", "desktop", "browser", "video", "audio", "media", "file",
                "upload", "download", "login", "logout", "realtime", "dashboard", "report",
                "testing", "unit", "integration", "deploy", "deployment", "hosting", "domain",
                "socket", "thread", "process", "request", "response", "header", "payload",
            }
            entity_candidates: Set[str] = set()
            # Acronyms & hyphenated model/method names (e.g. CEFR, SM-2, RESTful, FastAPI, PostgreSQL)
            for m in re.findall(
                r"\b(?:[A-Z]{2,}[0-9-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]{2,}-\d+)\b",
                asserted_text,
            ):
                entity_candidates.add(m.lower())

            # Non-sentence-initial ASCII capitalized proper nouns (e.g. Blockchain, Ethereum, MongoDB, Kubernetes)
            for match in re.finditer(r"(?<![.?!:\n]\s)(?<!^)\b([A-Z][a-z]{3,})\b", asserted_text):
                word = match.group(1)
                if word.isascii():
                    entity_candidates.add(word.lower())

            for ent in entity_candidates:
                if ent in allowed_generic:
                    continue
                if ent not in corpus_lower:
                    return True, f"unsupported_entity:{ent}"

        return False, ""

    def _verify_and_reground_questions(
        self,
        db: Optional[Session],
        project: ThesisProject,
        questions: List[GeneratedQuestionItem],
        active_chunks: List[DocumentChunk],
        min_evidence_sim: float = 0.53,
    ) -> List[Tuple[GeneratedQuestionItem, float]]:
        """
        Verify each question's premise against the thesis corpus and re-ground its source_chunk_ids
        using scoped vector retrieval (bge-m3 + pgvector) whenever LLM citations are missing,
        invalid, or mismatched. Drops questions whose premise has no real evidence in the thesis.
        """
        if not questions or not active_chunks:
            return []

        chunks_by_id = {c.id: c for c in active_chunks}
        substantive_ids = {c.id for c in self._get_substantive_chunks(active_chunks)}

        # Build thesis-only corpus vocabulary & numbers (source of truth = document chunks + title)
        corpus_parts = [project.title or "", project.topic or ""]
        for c in active_chunks:
            if c.section_title:
                corpus_parts.append(c.section_title)
            if c.text:
                corpus_parts.append(c.text)
        corpus_lower = " ".join(corpus_parts).lower()
        corpus_numbers = {
            self._normalize_number_str(n)
            for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", corpus_lower)
        }

        has_vector_index = (
            db is not None
            and any(getattr(c, "embedding", None) is not None for c in active_chunks)
        )

        query_embeddings: List[List[float]] = []
        if has_vector_index:
            try:
                query_texts = [
                    f"{q.question_text}\n{q.expected_answer_outline}" for q in questions
                ]
                query_embeddings = embedding_service.embed_batch(query_texts)
            except Exception as emb_err:
                logger.warning(f"Batch embedding failed during question grounding: {emb_err}")
                has_vector_index = False

        verified: List[Tuple[GeneratedQuestionItem, float]] = []

        for idx, q in enumerate(questions):
            # 1. Premise sanity check (rejects fabricated metrics or unmentioned technologies)
            unsupported, reason = self._has_unsupported_premise(
                q.question_text, corpus_lower, corpus_numbers
            )
            if unsupported:
                self._record_drop(f"premise:{reason}")
                logger.info(
                    f"Dropped unsupported question ({reason}): {q.question_text[:90]}"
                )
                continue

            q_tokens = self._question_content_tokens(q.question_text)

            if has_vector_index and idx < len(query_embeddings):
                q_emb = query_embeddings[idx]
                retrieved = chunk_repo.search_similar_chunks(
                    db=db,
                    project_id=project.id,
                    query_embedding=q_emb,
                    top_k=6,
                )
                # Prefer substantive chunks over TOC/cover noise
                sub_retrieved = [(c, s) for c, s in retrieved if c.id in substantive_ids]
                ranked_hits = sub_retrieved if sub_retrieved else retrieved
                if not ranked_hits:
                    continue

                # Prefer specific body sections over generic summary/conclusion when scores are nearly tied
                q_is_summary = any(
                    k in q.question_text.lower()
                    for k in ("kết luận", "hạn chế", "tổng quan", "mục tiêu", "chưa triển khai", "hướng phát triển")
                )
                if not q_is_summary and len(ranked_hits) > 1:
                    top_c, top_s = ranked_hits[0]
                    top_sec = (top_c.section_title or "").strip().lower()
                    if any(g in top_sec for g in ("kết luận", "phần mở đầu", "mở đầu")):
                        for alt_c, alt_s in ranked_hits[1:]:
                            alt_sec = (alt_c.section_title or "").strip().lower()
                            if (
                                not any(g in alt_sec for g in ("kết luận", "phần mở đầu", "mở đầu"))
                                and alt_s >= (top_s - 0.05)
                            ):
                                ranked_hits = [(alt_c, alt_s)] + [h for h in ranked_hits if h[0].id != alt_c.id]
                                break

                best_chunk, best_sim = ranked_hits[0]

                # Evaluate LLM's own cited chunks against real embeddings
                valid_cited: List[Tuple[DocumentChunk, float]] = []
                for cid in q.source_chunk_ids:
                    c_obj = chunks_by_id.get(cid)
                    if c_obj is None or cid not in substantive_ids:
                        continue
                    c_emb = getattr(c_obj, "embedding", None)
                    if c_emb is not None:
                        c_sim = self._cosine_similarity(q_emb, c_emb)
                        valid_cited.append((c_obj, c_sim))

                valid_cited.sort(key=lambda pair: pair[1], reverse=True)
                best_cited_sim = valid_cited[0][1] if valid_cited else 0.0

                # Re-ground if LLM omitted citation, cited noise, or swapped to a clearly weaker chunk (> 0.09 gap)
                if valid_cited and best_cited_sim >= min_evidence_sim and best_cited_sim >= (best_sim - 0.09):
                    final_chunks = [c for c, s in valid_cited if s >= (best_cited_sim - 0.04)][:2]
                    evidence_sim = best_cited_sim
                else:
                    final_chunks = [best_chunk]
                    if len(ranked_hits) > 1 and ranked_hits[1][1] >= (best_sim - 0.03):
                        final_chunks.append(ranked_hits[1][0])
                    evidence_sim = best_sim

                # Hard evidence floor: calibrate automatically between anisotropic neural embeddings (bge-m3)
                # and zero-mean offline hashed embeddings (where unrelated chunks score < 0.25)
                matched_text_tokens = self._question_content_tokens(
                    " ".join(f"{c.section_title or ''} {c.text or ''}" for c in final_chunks)
                )
                shared_lex_count = len(q_tokens & matched_text_tokens) if q_tokens else 0
                is_zero_mean_space = ranked_hits[-1][1] < 0.25

                if is_zero_mean_space:
                    if evidence_sim < 0.12 or shared_lex_count < 1:
                        self._record_drop("grounding:offline_low_evidence")
                        logger.info(
                            f"Dropped offline low-evidence question (sim={evidence_sim:.3f}, lex={shared_lex_count}): {q.question_text[:90]}"
                        )
                        continue
                else:
                    if evidence_sim < min_evidence_sim:
                        self._record_drop("grounding:low_evidence")
                        logger.info(
                            f"Dropped low-evidence question (sim={evidence_sim:.3f}): {q.question_text[:90]}"
                        )
                        continue
                    if evidence_sim < 0.60 and q_tokens and shared_lex_count == 0:
                        self._record_drop("grounding:borderline_zero_lex")
                        logger.info(
                            f"Dropped borderline question with zero lexical overlap (sim={evidence_sim:.3f}): {q.question_text[:90]}"
                        )
                        continue

                new_chunk_ids = [c.id for c in final_chunks]
                if set(new_chunk_ids) != set(q.source_chunk_ids):
                    # When sources were re-grounded, verify outline premise & sanitize stale markers against new sources
                    cleaned_outline = self._strip_internal_source_markers(q.expected_answer_outline)
                    outline_unsupported, _ = self._has_unsupported_premise(
                        cleaned_outline, corpus_lower, corpus_numbers
                    )
                    if outline_unsupported or self._has_negation_contradiction(q.question_text, final_chunks):
                        if self._has_negation_contradiction(q.question_text, final_chunks):
                            self._record_drop("reground:negation_contradiction")
                            continue
                        q.expected_answer_outline = self._extract_and_normalize_outline(
                            item={"expected_answer_outline": ""},
                            question_text=q.question_text,
                            topic_competency=q.topic_competency,
                            difficulty=q.difficulty,
                            matched_chunks=final_chunks,
                        )
                    else:
                        q.expected_answer_outline = cleaned_outline

                q.source_chunk_ids = new_chunk_ids
                verified.append((q, evidence_sim))
            else:
                # Offline / unit-test lexical re-grounding against active chunks
                cand_pool = [c for c in active_chunks if c.id in substantive_ids] or active_chunks
                comb_tokens = self._question_content_tokens(
                    f"{q.question_text} {q.expected_answer_outline}"
                )
                scored_lex: List[Tuple[DocumentChunk, float]] = []
                for c in cand_pool:
                    c_tokens = self._question_content_tokens(
                        f"{c.section_title or ''} {c.text or ''}"
                    )
                    if not comb_tokens or not c_tokens:
                        ov = 0.0
                    else:
                        ov = len(comb_tokens & c_tokens) / max(1, min(len(comb_tokens), len(c_tokens)))
                    scored_lex.append((c, ov))

                scored_lex.sort(key=lambda pair: pair[1], reverse=True)
                if not scored_lex or scored_lex[0][1] <= 0.0:
                    self._record_drop("grounding:lexical_ungrounded")
                    logger.info(
                        f"Dropped lexically ungrounded question: {q.question_text[:90]}"
                    )
                    continue

                best_chunk, best_ov = scored_lex[0]
                cited_scores = [
                    (c, ov) for c, ov in scored_lex if c.id in set(q.source_chunk_ids)
                ]
                if cited_scores and cited_scores[0][1] >= max(0.15, best_ov - 0.10):
                    q.source_chunk_ids = [cited_scores[0][0].id]
                    verified.append((q, 0.60 + cited_scores[0][1] * 0.3))
                else:
                    if self._has_negation_contradiction(q.question_text, [best_chunk]):
                        self._record_drop("reground:negation_contradiction")
                        continue
                    q.source_chunk_ids = [best_chunk.id]
                    q.expected_answer_outline = self._strip_internal_source_markers(q.expected_answer_outline)
                    verified.append((q, 0.60 + best_ov * 0.3))

        return verified

    def _token_overlap_metrics(self, tokens_a: Set[str], tokens_b: Set[str]) -> Tuple[float, float]:
        """Return (jaccard, overlap_coefficient) between two token sets."""
        if not tokens_a or not tokens_b:
            return 0.0, 0.0
        inter = len(tokens_a & tokens_b)
        union = len(tokens_a | tokens_b)
        min_len = min(len(tokens_a), len(tokens_b))
        jaccard = (inter / union) if union > 0 else 0.0
        overlap = (inter / min_len) if min_len > 0 else 0.0
        return jaccard, overlap

    def _deduplicate_by_answer_equivalence(
        self,
        scored_questions: List[Tuple[GeneratedQuestionItem, float]],
    ) -> List[Tuple[GeneratedQuestionItem, float]]:
        """
        Deduplicate questions by asking: 'Can the student reuse the same answer for both?'
        Uses both question_text and expected_answer_outline (bge-m3 semantic similarity + lexical),
        keeping the better-grounded / more concrete question when a duplicate is detected, while
        preserving two questions about the same component if their expected evidence differs.
        """
        if len(scored_questions) <= 1:
            return list(scored_questions)

        # Rank higher-quality / better-grounded questions first so duplicates drop the weaker one
        ranked = sorted(
            scored_questions,
            key=lambda pair: (
                pair[1] + min(0.05, len(pair[0].expected_answer_outline or "") / 4000.0),
                len(pair[0].question_text or ""),
            ),
            reverse=True,
        )

        n = len(ranked)
        q_embs: List[List[float]] = []
        o_embs: List[List[float]] = []
        use_embeddings = False
        try:
            norm_qs = [
                re.sub(r"['\"‘“][^'\"’”]{15,}['\"’”]", " ", q.question_text or "").strip()
                for q, _ in ranked
            ]
            all_texts = norm_qs + [
                q.expected_answer_outline or q.question_text for q, _ in ranked
            ]
            all_embs = embedding_service.embed_batch(all_texts)
            if len(all_embs) == 2 * n:
                q_embs = all_embs[:n]
                o_embs = all_embs[n:]
                use_embeddings = True
        except Exception as emb_err:
            logger.debug(f"Outline dedup falling back to lexical overlap: {emb_err}")

        kept: List[Tuple[GeneratedQuestionItem, float]] = []
        kept_meta: List[Tuple[Set[str], Set[str], Set[int], Optional[List[float]], Optional[List[float]]]] = []

        for idx, (cand_q, cand_score) in enumerate(ranked):
            cand_q_toks = self._question_content_tokens(cand_q.question_text)
            cand_o_toks = self._question_content_tokens(cand_q.expected_answer_outline)
            cand_src = set(cand_q.source_chunk_ids)
            cand_q_emb = q_embs[idx] if use_embeddings else None
            cand_o_emb = o_embs[idx] if use_embeddings else None

            is_dup = False
            for k_q_toks, k_o_toks, k_src, k_q_emb, k_o_emb in kept_meta:
                same_source = bool(cand_src & k_src)
                q_lex_j, q_lex_ov = self._token_overlap_metrics(cand_q_toks, k_q_toks)
                o_lex_j, o_lex_ov = self._token_overlap_metrics(cand_o_toks, k_o_toks)
                q_lex_dup = (
                    q_lex_j >= 0.55
                    or (min(len(cand_q_toks), len(k_q_toks)) >= 4 and q_lex_ov >= 0.78)
                    or (2 <= min(len(cand_q_toks), len(k_q_toks)) <= 3 and q_lex_ov == 1.0)
                )

                if use_embeddings and cand_q_emb is not None and k_q_emb is not None:
                    q_sim = self._cosine_similarity(cand_q_emb, k_q_emb)
                    o_sim = self._cosine_similarity(cand_o_emb, k_o_emb)

                    # 1. Virtually identical question text (even if one outline is concrete and the other instructional)
                    if q_sim >= 0.88 or (q_lex_dup and q_sim >= 0.80):
                        is_dup = True
                        break
                    # 2. Very similar question AND similar answer outline (or same source chunk with overlapping outline)
                    if q_sim >= 0.80 and o_sim >= 0.74:
                        is_dup = True
                        break
                    if same_source and o_sim >= 0.73 and (q_sim >= 0.70 or o_lex_ov >= 0.45):
                        is_dup = True
                        break
                    # 3. Different wording, but student would give essentially the same answer
                    if o_sim >= 0.85 and (q_sim >= 0.72 or same_source):
                        is_dup = True
                        break
                    # 4. Lexical near-duplicate whose outline also overlaps (preserves same-entity, different-evidence pairs)
                    if q_lex_dup and (o_sim >= 0.72 or o_lex_ov >= 0.50):
                        is_dup = True
                        break
                else:
                    # Offline lexical answer-equivalence fallback
                    if q_lex_dup and (o_lex_ov >= 0.45 or not cand_o_toks or not k_o_toks):
                        is_dup = True
                        break
                    if o_lex_j >= 0.55 and (same_source or o_lex_ov >= 0.75 or q_lex_j >= 0.35):
                        is_dup = True
                        break

            if not is_dup:
                kept.append((cand_q, cand_score))
                kept_meta.append((cand_q_toks, cand_o_toks, cand_src, cand_q_emb, cand_o_emb))

        return kept

    def _diversify_question_openers(self, questions: List[GeneratedQuestionItem]) -> None:
        """
        Fix repetitive 'Bạn có thể ... không?' phrasing in place (> 2 occurrences)
        without discarding good topics.
        """
        opener_pattern = re.compile(r"^\s*Bạn có thể\s+", re.IGNORECASE)
        replacements = [
            "Hãy ",
            "Đề nghị bạn ",
            "Cụ thể, bạn hãy ",
        ]
        seen_ban_co_the = 0
        rep_idx = 0

        for q in questions:
            if opener_pattern.match(q.question_text):
                seen_ban_co_the += 1
                if seen_ban_co_the > 2:
                    rewritten = opener_pattern.sub(replacements[rep_idx % len(replacements)], q.question_text, count=1)
                    rewritten = re.sub(r"\s+(?:được\s+)?không\s*\?$", "?", rewritten.strip(), flags=re.IGNORECASE)
                    q.question_text = rewritten
                    rep_idx += 1

    _CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

    def _has_substantive_formula_or_table_body(self, chunks: List[DocumentChunk]) -> bool:
        """
        Check whether matched chunks actually contain the underlying equation, variables,
        or table data — rather than just a bare caption/numbering reference.
        """
        for c in chunks:
            text = re.sub(r"\s+", " ", (c.text or "").strip())
            # Strip figure/table/formula labels to measure real explanatory/mathematical content
            stripped = re.sub(
                r"\b(?:hình|bảng|sơ đồ|biểu đồ|công thức|phương trình)\s*(?:pl)?\(?\d+(?:\.\d+)*\)?[.:]?",
                " ",
                text,
                flags=re.IGNORECASE,
            ).strip()
            has_math_or_metrics = bool(
                re.search(r"(?:=|∑|Σ|×|\bround\(|\d+\s*(?:%|ms|req/s|mẫu|người))", stripped, re.IGNORECASE)
            )
            word_count = len(re.findall(r"\w{2,}", stripped))
            if (has_math_or_metrics and word_count >= 10) or word_count >= 22:
                return True
        return False

    def _has_negation_contradiction(
        self,
        question_text: str,
        chunks: List[DocumentChunk],
    ) -> bool:
        """
        Detect questions that positively assume the student already performed something
        that the thesis explicitly states was NOT done ('chưa được kiểm thử ở quy mô tải lớn').
        """
        q_lower = (question_text or "").lower()
        if any(
            w in q_lower
            for w in ("chưa", "không", "thiếu", "hạn chế", "nếu", "giả sử", "giả định", "vì sao chưa", "tại sao chưa")
        ):
            return False
        if "đã" not in q_lower:
            return False

        q_tokens = self._question_content_tokens(question_text)
        if len(q_tokens) < 3:
            return False

        for c in chunks:
            c_lower = (c.text or "").lower()
            for match in re.finditer(
                r"\bchưa\s+(?:được\s+|hỗ\s+trợ\s+|có\s+|thực\s+hiện\s+)?(.+?)(?=\s+(?:và|hoặc|nhưng|cũng\s+như)\s+chưa\b|[.,;:\n]|$)",
                c_lower,
            ):
                neg_clause = match.group(1).strip()
                if len(neg_clause) < 8:
                    continue
                neg_tokens = self._question_content_tokens(neg_clause[:80])
                if len(neg_tokens) >= 3:
                    inter = len(q_tokens & neg_tokens)
                    if inter >= 3 and (inter / len(neg_tokens)) >= 0.70:
                        return True
        return False

    def _detect_spoken_question_issues(
        self,
        question_text: str,
        matched_chunks: List[DocumentChunk],
        all_chunks: List[DocumentChunk],
    ) -> Tuple[str, str]:
        """
        Audit a candidate question against the Spoken-Aloud Defense Standard:
        A professor must be able to read the question aloud directly to the student without
        looking up internal chunk IDs or opaque numbering, and in 2nd-person defense voice.
        Returns ('ok' | 'rewrite' | 'drop', reason).
        """
        q_text = (question_text or "").strip()
        if len(q_text) < 15:
            return "drop", "too_short"

        q_lower = q_text.lower()

        # 1. Broken/dangling fragment (e.g. from naive prefix stripping: "đã chỉ ra kết quả...?")
        if re.match(r"^(?:đã|đang|sẽ|vừa|cũng|và|nhưng|hoặc)\s+", q_lower):
            return "drop", "dangling_fragment"

        # 2. Negation contradiction with source document (unfixable false premise -> drop)
        ref_pool = matched_chunks if matched_chunks else all_chunks
        if self._has_negation_contradiction(q_text, ref_pool):
            return "drop", "negation_contradiction"

        # 3. Internal chunk / source alias / TOC section-number or section-personification leak
        # ("Từ chunk #603", "[S1]", "Nội dung chính của Mục 2", "Mục Lý do chọn đề tài đã nêu...")
        if (
            re.search(r"\bchunk\b", q_lower)
            or re.search(r"#\s*\d+", q_text)
            or re.search(r"\bS\d{1,2}\b", q_text)
            or re.search(r"\b(?:từ|theo|trong|ở|tại)\s+(?:đoạn\s+trích|nguồn)\s*\w*\d*", q_lower)
            or re.search(r"\b(?:mục|chương|phần)\s+\d+(?:\.\d+)*\b", q_lower)
            or re.match(
                r"^\s*(?:trong\s+|ở\s+|theo\s+)?(?:mục|chương|phần|tiểu\s+mục)\s+.{2,55}?\s+(?:đã|nêu|trình\s+bày|giới\s+thiệu|đề\s+cập|mô\s+tả|chỉ\s+ra|giới\s+hạn)\b",
                q_lower,
            )
        ):
            return "rewrite", "chunk_or_source_id_leak"

        # 4. CJK character leakage in question text
        if self._CJK_RE.search(q_text):
            return "rewrite", "cjk_leak"

        # 5. Blind equation / table / figure numbering ("Mô tả công thức (2.2)", "công thức tính điểm (2.2) và (2.3)")
        if re.search(
            r"\b(?:công\s+thức|biểu\s+thức|phương\s+trình|bảng|hình|sơ\s+đồ|biểu\s+đồ)(?:\s+[^\d?.!,;:()]{1,30})?\s*\(\d+(?:\.\d+)+\)"
            r"|\b(?:công\s+thức|biểu\s+thức|phương\s+trình|bảng|hình|sơ\s+đồ|biểu\s+đồ)\s+\d+(?:\.\d+)+",
            q_lower,
        ):
            check_chunks = matched_chunks
            if not check_chunks and all_chunks:
                q_toks = self._question_content_tokens(q_text)
                ranked = sorted(
                    all_chunks,
                    key=lambda c: len(q_toks & self._question_content_tokens(f"{c.section_title or ''} {c.text or ''}")),
                    reverse=True,
                )
                check_chunks = ranked[:2]
            if not self._has_substantive_formula_or_table_body(check_chunks):
                return "drop", "blind_ref_without_substance"
            return "rewrite", "blind_numbering_ref"

        # 6. Third-person reading-comprehension framing ("tác giả đã khảo sát...")
        if re.search(r"\btác\s+giả\b", q_lower):
            return "rewrite", "third_person_author"

        # 7. Rote textbook/slide recitation imperative ("Mô tả công nghệ và lợi ích của nó.")
        if re.search(
            r"(?:mô\s+tả|trình\s+bày|nêu)\s+(?:công\s+nghệ|công\s+thức|cơ\s+chế)?\s*và\s+(?:lợi\s+ích|cách\s+hoạt\s+động)\s+của\s+nó",
            q_lower,
        ):
            return "rewrite", "rote_recitation"

        return "ok", ""

    def _call_ollama_rewrite_questions(
        self,
        project: ThesisProject,
        items_to_rewrite: List[Tuple[int, GeneratedQuestionItem, List[DocumentChunk], str]],
    ) -> Dict[int, Dict[str, str]]:
        """
        Ask local Ollama to rewrite flawed candidate questions from their actual source text
        so they meet the spoken-aloud defense standard. Never uses naive regex truncation.
        """
        if not items_to_rewrite:
            return {}

        sys_prompt = (
            "Bạn là Giảng viên Phản biện Đồ án Tốt nghiệp. Nhiệm vụ: Viết lại các câu hỏi bị lỗi diễn đạt "
            "dựa trên ĐOẠN NGUỒN tương ứng sao cho giảng viên đọc thành tiếng trực tiếp cho sinh viên nghe thật tự nhiên.\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. TUYỆT ĐỐI KHÔNG viết chữ 'chunk', '#số', 'S1/S2', 'tác giả', hoặc số hiệu trơ trọi như 'công thức (2.2)', 'bảng 3.3'.\n"
            "2. Hỏi trực tiếp sinh viên bằng ngôi 'bạn', kết thúc bằng dấu '?', 100% tiếng Việt (không dùng chữ Hán).\n"
            "3. Chuyển từ hỏi kể lại văn bản sang hỏi bảo vệ đồ án (hỏi phát hiện nào ảnh hưởng đến thiết kế, yêu cầu nào dẫn tới quyết định chọn công cụ, lấy 1 ví dụ cụ thể để giải thích cơ chế, hoặc từ kết quả hiện có rút ra kết luận gì và cần đo thêm gì).\n"
            "4. Trả về JSON duy nhất: {\"rewritten\": [{\"idx\": 0, \"question_text\": \"...\", \"expected_answer_outline\": \"- Ý 1...\\n- Ý 2...\"}]}"
        )

        blocks = [f"Đề tài: {project.title} ({project.topic or 'Đại học'})"]
        for idx, q, src_chunks, reason in items_to_rewrite:
            src_text = " | ".join(
                re.sub(r"\s+", " ", (c.text or "").strip())[:380] for c in src_chunks[:2]
            )
            blocks.append(
                f"\n[idx={idx} | Lỗi cần sửa: {reason}]\n"
                f"- Câu gốc: {q.question_text}\n"
                f"- Nội dung nguồn: {src_text or 'Không có đoạn nguồn riêng'}"
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "\n".join(blocks)},
            ],
            "format": LLMRewriteBatchSchema.model_json_schema(),
            "stream": False,
            "options": {
                "num_ctx": 16384,
                "temperature": 0.35,
                "repeat_penalty": 1.1,
                "num_predict": 1400,
            },
        }

        try:
            with httpx.Client(timeout=min(90.0, self.timeout)) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                raw = resp.json().get("message", {}).get("content", "").strip()
            rewritten_items, _ = self._extract_items(raw, key="rewritten")
            if not rewritten_items:
                return {}
            out: Dict[int, Dict[str, Any]] = {}
            for entry in rewritten_items:
                if isinstance(entry, dict) and str(entry.get("idx", "")).isdigit():
                    raw_outline = entry.get("expected_answer_outline")
                    if isinstance(raw_outline, list):
                        outline_str = "\n".join(
                            f"- {str(x).strip().lstrip('-•* ').strip()}"
                            for x in raw_outline
                            if str(x or "").strip()
                        )
                    else:
                        outline_str = str(raw_outline or "").strip()
                    out[int(entry["idx"])] = {
                        "question_text": str(entry.get("question_text") or "").strip(),
                        "expected_answer_outline": outline_str,
                    }
            return out
        except Exception as err:
            logger.info(f"Spoken-question LLM rewrite unavailable or failed: {err}")
            return {}

    @staticmethod
    def _strip_internal_source_markers(text: str) -> str:
        """Remove leaked internal source IDs ('[S1]', 'chunk #603', '#603') from outlines and topic labels."""
        if not text:
            return ""
        cleaned = re.sub(r"\[\s*S\d{1,2}\s*\]", "", text)
        cleaned = re.sub(r"\b(?:từ|theo|trong|ở|tại)\s+chunk\s*#?\s*\d+\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bchunk\s*#?\s*\d+\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\(\s*S\d{1,2}(?:\s*,\s*S\d{1,2})*\s*\)", "", cleaned)
        cleaned = re.sub(r"\bS\d{1,2}\b", "", cleaned)
        cleaned = re.sub(r"#\s*\d+", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
        return cleaned.strip()

    def _audit_and_refine_spoken_questions(
        self,
        project: ThesisProject,
        questions: List[GeneratedQuestionItem],
        active_chunks: List[DocumentChunk],
        allow_llm_rewrite: bool = True,
    ) -> List[GeneratedQuestionItem]:
        """
        Unified spoken-aloud quality gate applied to both LLM-generated and fallback questions.
        Cleans CJK artifacts in outlines, drops unfixable false-premise/empty-reference items,
        attempts source-grounded LLM rewrite for salvageable phrasing flaws, and re-verifies.
        """
        if not questions:
            return []

        chunks_by_id = {c.id: c for c in active_chunks}
        substantive_pool = self._get_substantive_chunks(active_chunks) or active_chunks

        clean_list: List[Optional[GeneratedQuestionItem]] = [None] * len(questions)
        to_rewrite: List[Tuple[int, GeneratedQuestionItem, List[DocumentChunk], str]] = []

        for idx, q in enumerate(questions):
            # Sanitize stray CJK characters and leaked internal source tags ('chunk #603', '[S1]') in topic & outline
            if q.topic_competency:
                cleaned_topic = self._strip_internal_source_markers(self._CJK_RE.sub("", q.topic_competency))
                if cleaned_topic != q.topic_competency:
                    q.topic_competency = self._sanitize_topic_competency(cleaned_topic, q.question_text, q.difficulty)

            if q.expected_answer_outline:
                has_cjk = bool(self._CJK_RE.search(q.expected_answer_outline))
                cleaned_outline = self._strip_internal_source_markers(
                    self._CJK_RE.sub("", q.expected_answer_outline)
                )
                if has_cjk or cleaned_outline != q.expected_answer_outline.strip():
                    matched_for_outline = [chunks_by_id[cid] for cid in q.source_chunk_ids if cid in chunks_by_id]
                    q.expected_answer_outline = self._extract_and_normalize_outline(
                        item={"expected_answer_outline": cleaned_outline if len(cleaned_outline) >= 35 else ""},
                        question_text=q.question_text,
                        topic_competency=q.topic_competency,
                        difficulty=q.difficulty,
                        matched_chunks=matched_for_outline,
                    )

            matched = [chunks_by_id[cid] for cid in q.source_chunk_ids if cid in chunks_by_id]
            if not matched and substantive_pool:
                q_toks = self._question_content_tokens(f"{q.question_text} {q.expected_answer_outline}")
                if q_toks:
                    best_c = max(
                        substantive_pool,
                        key=lambda c: len(q_toks & self._question_content_tokens(f"{c.section_title or ''} {c.text or ''}")),
                    )
                    matched = [best_c]

            status, reason = self._detect_spoken_question_issues(
                q.question_text, matched, substantive_pool
            )
            if status == "ok":
                clean_list[idx] = q
            elif status == "rewrite" and allow_llm_rewrite and matched:
                to_rewrite.append((idx, q, matched, reason))
            else:
                self._record_drop(f"audit:{reason}")
                logger.info(f"Blocked question failing spoken audit ({reason}): {q.question_text[:90]}")

        if to_rewrite:
            rewritten_map = self._call_ollama_rewrite_questions(project, to_rewrite)
            for idx, orig_q, matched, orig_reason in to_rewrite:
                rw = rewritten_map.get(idx)
                if not rw or not rw.get("question_text"):
                    self._record_drop(f"rewrite_missing:{orig_reason}")
                    logger.info(
                        f"Dropped question after unsuccessful rewrite ({orig_reason}): {orig_q.question_text[:90]}"
                    )
                    continue

                new_q_text = re.sub(r"\b[Mm]ình (?:cần|muốn)\b", "Cần", rw["question_text"].strip())
                recheck_status, recheck_reason = self._detect_spoken_question_issues(
                    new_q_text, matched, substantive_pool
                )
                if recheck_status != "ok":
                    self._record_drop(f"rewrite_failed:{recheck_reason}")
                    logger.info(
                        f"Dropped rewritten question still failing audit ({recheck_reason}): {new_q_text[:90]}"
                    )
                    continue

                orig_q.question_text = new_q_text
                if rw.get("expected_answer_outline"):
                    cleaned_rw_outline = self._strip_internal_source_markers(
                        self._CJK_RE.sub("", rw["expected_answer_outline"])
                    )
                    orig_q.expected_answer_outline = self._extract_and_normalize_outline(
                        item={"expected_answer_outline": cleaned_rw_outline},
                        question_text=new_q_text,
                        topic_competency=orig_q.topic_competency,
                        difficulty=orig_q.difficulty,
                        matched_chunks=matched,
                    )
                clean_list[idx] = orig_q

        return [q for q in clean_list if q is not None]

    def _classify_cognitive_difficulty(
        self,
        question_text: str,
        outline_text: str,
    ) -> QuestionDifficulty:
        """
        Determine question difficulty AFTER question + outline exist, based on what cognitive
        work the student must actually perform to answer (applicable across all majors):
        - HARD: Defend trade-offs, interpret limits of evidence/generalizability, analyze risks/edge cases, or reason through a hypothetical scenario.
        - MEDIUM: Explain why a method/tool/design was chosen, connect findings to design decisions, or walk through how a mechanism handles a concrete case.
        - EASY: Summarize problem context, objectives, scope boundaries, or recount/list features, results, or admitted limitations.
        """
        q_lower = (question_text or "").strip().lower()
        o_lower = (outline_text or "").strip().lower()
        combined = f"{q_lower} {o_lower}"

        # 1. Strong HARD signals in the question itself (requires genuine critique / counterfactual / evidence limit / edge cases)
        hard_q_patterns = (
            r"\b(?:nếu|giả sử|giả định|trong trường hợp|khi mở rộng|khi quy mô|khi có|khi lượng|khi xảy ra|biến động bất lợi)\b",
            r"kết luận\s+(?:được\s+gì|nào|đến\s+đâu|chắc\s+chắn)",
            r"cần\s+(?:đo|kiểm\s+chứng|khảo\s+sát|thu\s+thập|thử\s+nghiệm|đo\s+kiểm)\s+(?:thêm\s+)?gì",
            r"(?:cần\s+thêm|vẫn\s+cần)\s+(?:phép\s+đo|bằng\s+chứng|dữ\s+liệu|đo\s+kiểm)",
            r"ảnh\s+hưởng\s+(?:như\s+)?thế\s+nào\s+đến\s+(?:kết\s+luận|độ\s+chính\s+xác|độ\s+tin\s+cậy|tính\s+khách\s+quan|khả\s+năng\s+khái\s+quát|tính\s+ổn\s+định)",
            r"\b(?:đánh\s+đổi|trade-?off|điểm\s+nghẽn|rủi\s+ro\s+(?:lớn\s+nhất|nghiêm\s+trọng|tiềm\s+ẩn|kỹ\s+thuật)|rò\s+rỉ\s+dữ\s+liệu|sai\s+lệch|xung\s+đột\s+dữ\s+liệu|lỗ\s+hổng)\b",
            r"\b(?:xử\s+lý\s+ngoại\s+lệ|tình\s+huống\s+ngoại\s+lệ|edge\s*cases?|quá\s+tải|chịu\s+tải|khả\s+năng\s+mở\s+rộng|mất\s+kết\s+nối|gặp\s+sự\s+cố)\b",
        )
        if any(re.search(pat, q_lower) for pat in hard_q_patterns):
            return QuestionDifficulty.HARD

        # Multi-part critique: asks both cause/mechanism/difficulty AND failure/limitation/mitigation/trade-off
        has_why_or_how = bool(
            re.search(
                r"\b(?:vì sao|tại sao|làm thế nào|bằng cách nào|cơ sở nào|căn cứ nào|như thế nào|nguyên nhân)\b",
                q_lower,
            )
        )
        has_critique_tail = bool(
            re.search(
                r"\b(?:hạn chế|nhược điểm|rủi ro|khắc phục|dự phòng|chưa giải quyết triệt để|lộ trình nâng cấp|sự cố|thất bại|giới hạn của)\b",
                q_lower,
            )
        )
        if has_why_or_how and has_critique_tail and not re.search(r"\bnhững\s+hạn\s+chế\s+nào\b", q_lower):
            return QuestionDifficulty.HARD

        # Also promote to HARD if question asks about impact/validity/stability AND outline explicitly requires trade-off/mitigation analysis
        if re.search(r"\b(?:tính ổn định|độ nhạy|độ tin cậy|khắt khe và khách quan nhất|hiệu năng|bảo mật)\b", q_lower) and any(
            k in o_lower for k in ("kịch bản dự phòng", "hạn chế cốt lõi", "lộ trình phát triển", "phòng ngừa", "điểm nghẽn", "đánh đổi")
        ):
            return QuestionDifficulty.HARD

        # 2. Pure recall / listing / summarizing patterns -> EASY (even if about testing, tech stack, or limitations!)
        is_pure_recall_opener = bool(
            re.search(
                r"\b(?:tóm tắt mục tiêu|phạm vi .* giới hạn|bao gồm những nội dung|tập trung vào bài toán nào|"
                r"sử dụng những công nghệ|tích hợp các module|chỉ ra những hạn chế nào|những hạn chế nào|"
                r"đề cập đến hướng phát triển|đối tượng thụ hưởng)\b",
                q_lower,
            )
        )
        has_reasoning_demand = bool(
            re.search(
                r"\b(?:vì sao|tại sao|lý do|cơ sở nào|căn cứ nào|thay vì|so sánh|khác biệt cốt lõi|"
                r"ảnh hưởng nhiều nhất|lấy một (?:ví dụ|chức năng|câu trả lời|trường hợp)|đưa ra (?:một )?ví dụ|"
                r"tối ưu|cải thiện|khắc phục|giải thích cách|đảm bảo tính|kiểm chứng)\b",
                q_lower,
            )
        )
        if is_pure_recall_opener and not has_reasoning_demand:
            return QuestionDifficulty.EASY

        # 3. MEDIUM signals: rationale, optimization, comparison, mechanism walkthrough, applying to a concrete case
        medium_q_patterns = (
            r"\b(?:vì sao|tại sao|lý do|cơ sở nào|căn cứ nào|thúc đẩy|quyết định chọn|quyết định sử dụng|lựa chọn)\b",
            r"\b(?:so sánh|thay vì|khác biệt cốt lõi|ưu nhược điểm)\b",
            r"\b(?:cơ chế|quy trình|luồng xử lý|vận hành|hoạt động như thế nào|tổ chức như thế nào|xử lý .* như thế nào|áp dụng .* như thế nào|triển khai .* như thế nào|sử dụng .* như thế nào)\b",
            r"\b(?:tối ưu|cải thiện|khắc phục|giải quyết|phân tích|đánh giá|tuân thủ|đảm bảo|kiểm chứng|điều kiện tiên quyết)\b",
            r"\b(?:ảnh hưởng (?:nhiều nhất|thế nào|ra sao)|lấy một (?:ví dụ|chức năng|câu trả lời|trường hợp)|đưa ra (?:một )?ví dụ|minh họa)\b",
        )
        if any(re.search(pat, q_lower) for pat in medium_q_patterns):
            return QuestionDifficulty.MEDIUM

        # Fallback: check outline complexity
        if any(k in combined for k in ("so sánh", "đánh đổi", "cơ chế", "quy trình", "kiểm chứng")):
            return QuestionDifficulty.MEDIUM

        return QuestionDifficulty.EASY

    def _infer_topic_from_content(
        self,
        question_text: str,
        outline_text: str,
        difficulty: QuestionDifficulty,
    ) -> str:
        """Infer an accurate 2-5 word Vietnamese topic label from both question and answer outline."""
        q_lower = (question_text or "").lower()
        combined = f"{q_lower} {(outline_text or '').lower()}"

        # Multi-technology stack overview (e.g. React + FastAPI + PostgreSQL together) -> Architecture & Tech
        tech_mentions = sum(
            1
            for t in ("react", "fastapi", "laravel", "celery", "vite", "tailwind", "docker", "nodejs", "python", "php")
            if t in combined
        )
        if tech_mentions >= 2 and any(k in q_lower for k in ("công nghệ", "kiến trúc", "nền tảng", "stack")):
            return "Kiến trúc & Công nghệ"

        keyword_map = [
            (("phạm vi", "ranh giới"), "Phạm vi nghiên cứu"),
            (("hạn chế", "điểm yếu", "chưa triển khai", "hướng phát triển", "nâng cấp", "cải tiến"), "Hạn chế & Hướng phát triển"),
            (("cefr", "sm-2", "spaced repetition", "thuật toán", "công thức", "tính điểm", "trọng số"), "Thuật toán & Mô hình tính toán"),
            (("kiểm thử", "test", "kiểm chứng", "benchmark", "jmeter", "p95", "thông lượng"), "Kiểm thử & Kiểm chứng"),
            (("bảo mật", "xác thực", "phân quyền", "jwt", "sanctum", "mã hóa", "an toàn", "khóa api"), "An toàn & Bảo mật"),
            (("hiệu năng", "hiệu suất", "mở rộng", "chịu tải", "autoscaling", "cdn", "cache", "chi phí", "scalability"), "Hiệu năng & Mở rộng"),
            (("postgresql", "mysql", "cơ sở dữ liệu", "csdl", "erd", "chuẩn hóa", "redis", "toàn vẹn dữ liệu"), "Thiết kế Cơ sở dữ liệu"),
            (("khảo sát", "mẫu", "số liệu", "chi nhánh", "thống kê", "thu thập dữ liệu", "người dùng mục tiêu"), "Khảo sát & Dữ liệu thực tế"),
            (("rủi ro", "ngoại lệ", "sự cố", "sai số", "biến động"), "Rủi ro & Xử lý ngoại lệ"),
            (("quy trình", "luồng xử lý", "nghiệp vụ", "bóc tách", "phụ đề", "asr", "nhận dạng giọng nói", "cơ chế xử lý", "celery", "tác vụ nền", "bất đồng bộ"), "Quy trình & Cơ chế xử lý"),
            (("kiến trúc", "mô hình", "mvc", "fastapi", "laravel", "react", "restful", "api", "nền tảng", "module", "ứng dụng web", "triển khai"), "Kiến trúc & Công nghệ"),
            (("mục tiêu", "cấp thiết", "bối cảnh", "lý do chọn", "hiện trạng"), "Bối cảnh & Mục tiêu"),
        ]
        for keys, label in keyword_map:
            if any(k in q_lower for k in keys):
                return label
        for keys, label in keyword_map:
            if any(k in combined for k in keys):
                return label

        if difficulty == QuestionDifficulty.EASY:
            return "Tổng quan đề tài"
        if difficulty == QuestionDifficulty.HARD:
            return "Phản biện & Đánh giá sâu"
        return "Nội dung chuyên môn"

    def _review_topic_competencies(self, questions: List[GeneratedQuestionItem]) -> None:
        """
        Review topic_competency after question + outline generation.
        Corrects placeholder labels, copy-pasted example labels, or labels that blatantly
        contradict the actual content of the question (e.g. 'Kiểm thử và bảo trì' on a
        future-work question), while allowing multiple questions to share an accurate topic.
        """
        if not questions:
            return

        label_counts: Dict[str, int] = {}
        for q in questions:
            key = (q.topic_competency or "").strip().lower()
            label_counts[key] = label_counts.get(key, 0) + 1

        dominant_copy_labels = {
            lbl
            for lbl, cnt in label_counts.items()
            if cnt >= 4 and (cnt / len(questions)) >= 0.45
        }

        for q in questions:
            cur_label = (q.topic_competency or "").strip()
            cur_lower = cur_label.lower()
            inferred = self._infer_topic_from_content(
                q.question_text, q.expected_answer_outline, q.difficulty
            )

            # Check whether the current label shares at least one root concept with the QUESTION or INFERRED topic
            # (never include expected_answer_outline here, otherwise generic words like 'ưu điểm' mask wrong labels like 'Công thức tính điểm'!)
            cur_tokens = self._question_content_tokens(cur_label)
            q_and_inf_tokens = self._question_content_tokens(
                f"{q.question_text} {inferred}"
            )
            is_blatant_mismatch = bool(cur_tokens) and not (cur_tokens & q_and_inf_tokens)

            # Also catch meta-pedagogical rubric instructions leaked into topic_competency ("Nâng cao kiến thức về...")
            has_meta_rubric_leak = bool(
                re.search(
                    r"(?:giải thích|làm rõ|chọn công cụ|xử lý giả định|giới hạn bằng chứng|lựa chọn giải pháp xử lý|kết quả đo/mẫu|"
                    r"nâng cao kiến thức|rèn luyện kỹ năng|củng cố kiến thức|kiến thức về|hiểu biết về)",
                    cur_lower,
                )
            )

            if cur_lower in dominant_copy_labels or has_meta_rubric_leak:
                q.topic_competency = inferred
            elif is_blatant_mismatch and inferred not in ("Tổng quan đề tài", "Nội dung chuyên môn", "Phản biện & Đánh giá sâu"):
                q.topic_competency = inferred
            elif cur_lower == "phạm vi nghiên cứu" and inferred != "Phạm vi nghiên cứu":
                q.topic_competency = inferred
            elif len(cur_label) < 3 or len(cur_label) > 45:
                q.topic_competency = inferred

    def _finalize_verified_questions(
        self,
        scored_questions: List[Tuple[GeneratedQuestionItem, float]],
        active_chunks: List[DocumentChunk],
        target_count: int = 12,
    ) -> List[GeneratedQuestionItem]:
        """
        Assign true cognitive difficulty from question + outline, trim excess if over target,
        diversify repeated openers, review topic labels, and sort monotonically Easy -> Medium -> Hard.
        """
        buckets: Dict[QuestionDifficulty, List[Tuple[GeneratedQuestionItem, float]]] = {
            QuestionDifficulty.EASY: [],
            QuestionDifficulty.MEDIUM: [],
            QuestionDifficulty.HARD: [],
        }
        for q, score in scored_questions:
            q.difficulty = self._classify_cognitive_difficulty(
                q.question_text, q.expected_answer_outline
            )
            buckets[q.difficulty].append((q, score))

        # Keep strongest grounded questions at the front of each bucket so trimming drops weakest first
        for tier in buckets:
            buckets[tier].sort(key=lambda pair: pair[1], reverse=True)

        easy_target = max(1, round(target_count * 0.25))
        hard_target = max(1, round(target_count * 0.33))
        med_target = max(1, target_count - easy_target - hard_target)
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

        # Order within each tier chronologically by cited page number for natural defense flow
        page_by_id = {c.id: (c.page_number or 10**9) for c in active_chunks}
        ordered: List[GeneratedQuestionItem] = []
        for tier in (QuestionDifficulty.EASY, QuestionDifficulty.MEDIUM, QuestionDifficulty.HARD):
            tier_items = [q for q, _ in buckets[tier]]
            tier_items.sort(
                key=lambda q: min((page_by_id.get(cid, 10**9) for cid in q.source_chunk_ids), default=10**9)
            )
            ordered.extend(tier_items)

        self._diversify_question_openers(ordered)
        self._review_topic_competencies(ordered)
        return ordered[:target_count]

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
            if ":" in cleaned_m:
                prefix_part, detail_part = cleaned_m.split(":", 1)
                detail_short = detail_part.split(",")[0].split(";")[0].strip()
                cleaned_m = detail_short if 3 <= len(detail_short) <= 55 else prefix_part.strip()
            if cleaned_m:
                short_methods.append(cleaned_m)
        method_str = (
            f"các phương pháp và công cụ cốt lõi ({', '.join(short_methods)})"
            if short_methods
            else f"phương pháp và kiến trúc cốt lõi của đề tài '{title}'"
        )
        weakness_list = profile_data.defense_weaknesses if profile_data and profile_data.defense_weaknesses else []
        raw_weak = weakness_list[0].strip().rstrip(".") if weakness_list else ""
        if ":" in raw_weak:
            raw_weak = raw_weak.split(":", 1)[1].strip() or raw_weak
        weakness_str = raw_weak or "phạm vi dữ liệu khảo sát và điều kiện kiểm thử thực tế"

        # Extract project-specific section topics from actual document chunks so two different theses never get identical fallback questions
        distinct_sections: List[Tuple[str, List[int]]] = []
        seen_sec_lower: Set[str] = set()
        generic_sec_re = re.compile(
            r"^(?:mở đầu|tổng quan|kết luận|tài liệu tham khảo|phụ lục|lời cảm ơn|mục lục|chương\s*\d+|phần\s*\d+)$",
            re.IGNORECASE,
        )
        for c in chunks:
            sec = self._effective_section_title(c)
            if 5 <= len(sec) <= 65 and not generic_sec_re.match(sec) and sec.lower() not in seen_sec_lower:
                seen_sec_lower.add(sec.lower())
                distinct_sections.append((sec, [c.id]))

        sec_flow = distinct_sections[len(distinct_sections) // 2][0] if distinct_sections else f"nghiệp vụ cốt lõi trong '{title}'"
        sec_design = distinct_sections[0][0] if len(distinct_sections) >= 2 else f"thiết kế giải pháp của '{title}'"
        flow_chunks = distinct_sections[len(distinct_sections) // 2][1] if distinct_sections else None
        design_chunks = distinct_sections[0][1] if len(distinct_sections) >= 2 else None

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
                "topic": "Thiết kế & Giải pháp chuyên môn",
                "text": f"Đối với nội dung '{sec_design}', phát hiện thực tế hoặc yêu cầu bài toán nào ảnh hưởng lớn nhất đến cách bạn thiết kế giải pháp?",
                "outline": (
                    f"- Trình bày yêu cầu bài toán cốt lõi gắn với nội dung '{sec_design}'.\n"
                    "- Giải thích quyết định thiết kế đã lựa chọn và lý do phù hợp với bối cảnh đề tài.\n"
                    "- Minh họa bằng một trường hợp hoặc thành phần cụ thể đã triển khai trong báo cáo."
                ),
                "chunks": design_chunks or c_p2,
            },
            {
                "difficulty": QuestionDifficulty.MEDIUM,
                "topic": "Mô hình hóa & Quy trình giải pháp",
                "text": f"Hãy lấy một trường hợp đầu vào cụ thể thuộc phần '{sec_flow}' và giải thích chi tiết luồng xử lý từ lúc tiếp nhận đến kết quả đầu ra?",
                "outline": (
                    "- Mô tả từng bước của quy trình theo trình tự logic thời gian.\n"
                    "- Giải thích các quy tắc kiểm tra tính hợp lệ và xử lý tại từng giai đoạn.\n"
                    "- Nêu rõ kết quả đầu ra và cách thức chuyển giao thông tin/dữ liệu."
                ),
                "chunks": flow_chunks or c_p3,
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

    @staticmethod
    def _rescue_json_objects_sequential(text: str, expected_key: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Safely recover complete JSON dict items from a truncated array or wrapper object using
        json.JSONDecoder().raw_decode(). Handles nested braces, quotes, and newlines inside
        strings without brittle character-counting heuristics.
        """
        if not text:
            return []
        decoder = json.JSONDecoder()
        n = len(text)
        pos = 0

        # Anchor inside the target array if present (e.g. '"questions": [' or top-level '[')
        if expected_key:
            key_match = re.search(rf'"{re.escape(expected_key)}"\s*:\s*\[', text)
            if key_match:
                pos = key_match.end()
        if pos == 0:
            arr_pos = text.find("[")
            if arr_pos != -1:
                pos = arr_pos + 1

        rescued: List[Dict[str, Any]] = []
        while pos < n:
            brace_pos = text.find("{", pos)
            if brace_pos == -1:
                break
            try:
                obj, end_pos = decoder.raw_decode(text, brace_pos)
                if isinstance(obj, dict):
                    # If we decoded an outer wrapper dict containing the target list, unwrap it directly
                    if expected_key and isinstance(obj.get(expected_key), list):
                        return [x for x in obj[expected_key] if isinstance(x, dict)]
                    rescued.append(obj)
                pos = end_pos
            except json.JSONDecodeError:
                # Truncated final item reached — stop cleanly without guessing incomplete fields
                break

        if expected_key == "questions":
            rescued = [item for item in rescued if "question_text" in item]
        elif expected_key == "rewritten":
            rescued = [item for item in rescued if "idx" in item and "question_text" in item]
        return rescued

    def _extract_json(self, text: str) -> Optional[Any]:
        """
        Extract and parse JSON (object OR top-level array, with or without Markdown fences)
        from raw LLM output, falling back to sequential raw_decode rescue when truncated.
        """
        if not text:
            return None

        cleaned = text.strip()

        # 1. Strip complete or unclosed Markdown code fences
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
        else:
            unclosed_fence = re.search(r"```(?:json)?\s*([\s\S]*)$", cleaned, re.IGNORECASE)
            if unclosed_fence:
                candidate = unclosed_fence.group(1).strip()
            else:
                candidate = cleaned

        # Trim any prose preamble before the earliest JSON opener ('{' or '[' — whichever comes first!)
        first_obj = candidate.find("{")
        first_arr = candidate.find("[")
        openers = [p for p in (first_obj, first_arr) if p != -1]
        if openers:
            start = min(openers)
            candidate = candidate[start:].strip()

        # 2. Try direct load & trailing-comma load (handles both dict and top-level list)
        for attempt_str in (candidate, re.sub(r",\s*([\]}])", r"\1", candidate)):
            try:
                return json.loads(attempt_str)
            except Exception:
                pass
            # Also try raw_decode at index 0 in case trailing prose follows valid JSON
            try:
                parsed, _ = json.JSONDecoder().raw_decode(attempt_str, 0)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except Exception:
                pass

        # 3. Truncated output rescue via sequential raw_decode (no fragile brace counting!)
        for task_key in ("questions", "rewritten"):
            if f'"{task_key}"' in candidate:
                rescued = self._rescue_json_objects_sequential(candidate, expected_key=task_key)
                if rescued:
                    return {task_key: rescued}

        if candidate.startswith("["):
            rescued_arr = self._rescue_json_objects_sequential(candidate, expected_key=None)
            if rescued_arr:
                return rescued_arr

        return None

    def _extract_items(self, raw_text: str, key: str) -> Tuple[List[Dict[str, Any]], str]:
        """
        Normalize parsed LLM output into a clean list of dict items for the requested task key
        ('questions' or 'rewritten'), handling top-level lists, alternative keys, and truncated responses.
        """
        parsed = self._extract_json(raw_text)

        if isinstance(parsed, dict):
            direct = parsed.get(key)
            if isinstance(direct, list):
                items = [item for item in direct if isinstance(item, dict)]
                if items:
                    return items, "dict_key"
            # Fallback aliases only for question generation (never mis-map rewritten idx payload)
            if key == "questions":
                for alt_key in ("cau_hoi", "items", "data", "results"):
                    alt_val = parsed.get(alt_key)
                    if isinstance(alt_val, list):
                        items = [item for item in alt_val if isinstance(item, dict) and "question_text" in item]
                        if items:
                            return items, f"dict_alt:{alt_key}"
                # Single question object returned directly without array wrapper
                if "question_text" in parsed:
                    return [parsed], "single_dict"
        elif isinstance(parsed, list):
            items = [item for item in parsed if isinstance(item, dict)]
            if key == "questions":
                items = [item for item in items if "question_text" in item] or items
            elif key == "rewritten":
                items = [item for item in items if "idx" in item] or items
            if items:
                return items, "top_level_list"

        # Last-resort sequential object rescue directly on raw_text
        rescued = self._rescue_json_objects_sequential(raw_text, expected_key=key)
        if rescued:
            return rescued, "raw_decode_rescued"

        return [], "empty"


# Global service instance
question_generator_service = QuestionGeneratorService()

