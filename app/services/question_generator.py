"""
Streamlined Graduation Thesis Defense Question Generator (Hướng A).

Core design:
1. Filter boilerplate chunks and select 12 distinct, substantive passages spread evenly
   across the entire thesis (1 passage -> 1 question eliminates duplicates at the source).
2. Generate questions in 2 clean Ollama Structured-Output batches of 6 (num_ctx=8192),
   with a few targeted top-up batches if verification drops some items.
3. Run 4 high-signal checks only: display hygiene, minimal difficulty contradiction guard,
   single-batch bge-m3 grounding, and reasonable semantic deduplication.
4. Accept any complete 12-question set where every difficulty tier has >= 2 questions
   (via question_policy.choose12), keeping a lightweight in-memory Draft for safe resume.
"""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
import logging
import math
import random
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import httpx
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document_chunk import DocumentChunk
from app.models.project import ThesisProject
from app.repositories.chunk_repo import chunk_repo
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.repositories.project_repo import project_repo
from app.schemas.knowledge_profile import KnowledgeProfileData
from app.schemas.question import (
    GeneratedQuestionItem,
    GeneratedQuestionSet,
    QuestionDifficulty,
)
from app.services.embedding_service import EmbeddingUnavailableError, embedding_service
from app.services.question_policy import (
    POLICY_VERSION,
    STRICT_12,
    choose12,
    evidence_excerpt,
    plan12,
)

logger = logging.getLogger(__name__)

TIERS: Tuple[QuestionDifficulty, QuestionDifficulty, QuestionDifficulty] = (
    QuestionDifficulty.EASY,
    QuestionDifficulty.MEDIUM,
    QuestionDifficulty.HARD,
)

_TIER_LABEL_VI: Dict[QuestionDifficulty, str] = {
    QuestionDifficulty.EASY: "Dễ",
    QuestionDifficulty.MEDIUM: "Trung bình",
    QuestionDifficulty.HARD: "Khó",
}

_RECOMMENDED_SECONDS: Dict[QuestionDifficulty, int] = {
    QuestionDifficulty.EASY: 90,
    QuestionDifficulty.MEDIUM: 120,
    QuestionDifficulty.HARD: 150,
}

# Concise domain-agnostic angle hints used ONLY when a short source passage must be reused
_REUSE_ANGLE_HINTS: Dict[QuestionDifficulty, Tuple[str, ...]] = {
    QuestionDifficulty.EASY: (
        "tập trung vào đối tượng sử dụng, đầu vào/đầu ra hoặc phạm vi áp dụng cụ thể nêu trong đoạn.",
        "hỏi về vai trò và mối liên kết của thành phần này với bước trước hoặc sau trong quy trình.",
    ),
    QuestionDifficulty.MEDIUM: (
        "tập trung vào lý do lựa chọn giải pháp, điều kiện ràng buộc hoặc cơ chế phối hợp giữa các thành phần.",
        "hỏi về cách triển khai chi tiết, cách kiểm chứng kết quả hoặc xử lý trường hợp biên trong đoạn.",
    ),
    QuestionDifficulty.HARD: (
        "hỏi phản biện về đánh đổi kỹ thuật (trade-off), hạn chế hiện tại hoặc điểm nghẽn khi tăng quy mô/tải.",
        "đặt tình huống lỗi hoặc giả định thực tế và yêu cầu nêu phương án xử lý cùng tiêu chí kiểm chứng.",
    ),
}

# Patterns for boilerplate filtering, hygiene, and minimal difficulty guardrails
_BOILERPLATE_HEADING_RE = re.compile(
    r"(mục\s*lục|table\s+of\s+contents|danh\s*mục\s+(hình|bảng|từ\s+viết\s+tắt|ký\s+hiệu)"
    r"|lời\s+(cảm\s+ơn|cám\s+ơn|cam\s+đoan|mở\s+đầu\s*$|nói\s+đầu)"
    r"|tài\s+liệu\s+tham\s+khảo|references|bibliography|phụ\s+lục\s*$)",
    re.IGNORECASE,
)
_BOILERPLATE_PHRASE_RE = re.compile(
    r"(em\s+xin\s+cam\s+đoan|tôi\s+xin\s+cam\s+đoan|lời\s+cám\s+ơn|lời\s+cảm\s+ơn"
    r"|ngày\s+giao\s+nhiệm\s+vụ|nhiệm\s+vụ\s+đồ\s+án\s+tốt\s+nghiệp"
    r"|nhận\s+xét\s+của\s+giảng\s+viên|nhận\s+xét\s+của\s+giáo\s+viên"
    r"|tài\s+liệu\s+tham\s+khảo)",
    re.IGNORECASE,
)
_COVER_SCHOOL_RE = re.compile(r"(trường\s+đại\s+học|bộ\s+giáo\s+dục)", re.IGNORECASE)
_COVER_META_RE = re.compile(
    r"(mã\s+sinh\s+viên|sinh\s+viên\s+thực\s+hiện|giảng\s+viên\s+hướng\s+dẫn"
    r"|giáo\s+viên\s+hướng\s+dẫn|đồ\s+án\s+tốt\s+nghiệp)",
    re.IGNORECASE,
)
_STUDENT_META_HEAD_RE = re.compile(
    r"^(?:sinh\s+viên\s+thực\s+hiện|mã\s+sinh\s+viên|giảng\s+viên\s+hướng\s+dẫn|giáo\s+viên\s+hướng\s+dẫn)\s*:",
    re.IGNORECASE,
)
_BIB_ENTRY_RE = re.compile(r"\[\d{1,3}\]")
_BIB_CUE_RE = re.compile(
    r"((?:19|20)\d{2}\b|https?://|\bdoi\s*:|\bedition\b|truy\s+cập\s+tại|\bnxb\b|nhà\s+xuất\s+bản)",
    re.IGNORECASE,
)
_TOC_DOTS_RE = re.compile(r"\.{5,}\s*\d+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_INTERNAL_LEAK_RE = re.compile(
    r"(\bchunk\s*#?\d+|\bđoạn\s*(trích|nguồn)?\s*#?\s*S\d+\b|\bnguồn\s+S\d+\b|\[S\d+\]"
    r"|\[điền|\[placeholder|<placeholder|\bTODO\b|\bTBD\b)",
    re.IGNORECASE,
)
_LEADING_PREFIX_RE = re.compile(
    r"^\s*(?:câu(?:\s+hỏi)?\s*\d+\s*[:.\-)]|\d+\s*[.)\-]|[-•*]|\[S\d+\]\s*[:\-]?)\s*",
    re.IGNORECASE,
)
_LEADING_SOURCE_REF_RE = re.compile(
    r"^(?:theo|trong|từ|dựa\s+(?:vào|trên))\s+(?:đoạn(?:\s+(?:trích|nguồn|văn))?|nguồn)\s+"
    r"#?\[?S\d+\]?\s*[,;:–—-]\s*",
    re.IGNORECASE,
)
_RECALL_ONLY_RE = re.compile(
    r"(là\s+gì\??$|gồm\s+(những\s+)?gì\??$|là\s+những\s+gì\??$"
    r"|gồm\s+(những|các)\s+[\w\s]{1,30}\s+nào"
    r"|hãy\s+(liệt\s+kê|kể\s+tên|nêu\s+tên)|mục\s+tiêu\s+chính\s+của\s+đề\s+tài\s+là\s+gì)",
    re.IGNORECASE,
)
# A council asks the student about the thesis: not about students in general, and not the reverse.
_WRONG_ROLE_RE = re.compile(
    r"(sinh\s+viên\s+(cần|phải|nên)\s+(nắm|hiểu|học|biết)"
    r"|(kính\s+)?thưa\s+(hội\s+đồng|thầy|cô|quý)"
    r"|(thầy|cô|hội\s+đồng)\s+(hãy|có\s+thể)\s+(cho\s+em|giải\s+thích|trình\s+bày))",
    re.IGNORECASE,
)
# Names such as table or column identifiers, which must be the ones in the source passage
_IDENTIFIER_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_ANALYTICAL_CUE_RE = re.compile(
    r"(vì\s+sao|tại\s+sao|đánh\s+đổi|trade[\s\-]?off|hạn\s+chế|rủi\s+ro|lỗ\s+hổng"
    r"|so\s+sánh|tối\s+ưu|mở\s+rộng|cải\s+tiến|nếu\s+|xử\s+lý\s+khi|biện\s+luận|tải\s+tăng)",
    re.IGNORECASE,
)
_DEEP_DEFENSE_RE = re.compile(
    r"(đánh\s+đổi|trade[\s\-]?off|hạn\s+chế|rủi\s+ro|lỗ\s+hổng"
    r"|khi\s+tải\s+tăng|phương\s+án\s+thay\s+thế|hướng\s+cải\s+tiến)",
    re.IGNORECASE,
)
_SUBSTANTIVE_CUES: Tuple[str, ...] = (
    "kiến trúc", "mô hình", "thuật toán", "cơ sở dữ liệu", "thiết kế",
    "triển khai", "quy trình", "xử lý", "kết quả", "đánh giá",
    "thử nghiệm", "hiệu năng", "bảo mật", "phân tích", "so sánh",
    "hạn chế", "tối ưu", "giao diện", "api", "hệ thống", "dữ liệu",
)
_VN_STOPWORDS: Set[str] = {
    "và", "của", "cho", "trong", "với", "các", "một", "những", "được", "này",
    "khi", "để", "từ", "theo", "trên", "như", "về", "hay", "hoặc", "nhưng",
    "em", "bạn", "hãy", "trình", "bày", "giải", "thích", "nêu", "đồ", "án",
    "đề", "tài", "hệ", "thống", "là", "có", "không", "sẽ", "đã", "đang",
}


def is_transient_ollama_error(exc: Exception) -> bool:
    """Distinguish transient Ollama infrastructure outages (503) from 4xx config or Python bugs."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code in (408, 429) or 500 <= code <= 599
    return isinstance(
        exc,
        (
            EmbeddingUnavailableError,
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    )


@dataclass
class Draft:
    """Lightweight in-memory draft so a mid-run failure can resume without losing valid items."""

    saved_at: float = 0.0
    items: List[Tuple[GeneratedQuestionItem, float]] = field(default_factory=list)
    used_chunk_ids: Set[int] = field(default_factory=set)


@dataclass
class _SourceSlot:
    ref: str
    chunk: DocumentChunk
    excerpt: str
    reused_same_text: bool = False
    reuse_pass: int = 0


class QuestionGenerationError(RuntimeError):
    """Structured domain error raised when personalized question generation cannot succeed."""

    def __init__(
        self,
        message: str,
        error_code: str = "generation_failed",
        status_code: int = 422,
        generation_id: str = "",
        minimum: int = 12,
        verified: int = 0,
        tier_counts: Optional[Dict[str, int]] = None,
        missing_by_tier: Optional[Dict[str, int]] = None,
        can_resume: bool = False,
        stop_reason: str = "",
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.generation_id = generation_id
        self.minimum = minimum
        self.verified = verified
        self.tier_counts = tier_counts or {"easy": 0, "medium": 0, "hard": 0}
        self.missing_by_tier = missing_by_tier or {"easy": 0, "medium": 0, "hard": 0}
        self.can_resume = can_resume
        self.stop_reason = stop_reason
        self.detail: Dict[str, Any] = {
            "code": self.error_code,
            "message": self.message,
            "generation_id": self.generation_id,
            "minimum": self.minimum,
            "verified": self.verified,
            "tier_counts": self.tier_counts,
            "missing_by_tier": self.missing_by_tier,
            "can_resume": self.can_resume,
            "stop_reason": self.stop_reason,
        }


class LLMQuestionSchema(BaseModel):
    """Structured Output item schema for Ollama JSON generation."""

    source_ref: str = Field(..., description="Mã đoạn nguồn duy nhất (ví dụ: S1)")
    question_text: str
    difficulty: Literal["easy", "medium", "hard"]
    topic_competency: str
    expected_answer_outline: List[str] = Field(min_length=2, max_length=3)


class LLMQuestionBatchSchema(BaseModel):
    questions: List[LLMQuestionSchema]


class QuestionGeneratorService:
    """
    Generate balanced Vietnamese graduation defense questions grounded in project chunks.
    """

    MIN_QUESTIONS: int = 12
    MAX_QUESTIONS: int = 15
    BATCH_SIZE: int = 6
    EXCERPT_LIMIT: int = 600
    MIN_SUBSTANTIVE_CHARS: int = 100
    MIN_SHORT_TECH_CHARS: int = 30
    NUM_CTX: int = 8192
    MAX_TOPUP_CALLS: int = 2
    # Easy questions: share of the words of the expected answer that must appear in the passage
    MIN_OUTLINE_SUPPORT: float = 0.35
    DUPLICATE_SIMILARITY: float = 0.82
    PRESERVED_TTL_SECONDS: float = 900.0

    DEFAULT_TIER_QUOTAS: Dict[int, Dict[QuestionDifficulty, int]] = {
        12: {QuestionDifficulty.EASY: 3, QuestionDifficulty.MEDIUM: 5, QuestionDifficulty.HARD: 4},
        13: {QuestionDifficulty.EASY: 3, QuestionDifficulty.MEDIUM: 6, QuestionDifficulty.HARD: 4},
        14: {QuestionDifficulty.EASY: 3, QuestionDifficulty.MEDIUM: 6, QuestionDifficulty.HARD: 5},
        15: {QuestionDifficulty.EASY: 4, QuestionDifficulty.MEDIUM: 6, QuestionDifficulty.HARD: 5},
    }

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 300.0,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.LLM_MODEL
        self.timeout = timeout_seconds
        self._draft_lock = threading.Lock()
        self._preserved_candidates: Dict[Tuple[int, int, str, int, str], Draft] = {}

    # ------------------------------------------------------------------
    # Public helpers & draft cache
    # ------------------------------------------------------------------

    @classmethod
    def quota_for_size(cls, size: int) -> Dict[QuestionDifficulty, int]:
        """Return target (Easy, Medium, Hard) counts summing to size."""
        if size in cls.DEFAULT_TIER_QUOTAS:
            return dict(cls.DEFAULT_TIER_QUOTAS[size])
        if size <= 1:
            return {QuestionDifficulty.EASY: max(0, size), QuestionDifficulty.MEDIUM: 0, QuestionDifficulty.HARD: 0}
        if size == 2:
            return {QuestionDifficulty.EASY: 1, QuestionDifficulty.MEDIUM: 1, QuestionDifficulty.HARD: 0}
        easy = max(1, round(size * 0.25))
        hard = max(1, round(size * 0.33))
        if easy + hard >= size:
            hard = max(1, size - easy - 1)
        med = size - easy - hard
        return {
            QuestionDifficulty.EASY: easy,
            QuestionDifficulty.MEDIUM: med,
            QuestionDifficulty.HARD: hard,
        }

    @staticmethod
    def _compute_doc_signature(active_chunks: Sequence[DocumentChunk]) -> str:
        if not active_chunks:
            return "empty"
        hasher = sha256()
        for c in active_chunks:
            hasher.update(f"{c.id}:{getattr(c, 'document_id', 0)}:{c.page_number}:".encode("utf-8"))
            hasher.update((c.text or "").encode("utf-8"))
            hasher.update(b"\x00")
        return hasher.hexdigest()[:16]

    @staticmethod
    def _draft_cache_key(
        student_id: int,
        project_id: int,
        doc_signature: str,
        target_count: int,
    ) -> Tuple[int, int, str, int, str]:
        return (student_id, project_id, doc_signature, target_count, POLICY_VERSION)

    def _load_preserved_draft(self, key: Tuple[int, int, str, int, str]) -> Optional[Draft]:
        now = time.monotonic()
        with self._draft_lock:
            draft = self._preserved_candidates.get(key)
            if draft is None:
                return None
            if now - draft.saved_at > self.PRESERVED_TTL_SECONDS:
                self._preserved_candidates.pop(key, None)
                return None
            return Draft(
                saved_at=draft.saved_at,
                items=list(draft.items),
                used_chunk_ids=set(draft.used_chunk_ids),
            )

    def _save_preserved_draft(
        self,
        key: Tuple[int, int, str, int, str],
        items: List[Tuple[GeneratedQuestionItem, float]],
        used_chunk_ids: Set[int],
    ) -> None:
        with self._draft_lock:
            if not items:
                self._preserved_candidates.pop(key, None)
                return
            self._preserved_candidates[key] = Draft(
                saved_at=time.monotonic(),
                items=list(items),
                used_chunk_ids=set(used_chunk_ids),
            )

    def clear_preserved_draft(
        self,
        student_id: int,
        project_id: int,
        active_chunks: Sequence[DocumentChunk],
        target_count: int,
    ) -> None:
        doc_sig = self._compute_doc_signature(active_chunks)
        key = self._draft_cache_key(student_id, project_id, doc_sig, target_count)
        with self._draft_lock:
            self._preserved_candidates.pop(key, None)

    # ------------------------------------------------------------------
    # Main entrypoint
    # ------------------------------------------------------------------

    def generate_questions_for_project(
        self,
        db: Session,
        project_id: int,
        target_count: int = 12,
        allow_fallback: bool = False,
        defer_draft_clear: bool = False,
    ) -> GeneratedQuestionSet:
        project = project_repo.get_by_id(db, project_id)
        if not project:
            raise ValueError(f"Không tìm thấy đề tài #{project_id}.")

        active_chunks = chunk_repo.get_active_chunks_by_project(db, project_id)
        if not active_chunks:
            raise ValueError("Đề tài chưa có tài liệu nào được xử lý hoàn tất.")

        clamped_target = max(1, min(self.MAX_QUESTIONS, int(target_count)))

        if allow_fallback:
            return self._build_fallback_questions(project, active_chunks, clamped_target)

        profile_data = self._load_profile_data(db, project_id)
        generation_id = uuid.uuid4().hex[:10]
        student_id = int(getattr(project, "student_id", 0) or 0)
        doc_sig = self._compute_doc_signature(active_chunks)
        draft_key = self._draft_cache_key(student_id, project_id, doc_sig, clamped_target)

        # Resume any preserved valid candidates from a previous partial/interrupted attempt
        draft = self._load_preserved_draft(draft_key)
        pool: List[Tuple[GeneratedQuestionItem, float]] = list(draft.items) if draft else []
        used_chunk_ids: Set[int] = set(draft.used_chunk_ids) if draft else set()

        # Precompute normalized chunk vectors (reusing stored pgvector embeddings)
        try:
            chunk_vectors = self._build_chunk_vectors(active_chunks)
            pool_q_vectors = self._embed_existing_questions([item for item, _ in pool])
        except EmbeddingUnavailableError as exc:
            raise self._build_failure_error(
                generation_id=generation_id,
                target_count=clamped_target,
                pool=pool,
                transient_error=exc,
            ) from exc

        # Select distinct unused passages spread evenly across the thesis + backup pool
        initial_missing = sum(self._compute_deficit(pool, clamped_target).values())
        desired_slots = (
            clamped_target
            if not pool
            else min(clamped_target, initial_missing + (1 if 0 < initial_missing <= 4 else 0))
        )
        primary_slots, backup_slots = self._select_passage_slots(
            active_chunks=active_chunks,
            desired_count=max(1, desired_slots),
            exclude_chunk_ids=used_chunk_ids,
        )

        # A2: Never fabricate or prompt on cover/declaration/bibliography-only uploads
        if not primary_slots and not pool:
            raise QuestionGenerationError(
                message=(
                    "Tài liệu hiện tại không đủ nội dung chuyên môn để sinh câu hỏi "
                    "(chỉ gồm trang bìa, lời cam đoan, mục lục hoặc tài liệu tham khảo). "
                    "Vui lòng tải lên tệp chứa nội dung chính của đồ án."
                ),
                error_code="insufficient_document_substance",
                status_code=422,
                generation_id=generation_id,
                minimum=clamped_target,
                verified=0,
                tier_counts={"easy": 0, "medium": 0, "hard": 0},
                missing_by_tier={"easy": 3, "medium": 5, "hard": 4},
                can_resume=False,
                stop_reason="insufficient_document_substance",
            )

        # Build initial batch plan (2 clean batches of 6 on a fresh 12-question run)
        initial_batches = self._plan_initial_batches(
            target_count=clamped_target,
            existing_counts=self._tier_counts(pool),
            primary_slots=primary_slots,
        )

        cursor_backup = 0
        transient_error: Optional[Exception] = None
        chunk_use_counts: Counter = Counter({cid: 1 for cid in used_chunk_ids})

        # Execute initial batches
        for batch_slots, tier_plan in initial_batches:
            if self._is_complete(pool, clamped_target):
                break
            if not batch_slots:
                continue
            try:
                raw_items = self._call_ollama_generate_questions(
                    project=project,
                    profile_data=profile_data,
                    slots=batch_slots,
                    tier_plan=tier_plan,
                    existing_questions=[q.question_text for q, _ in pool],
                )
                self._verify_and_merge(
                    raw_items=raw_items,
                    slots=batch_slots,
                    chunk_vectors=chunk_vectors,
                    pool=pool,
                    pool_q_vectors=pool_q_vectors,
                )
            except Exception as exc:
                if is_transient_ollama_error(exc):
                    transient_error = exc
                    break
                logger.warning("[%s] Batch failed unexpectedly: %s", generation_id, exc)
                continue

            for slot in batch_slots:
                used_chunk_ids.add(slot.chunk.id)
                chunk_use_counts[slot.chunk.id] += 1

        # A few targeted top-up calls if still short and Ollama is healthy
        for _ in range(self.MAX_TOPUP_CALLS):
            if transient_error is not None or self._is_complete(pool, clamped_target):
                break
            missing = self._compute_deficit(pool, clamped_target)
            needed_total = sum(missing.values())
            if needed_total <= 0:
                break
            request_n = min(self.BATCH_SIZE, needed_total + 1)
            topup_slots = self._take_backup_slots(
                backup_slots=backup_slots,
                start_idx=cursor_backup,
                count=request_n,
                fallback_chunks=active_chunks,
                used_chunk_ids=used_chunk_ids,
                chunk_use_counts=chunk_use_counts,
            )
            if not topup_slots:
                break
            cursor_backup += request_n
            try:
                raw_items = self._call_ollama_generate_questions(
                    project=project,
                    profile_data=profile_data,
                    slots=topup_slots,
                    tier_plan=self._pad_tier_plan(missing, len(topup_slots)),
                    existing_questions=[q.question_text for q, _ in pool],
                )
                for slot in topup_slots:
                    used_chunk_ids.add(slot.chunk.id)
                    chunk_use_counts[slot.chunk.id] += 1
                self._verify_and_merge(
                    raw_items=raw_items,
                    slots=topup_slots,
                    chunk_vectors=chunk_vectors,
                    pool=pool,
                    pool_q_vectors=pool_q_vectors,
                )
            except Exception as exc:
                if is_transient_ollama_error(exc):
                    transient_error = exc
                else:
                    logger.warning("[%s] Top-up failed: %s", generation_id, exc)

        # Final assembly or truthful error with preserved draft
        final_items = self._select_final_questions(pool, clamped_target)
        if final_items is None:
            self._save_preserved_draft(draft_key, pool, used_chunk_ids)
            raise self._build_failure_error(
                generation_id=generation_id,
                target_count=clamped_target,
                pool=pool,
                transient_error=transient_error,
            )

        if not defer_draft_clear:
            self.clear_preserved_draft(student_id, project_id, active_chunks, clamped_target)

        return self._to_question_set(project_id, final_items)

    # ------------------------------------------------------------------
    # Stage 1: Clean passage selection (1 passage -> 1 question)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_administrative_boilerplate(chunk: DocumentChunk) -> bool:
        """Identify purely procedural/front-matter/bibliography chunks regardless of length."""
        text = re.sub(r"\s+", " ", chunk.text or "").strip()
        if not text:
            return True
        title = (chunk.section_title or "").strip()
        if title and _BOILERPLATE_HEADING_RE.search(title):
            return True
        if _TOC_DOTS_RE.search(text):
            return True
        if _BOILERPLATE_PHRASE_RE.search(text):
            return True
        if _STUDENT_META_HEAD_RE.search(text):
            return True
        if _COVER_SCHOOL_RE.search(text) and _COVER_META_RE.search(text):
            return True
        # Bibliography block: >= 2 bracketed citations accompanied by bibliographic cues (year/URL/DOI/edition)
        if len(_BIB_ENTRY_RE.findall(text)) >= 2 and _BIB_CUE_RE.search(text):
            return True
        head = text[:120]
        if _BOILERPLATE_HEADING_RE.search(head) and len(text) < 500:
            return True
        return False

    @classmethod
    def _is_boilerplate_chunk(cls, chunk: DocumentChunk) -> bool:
        text = re.sub(r"\s+", " ", chunk.text or "").strip()
        if len(text) < cls.MIN_SUBSTANTIVE_CHARS:
            return True
        return cls._is_administrative_boilerplate(chunk)

    @classmethod
    def _filter_usable_chunks(cls, chunks: Sequence[DocumentChunk]) -> List[DocumentChunk]:
        """
        Shared source filter for primary and backup selection:
        1. Prefer non-administrative chunks >= MIN_SUBSTANTIVE_CHARS.
        2. Only relax length (>= MIN_SHORT_TECH_CHARS) for genuine short technical content;
           NEVER re-inject administrative front-matter, declarations, or bibliography blocks.
        """
        substantive = [c for c in chunks if not cls._is_boilerplate_chunk(c)]
        if substantive:
            return substantive
        return [
            c
            for c in chunks
            if not cls._is_administrative_boilerplate(c)
            and len(re.sub(r"\s+", " ", c.text or "").strip()) >= cls.MIN_SHORT_TECH_CHARS
        ]

    def _build_slot_for_chunk(
        self,
        ref: str,
        chunk: DocumentChunk,
        already_used: bool,
        reuse_pass: int = 0,
    ) -> Optional[_SourceSlot]:
        """
        Build a source slot. If the chunk was already used, prefer a genuinely distinct
        alternate excerpt window; only mark `reused_same_text=True` when the chunk is too
        short to yield an alternate window and the exact same text must be reused.
        """
        text = chunk.text or ""
        primary_ex = evidence_excerpt(text, focus=_SUBSTANTIVE_CUES, limit=self.EXCERPT_LIMIT)
        if not primary_ex:
            return None

        if not already_used:
            return _SourceSlot(
                ref=ref,
                chunk=chunk,
                excerpt=primary_ex,
                reused_same_text=False,
                reuse_pass=0,
            )

        alt_ex = evidence_excerpt(
            text, focus=_SUBSTANTIVE_CUES, limit=self.EXCERPT_LIMIT, alternate=True
        )
        if alt_ex and alt_ex != primary_ex and reuse_pass <= 1:
            return _SourceSlot(
                ref=ref,
                chunk=chunk,
                excerpt=alt_ex,
                reused_same_text=False,
                reuse_pass=0,
            )

        return _SourceSlot(
            ref=ref,
            chunk=chunk,
            excerpt=primary_ex,
            reused_same_text=True,
            reuse_pass=max(1, reuse_pass),
        )

    @staticmethod
    def _chunk_quality_score(chunk: DocumentChunk) -> float:
        text = re.sub(r"\s+", " ", chunk.text or "").strip()
        lower = text.casefold()
        score = min(len(text), 1200) / 400.0  # up to 3.0
        cue_hits = sum(1 for cue in _SUBSTANTIVE_CUES if cue in lower)
        score += min(cue_hits, 8) * 0.4
        if (chunk.section_title or "").strip():
            score += 0.5
        return score

    def _select_passage_slots(
        self,
        active_chunks: Sequence[DocumentChunk],
        desired_count: int,
        exclude_chunk_ids: Set[int],
    ) -> Tuple[List[_SourceSlot], List[_SourceSlot]]:
        ordered = sorted(
            active_chunks,
            key=lambda c: (getattr(c, "document_id", 0) or 0, c.chunk_index, c.id),
        )
        substantive = self._filter_usable_chunks(ordered)
        if not substantive:
            return [], []

        fresh = [c for c in substantive if c.id not in exclude_chunk_ids]
        if len(fresh) >= desired_count:
            candidates = fresh
        else:
            reused = [c for c in substantive if c.id in exclude_chunk_ids]
            candidates = fresh + reused

        # Stratified selection across thesis progression (full-document coverage)
        selected: List[DocumentChunk] = []
        selected_ids: Set[int] = set()
        if candidates:
            buckets = min(desired_count, len(candidates))
            step = len(candidates) / buckets
            for b in range(buckets):
                lo = int(b * step)
                hi = max(lo + 1, int((b + 1) * step))
                bucket = [c for c in candidates[lo:hi] if c.id not in selected_ids]
                if not bucket:
                    continue
                ranked = sorted(bucket, key=self._chunk_quality_score, reverse=True)
                # Slight randomness between top-2 in each bucket for cross-session variety
                pick = random.choice(ranked[:2]) if len(ranked) >= 2 else ranked[0]
                selected.append(pick)
                selected_ids.add(pick.id)

        # Build primary slots (prefer alternate excerpt window; mark reused_same_text when short)
        primary_slots: List[_SourceSlot] = []
        seen_in_primary: Counter = Counter({cid: 1 for cid in exclude_chunk_ids})
        for ch in selected:
            prior_uses = seen_in_primary[ch.id]
            slot = self._build_slot_for_chunk(
                ref=f"S{len(primary_slots) + 1}",
                chunk=ch,
                already_used=(prior_uses > 0),
                reuse_pass=prior_uses,
            )
            if slot is not None:
                primary_slots.append(slot)
                seen_in_primary[ch.id] += 1

        if len(primary_slots) < desired_count and selected:
            while len(primary_slots) < desired_count:
                added_this_round = False
                for ch in selected:
                    if len(primary_slots) >= desired_count:
                        break
                    prior_uses = seen_in_primary[ch.id]
                    slot = self._build_slot_for_chunk(
                        ref=f"S{len(primary_slots) + 1}",
                        chunk=ch,
                        already_used=True,
                        reuse_pass=max(1, prior_uses),
                    )
                    if slot is not None:
                        primary_slots.append(slot)
                        seen_in_primary[ch.id] += 1
                        added_this_round = True
                if not added_this_round:
                    break

        # Build backup pool from remaining unused substantive chunks
        remaining = [c for c in substantive if c.id not in selected_ids and c.id not in exclude_chunk_ids]
        remaining.sort(key=self._chunk_quality_score, reverse=True)
        backup_slots: List[_SourceSlot] = []
        for idx, ch in enumerate(remaining[:12], start=1):
            slot = self._build_slot_for_chunk(
                ref=f"S{idx}",
                chunk=ch,
                already_used=False,
                reuse_pass=0,
            )
            if slot is not None:
                backup_slots.append(slot)

        return primary_slots[:desired_count], backup_slots

    def _take_backup_slots(
        self,
        backup_slots: List[_SourceSlot],
        start_idx: int,
        count: int,
        fallback_chunks: Sequence[DocumentChunk],
        used_chunk_ids: Set[int],
        chunk_use_counts: Optional[Counter] = None,
    ) -> List[_SourceSlot]:
        chosen = list(backup_slots[start_idx : start_idx + count])
        chosen_ids = {s.chunk.id for s in chosen}
        use_tracker: Counter = (
            Counter(chunk_use_counts)
            if chunk_use_counts is not None
            else Counter({cid: 1 for cid in used_chunk_ids})
        )
        for s in chosen:
            use_tracker[s.chunk.id] += 1

        if len(chosen) < count:
            clean_chunks = self._filter_usable_chunks(fallback_chunks)
            if not clean_chunks:
                return self._reindex_slots(chosen)
            extras = [c for c in clean_chunks if c.id not in chosen_ids]
            extras.sort(key=lambda c: (use_tracker[c.id], -self._chunk_quality_score(c)))
            for ch in extras:
                if len(chosen) >= count:
                    break
                prior_uses = use_tracker[ch.id]
                slot = self._build_slot_for_chunk(
                    ref="S0",
                    chunk=ch,
                    already_used=(prior_uses > 0 or ch.id in used_chunk_ids),
                    reuse_pass=max(1, prior_uses) if (prior_uses > 0 or ch.id in used_chunk_ids) else 0,
                )
                if slot is not None:
                    chosen.append(slot)
                    chosen_ids.add(ch.id)
                    use_tracker[ch.id] += 1

            while len(chosen) < count:
                added_this_round = False
                for ch in clean_chunks:
                    if len(chosen) >= count:
                        break
                    prior_uses = max(1, use_tracker[ch.id])
                    slot = self._build_slot_for_chunk(
                        ref="S0",
                        chunk=ch,
                        already_used=True,
                        reuse_pass=prior_uses,
                    )
                    if slot is not None:
                        chosen.append(slot)
                        use_tracker[ch.id] += 1
                        added_this_round = True
                if not added_this_round:
                    break

        return self._reindex_slots(chosen)

    # ------------------------------------------------------------------
    # Stage 2: 2-Batch planner + Ollama Structured Outputs call
    # ------------------------------------------------------------------

    def _plan_initial_batches(
        self,
        target_count: int,
        existing_counts: Tuple[int, int, int],
        primary_slots: List[_SourceSlot],
    ) -> List[Tuple[List[_SourceSlot], Dict[QuestionDifficulty, int]]]:
        """Plan 2 balanced batches of <=6 passages (or fewer if resuming from Draft)."""
        if target_count == self.MIN_QUESTIONS and sum(existing_counts) == 0:
            # Fresh 12-question run: 2 clean calls of 6 (Easy+Medium, then Medium+Hard)
            first_half = self._reindex_slots(primary_slots[:6])
            second_half = self._reindex_slots(primary_slots[6:12])
            batches: List[Tuple[List[_SourceSlot], Dict[QuestionDifficulty, int]]] = []
            if first_half:
                batches.append((
                    first_half,
                    self._fit_plan_to_slots(
                        {QuestionDifficulty.EASY: 3, QuestionDifficulty.MEDIUM: 3, QuestionDifficulty.HARD: 0},
                        len(first_half),
                    ),
                ))
            if second_half:
                batches.append((
                    second_half,
                    self._fit_plan_to_slots(
                        {QuestionDifficulty.EASY: 0, QuestionDifficulty.MEDIUM: 2, QuestionDifficulty.HARD: 4},
                        len(second_half),
                    ),
                ))
            return batches

        # Resume or non-12 target: split remaining deficit into batches of <= 6
        missing = self._compute_deficit_from_counts(existing_counts, target_count)
        total_needed = sum(missing.values())
        if total_needed <= 0:
            return []

        remaining_plan = dict(missing)
        if 0 < total_needed <= 4 and len(primary_slots) > total_needed:
            # Add 1 safety buffer item on the highest-deficit tier so resume finishes in 1 call
            remaining_plan = self._pad_tier_plan(remaining_plan, total_needed + 1)
        batches = []
        offset = 0
        while sum(remaining_plan.values()) > 0 and offset < len(primary_slots):
            batch_n = min(self.BATCH_SIZE, sum(remaining_plan.values()), len(primary_slots) - offset)
            if batch_n <= 0:
                break
            chunk_plan: Dict[QuestionDifficulty, int] = {t: 0 for t in TIERS}
            left = batch_n
            for tier in TIERS:
                take = min(remaining_plan[tier], left)
                chunk_plan[tier] = take
                remaining_plan[tier] -= take
                left -= take
            batch_slots = self._reindex_slots(primary_slots[offset : offset + batch_n])
            offset += batch_n
            batches.append((batch_slots, chunk_plan))
        return batches

    @staticmethod
    def _reindex_slots(slots: Sequence[_SourceSlot]) -> List[_SourceSlot]:
        return [
            _SourceSlot(
                ref=f"S{i}",
                chunk=s.chunk,
                excerpt=s.excerpt,
                reused_same_text=s.reused_same_text,
                reuse_pass=s.reuse_pass,
            )
            for i, s in enumerate(slots, start=1)
        ]

    @staticmethod
    def _fit_plan_to_slots(
        plan: Dict[QuestionDifficulty, int],
        slot_count: int,
    ) -> Dict[QuestionDifficulty, int]:
        fitted = dict(plan)
        while sum(fitted.values()) > slot_count:
            largest = max(TIERS, key=lambda t: fitted[t])
            fitted[largest] = max(0, fitted[largest] - 1)
        while sum(fitted.values()) < slot_count:
            fitted[QuestionDifficulty.MEDIUM] += 1
        return fitted

    @staticmethod
    def _pad_tier_plan(
        deficit_map: Dict[QuestionDifficulty, int],
        slot_count: int,
    ) -> Dict[QuestionDifficulty, int]:
        plan = dict(deficit_map)
        if sum(plan.values()) < slot_count:
            # Put safety buffer on the tier with highest deficit (usually hard or medium)
            priority = max(TIERS, key=lambda t: (plan[t], t == QuestionDifficulty.HARD, t == QuestionDifficulty.MEDIUM))
            plan[priority] += slot_count - sum(plan.values())
        return QuestionGeneratorService._fit_plan_to_slots(plan, slot_count)

    @staticmethod
    def _slot_target_tiers(
        tier_plan: Dict[QuestionDifficulty, int],
        slot_count: int,
    ) -> List[QuestionDifficulty]:
        tiers: List[QuestionDifficulty] = []
        for t in TIERS:
            tiers.extend([t] * max(0, int(tier_plan.get(t, 0))))
        if not tiers:
            return [QuestionDifficulty.MEDIUM] * slot_count
        while len(tiers) < slot_count:
            tiers.append(tiers[-1])
        return tiers[:slot_count]

    def _build_generation_prompts(
        self,
        project: ThesisProject,
        slots: List[_SourceSlot],
        tier_plan: Dict[QuestionDifficulty, int],
        existing_questions: Sequence[str] = (),
    ) -> Tuple[str, str]:
        total = len(slots)
        plan_parts = [
            f"{tier_plan[t]} câu {t.value} ({_TIER_LABEL_VI[t]})"
            for t in TIERS
            if tier_plan.get(t, 0) > 0
        ]
        plan_text = ", ".join(plan_parts)
        slot_tiers = self._slot_target_tiers(tier_plan, total)

        source_blocks: List[str] = []
        for s, target_tier in zip(slots, slot_tiers):
            header = f"[{s.ref}] (Mục: {s.chunk.section_title or 'Nội dung đồ án'}, Trang: {s.chunk.page_number or '?'})"
            if s.reused_same_text:
                hints = _REUSE_ANGLE_HINTS[target_tier]
                angle = hints[max(0, s.reuse_pass - 1) % len(hints)]
                angle_line = f"\nGóc hỏi yêu cầu cho {s.ref} (mức {_TIER_LABEL_VI[target_tier]} — nguồn ngắn dùng lại): {angle}"
            else:
                angle_line = ""
            source_blocks.append(f"{header}{angle_line}\n{s.excerpt}")

        sources_block = "\n\n".join(source_blocks)

        system_prompt = (
            "Bạn là giảng viên hội đồng chấm bảo vệ đồ án tốt nghiệp đại học tại Việt Nam.\n"
            "Nhiệm vụ: Tạo câu hỏi vấn đáp bảo vệ đồ án bám sát từng đoạn tài liệu được cung cấp.\n"
            "Quy tắc bắt buộc:\n"
            "1. Viết 100% bằng tiếng Việt học thuật tự nhiên (giữ thuật ngữ chuyên ngành tiếng Anh như API, JWT, SQL, RAG... nếu có trong tài liệu; tuyệt đối KHÔNG dùng chữ Trung/Nhật/Hàn).\n"
            "2. Mỗi đoạn nguồn sinh ĐÚNG 1 câu hỏi. Ghi mã đoạn vào source_ref. Viết câu hỏi như khi hỏi trực tiếp sinh viên ('Em hãy...', 'Vì sao em chọn...', 'Nếu..., em xử lý thế nào?').\n"
            "3. Định nghĩa độ khó:\n"
            "   - easy: Hỏi về mục tiêu, phạm vi, thành phần chính, quy trình hoặc kết quả có nêu trong đoạn.\n"
            "   - medium: Hỏi giải thích cơ chế hoạt động, cách triển khai hoặc lý do thiết kế kỹ thuật.\n"
            "   - hard: Hỏi phản biện sâu về đánh đổi (trade-off), hạn chế, rủi ro, tình huống lỗi hoặc hướng mở rộng/cải tiến.\n"
            "4. Mỗi câu kèm 2-3 gạch đầu dòng ngắn trong expected_answer_outline bám sát nội dung đoạn nguồn.\n"
            "5. Câu hỏi và đáp án phải nói về CÙNG đối tượng có trong đoạn nguồn. Nếu nhắc tên bảng, cột, hàm hay module thì chép đúng tên xuất hiện trong đoạn đó.\n"
            "6. Câu hard không được chỉ yêu cầu nhớ lại hay liệt kê ('là gì', 'gồm những gì').\n"
            "7. Người hỏi là giảng viên, người trả lời là sinh viên làm đồ án. Không hỏi về sinh viên nói chung. Mỗi câu hỏi một ý khác nhau."
        )

        user_prompt = (
            f"Đề tài: {project.title}\n"
            f"Yêu cầu: Sinh đúng {total} câu hỏi (mỗi đoạn S1..S{total} đúng 1 câu), "
            f"phân bổ độ khó: {plan_text}.\n\n"
            f"CÁC ĐOẠN TÀI LIỆU NGUỒN:\n{sources_block}"
        )
        if existing_questions:
            asked = "\n".join(f"- {q[:160]}" for q in existing_questions)
            user_prompt += f"\n\nCÁC CÂU ĐÃ CÓ (không hỏi lại các ý này):\n{asked}"
        return system_prompt, user_prompt

    def _call_ollama_generate_questions(
        self,
        project: ThesisProject,
        profile_data: Optional[KnowledgeProfileData],
        slots: List[_SourceSlot],
        tier_plan: Dict[QuestionDifficulty, int],
        existing_questions: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Call Ollama /api/chat with Pydantic Structured Outputs for 1 batch of <=6 slots."""
        system_prompt, user_prompt = self._build_generation_prompts(
            project=project,
            slots=slots,
            tier_plan=tier_plan,
            existing_questions=existing_questions,
        )

        payload = {
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "model": self.model,
            "stream": False,
            "format": LLMQuestionBatchSchema.model_json_schema(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": 0.45,
                "top_p": 0.9,
                "num_ctx": self.NUM_CTX,
                "num_predict": 2200,
                "repeat_penalty": 1.1,
            },
        }

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        raw_content = (data.get("message") or {}).get("content", "")
        return self._parse_llm_items(raw_content)

    @staticmethod
    def _parse_llm_items(raw_text: str) -> List[Dict[str, Any]]:
        """Parse JSON question items cleanly, recovering valid items even if output is truncated."""
        text = (raw_text or "").strip()
        if not text:
            return []

        # Strip optional markdown code fences
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list):
                return [item for item in parsed["questions"] if isinstance(item, dict)]
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass

        # Fallback: scan for complete JSON objects containing question_text
        decoder = json.JSONDecoder()
        items: List[Dict[str, Any]] = []
        idx = 0
        n = len(text)
        while idx < n:
            pos = text.find("{", idx)
            if pos < 0:
                break
            try:
                obj, end = decoder.raw_decode(text, pos)
                if isinstance(obj, dict) and "question_text" in obj:
                    items.append(obj)
                    idx = end
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("questions"), list):
                    items.extend(x for x in obj["questions"] if isinstance(x, dict))
                    idx = end
                    continue
            except json.JSONDecodeError:
                pass
            idx = pos + 1
        return items

    # ------------------------------------------------------------------
    # Stage 3: Minimal, high-signal verification (4 checks only)
    # ------------------------------------------------------------------

    def _verify_and_merge(
        self,
        raw_items: List[Dict[str, Any]],
        slots: List[_SourceSlot],
        chunk_vectors: Dict[int, List[float]],
        pool: List[Tuple[GeneratedQuestionItem, float]],
        pool_q_vectors: List[List[float]],
    ) -> None:
        if not raw_items or not slots:
            return

        slot_by_ref = {s.ref.upper(): s for s in slots}
        prepared: List[Tuple[Dict[str, Any], _SourceSlot, str, str, QuestionDifficulty, str]] = []

        # Check 1 (Display hygiene) & Check 2 (Respect LLM difficulty with minimal guard)
        for idx, raw in enumerate(raw_items):
            q_text = self._clean_question_text(str(raw.get("question_text") or ""))
            outline_str = self._format_outline(raw.get("expected_answer_outline"))
            if not self._passes_hygiene(q_text, outline_str):
                continue

            slot = self._resolve_slot(raw, slot_by_ref, slots, idx)
            difficulty = self._normalize_difficulty(str(raw.get("difficulty") or "medium"), q_text)
            topic = self._clean_topic(str(raw.get("topic_competency") or ""), slot.chunk)
            prepared.append((raw, slot, q_text, outline_str, difficulty, topic))

        if not prepared:
            return

        # Single batch embed call for both grounding (q + outline) and dedup (q only)
        embed_inputs: List[str] = []
        for _, _, q_text, outline_str, _, _ in prepared:
            embed_inputs.append(f"{q_text}\n{outline_str}")
            embed_inputs.append(q_text)
        vectors = embedding_service.embed_batch(embed_inputs)

        # Check 3 (bge-m3 grounding) & Check 4 (Reasonable deduplication)
        for i, (_, slot, q_text, outline_str, difficulty, topic) in enumerate(prepared):
            full_vec = vectors[2 * i]
            q_vec = vectors[2 * i + 1]

            primary_chunk = slot.chunk
            primary_vec = chunk_vectors.get(primary_chunk.id)
            primary_sim = self._cosine(full_vec, primary_vec) if primary_vec else 0.5
            q_and_outline = f"{q_text} {outline_str}"
            overlap_tokens = self._content_token_overlap(q_and_outline, primary_chunk.text or "")

            # If LLM mistagged source_ref (e.g. off-by-one S2 vs S3), re-anchor to the actual matching batch chunk
            min_similarity = settings.RAG_MIN_SIMILARITY
            if primary_sim < min_similarity and overlap_tokens < 4:
                for cand_slot in slots:
                    cid = cand_slot.chunk.id
                    if cid == primary_chunk.id:
                        continue
                    c_vec = chunk_vectors.get(cid)
                    c_sim = self._cosine(full_vec, c_vec) if c_vec else 0.0
                    c_ov = self._content_token_overlap(q_and_outline, cand_slot.chunk.text or "")
                    if (c_sim, c_ov) > (primary_sim, overlap_tokens):
                        primary_chunk = cand_slot.chunk
                        primary_sim = c_sim
                        overlap_tokens = c_ov

            # Drop questions that are not about the passage
            if primary_sim < min_similarity and overlap_tokens < 4:
                continue
            if not self._is_answer_supported(
                q_text, outline_str, primary_chunk.text or "", difficulty
            ):
                logger.info("Dropped a question whose answer is not in its source: %s", q_text[:120])
                continue

            # Attach primary chunk + at most 1 strongly related chunk from this batch
            source_ids: List[int] = [primary_chunk.id]
            best_extra_id: Optional[int] = None
            best_extra_sim = 0.55
            for other_slot in slots:
                cid = other_slot.chunk.id
                if cid == primary_chunk.id:
                    continue
                other_vec = chunk_vectors.get(cid)
                if not other_vec:
                    continue
                sim = self._cosine(full_vec, other_vec)
                if sim > best_extra_sim:
                    best_extra_sim = sim
                    best_extra_id = cid
            if best_extra_id is not None:
                source_ids.append(best_extra_id)

            # Check 4: Deduplicate against already accepted questions
            if self._is_duplicate_question(q_text, q_vec, pool, pool_q_vectors):
                continue

            item = GeneratedQuestionItem(
                order_index=len(pool) + 1,
                question_text=q_text,
                difficulty=difficulty,
                topic_competency=topic,
                expected_answer_outline=outline_str,
                source_chunk_ids=source_ids,
                recommended_seconds=_RECOMMENDED_SECONDS[difficulty],
            )
            quality_score = primary_sim + (0.05 if outline_str.count("\n") >= 2 else 0.0)
            pool.append((item, quality_score))
            pool_q_vectors.append(q_vec)

    @classmethod
    def _is_answer_supported(
        cls,
        question_text: str,
        outline: str,
        source: str,
        difficulty: QuestionDifficulty,
    ) -> bool:
        """
        Check the expected answer against the cited passage. Names of tables, columns or functions
        must be the ones in the passage. An easy question asks for facts stated there, so its
        answer must also share the vocabulary; medium and hard answers reason beyond the passage.
        """
        source_lower = source.casefold()
        names = {n.casefold() for n in _IDENTIFIER_RE.findall(f"{question_text} {outline}")}
        if any(name not in source_lower for name in names):
            return False
        if difficulty != QuestionDifficulty.EASY:
            return True
        answer_tokens = cls._content_tokens(outline)
        if not answer_tokens:
            return False
        shared = len(answer_tokens & cls._content_tokens(source))
        return shared / len(answer_tokens) >= cls.MIN_OUTLINE_SUPPORT

    @staticmethod
    def _strip_source_ref_prefix(text: str) -> str:
        cleaned = _LEADING_SOURCE_REF_RE.sub("", text).strip()
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        return cleaned

    @classmethod
    def _clean_question_text(cls, text: str) -> str:
        cleaned = re.sub(r"\s+", " ", text).strip()
        cleaned = _LEADING_PREFIX_RE.sub("", cleaned).strip()
        cleaned = cleaned.strip("\"'“”")
        cleaned = cls._strip_source_ref_prefix(cleaned)
        if cleaned and cleaned[-1] not in ("?", ".", "!"):
            cleaned += "?"
        return cleaned

    @classmethod
    def _format_outline(cls, raw_outline: Any) -> str:
        if isinstance(raw_outline, list):
            points = [
                cls._strip_source_ref_prefix(
                    re.sub(r"^\s*[-•*]+\s*", "", re.sub(r"\s+", " ", str(p)).strip())
                )
                for p in raw_outline
                if str(p).strip()
            ]
        elif isinstance(raw_outline, str):
            lines = [ln.strip() for ln in raw_outline.splitlines() if ln.strip()]
            points = [
                cls._strip_source_ref_prefix(re.sub(r"^\s*[-•*]+\s*", "", ln))
                for ln in lines
                if ln
            ]
        else:
            points = []
        points = [p for p in points if len(p) >= 6][:3]
        return "\n".join(f"- {p}" for p in points)

    @staticmethod
    def _passes_hygiene(question_text: str, outline_str: str) -> bool:
        if len(question_text) < 20 or len(outline_str) < 25:
            return False
        if outline_str.count("\n") < 1:  # at least 2 outline bullet points
            return False
        combined = f"{question_text}\n{outline_str}"
        if _CJK_RE.search(combined):
            return False
        if _INTERNAL_LEAK_RE.search(combined):
            return False
        if _WRONG_ROLE_RE.search(question_text):
            return False
        return True

    @staticmethod
    def _resolve_slot(
        raw: Dict[str, Any],
        slot_by_ref: Dict[str, _SourceSlot],
        slots: List[_SourceSlot],
        fallback_idx: int,
    ) -> _SourceSlot:
        refs: List[str] = []
        if isinstance(raw.get("source_ref"), str) and raw["source_ref"].strip():
            refs.append(raw["source_ref"].strip())
        raw_refs = raw.get("source_refs")
        if isinstance(raw_refs, list):
            refs.extend(str(r).strip() for r in raw_refs if str(r).strip())

        for ref in refs:
            m = re.search(r"S\d+", ref, re.IGNORECASE)
            key = m.group(0).upper() if m else ref.upper()
            if key in slot_by_ref:
                return slot_by_ref[key]
        return slots[fallback_idx % len(slots)]

    @staticmethod
    def _normalize_difficulty(raw_diff: str, question_text: str) -> QuestionDifficulty:
        """Trust LLM difficulty label; only fix blatant recall/deep-defense contradictions."""
        low = raw_diff.strip().lower()
        if low == "easy":
            diff = QuestionDifficulty.EASY
        elif low == "hard":
            diff = QuestionDifficulty.HARD
        else:
            diff = QuestionDifficulty.MEDIUM

        if diff == QuestionDifficulty.HARD and _RECALL_ONLY_RE.search(question_text) and not _ANALYTICAL_CUE_RE.search(question_text):
            return QuestionDifficulty.EASY
        if diff == QuestionDifficulty.EASY and _DEEP_DEFENSE_RE.search(question_text):
            return QuestionDifficulty.MEDIUM
        return diff

    @staticmethod
    def _clean_topic(raw_topic: str, chunk: DocumentChunk) -> str:
        topic = re.sub(r"\s+", " ", raw_topic).strip()
        if not topic or _INTERNAL_LEAK_RE.search(topic) or _CJK_RE.search(topic):
            topic = (chunk.section_title or "").strip() or "Kiến thức chuyên môn"
        return topic[:100]

    @staticmethod
    def _is_duplicate_question(
        q_text: str,
        q_vec: List[float],
        pool: List[Tuple[GeneratedQuestionItem, float]],
        pool_q_vectors: List[List[float]],
    ) -> bool:
        norm_new = re.sub(r"\W+", " ", q_text.casefold()).strip()
        new_tokens = QuestionGeneratorService._content_tokens(q_text)
        for (existing_item, _), existing_vec in zip(pool, pool_q_vectors):
            norm_old = re.sub(r"\W+", " ", existing_item.question_text.casefold()).strip()
            if norm_new == norm_old:
                return True
            if existing_vec and QuestionGeneratorService._cosine(q_vec, existing_vec) >= QuestionGeneratorService.DUPLICATE_SIMILARITY:
                return True
            old_tokens = QuestionGeneratorService._content_tokens(existing_item.question_text)
            if new_tokens and old_tokens:
                union = len(new_tokens | old_tokens)
                if union > 0 and (len(new_tokens & old_tokens) / union) >= 0.72:
                    return True
        return False

    # ------------------------------------------------------------------
    # Stage 4: Final selection, vectors, errors & fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _tier_counts(pool: Sequence[Tuple[GeneratedQuestionItem, float]]) -> Tuple[int, int, int]:
        c = Counter(item.difficulty for item, _ in pool)
        return (c[QuestionDifficulty.EASY], c[QuestionDifficulty.MEDIUM], c[QuestionDifficulty.HARD])

    def _compute_deficit_from_counts(
        self,
        counts: Tuple[int, int, int],
        target_count: int,
    ) -> Dict[QuestionDifficulty, int]:
        if target_count == self.MIN_QUESTIONS:
            d = plan12(counts, STRICT_12)
            return {TIERS[i]: d[i] for i in range(3)}
        quota = self.quota_for_size(target_count)
        return {TIERS[i]: max(0, quota[TIERS[i]] - counts[i]) for i in range(3)}

    def _compute_deficit(
        self,
        pool: Sequence[Tuple[GeneratedQuestionItem, float]],
        target_count: int,
    ) -> Dict[QuestionDifficulty, int]:
        return self._compute_deficit_from_counts(self._tier_counts(pool), target_count)

    def _is_complete(
        self,
        pool: Sequence[Tuple[GeneratedQuestionItem, float]],
        target_count: int,
    ) -> bool:
        counts = self._tier_counts(pool)
        if target_count == self.MIN_QUESTIONS:
            return choose12(counts, STRICT_12) is not None
        quota = self.quota_for_size(target_count)
        return len(pool) >= target_count and all(counts[i] >= quota[TIERS[i]] for i in range(3))

    def _select_final_questions(
        self,
        pool: List[Tuple[GeneratedQuestionItem, float]],
        target_count: int,
    ) -> Optional[List[GeneratedQuestionItem]]:
        counts = self._tier_counts(pool)
        if target_count == self.MIN_QUESTIONS:
            chosen = choose12(counts, STRICT_12)
            if chosen is None:
                return None
            quotas = {TIERS[i]: chosen[i] for i in range(3)}
        else:
            quotas = self.quota_for_size(target_count)
            if len(pool) < target_count or any(counts[i] < quotas[TIERS[i]] for i in range(3)):
                return None

        by_tier: Dict[QuestionDifficulty, List[Tuple[GeneratedQuestionItem, float]]] = {t: [] for t in TIERS}
        for entry in pool:
            by_tier[entry[0].difficulty].append(entry)

        selected: List[GeneratedQuestionItem] = []
        for tier in TIERS:
            ranked = sorted(by_tier[tier], key=lambda x: x[1], reverse=True)
            selected.extend(item for item, _ in ranked[: quotas[tier]])

        for idx, item in enumerate(selected, start=1):
            item.order_index = idx
        return selected

    def _build_failure_error(
        self,
        generation_id: str,
        target_count: int,
        pool: List[Tuple[GeneratedQuestionItem, float]],
        transient_error: Optional[Exception],
    ) -> QuestionGenerationError:
        counts = self._tier_counts(pool)
        missing = self._compute_deficit_from_counts(counts, target_count)
        tier_counts_dict = {"easy": counts[0], "medium": counts[1], "hard": counts[2]}
        missing_dict = {t.value: missing[t] for t in TIERS}
        verified = len(pool)
        can_resume = verified > 0

        if transient_error is not None:
            msg = (
                f"Không thể kết nối ổn định tới Ollama ({self.model}). "
                + (
                    f"Đã giữ tạm {verified} câu hợp lệ — bạn hãy kiểm tra Ollama rồi bấm Sinh bổ sung."
                    if can_resume
                    else "Vui lòng kiểm tra Ollama đang chạy rồi thử lại."
                )
            )
            return QuestionGenerationError(
                message=msg,
                error_code="ollama_unavailable",
                status_code=503,
                generation_id=generation_id,
                minimum=target_count,
                verified=verified,
                tier_counts=tier_counts_dict,
                missing_by_tier=missing_dict,
                can_resume=can_resume,
                stop_reason="ollama_transient_error",
            )

        missing_parts = [
            f"{missing[t]} câu {_TIER_LABEL_VI[t]}"
            for t in TIERS
            if missing[t] > 0
        ]
        missing_str = ", ".join(missing_parts) or f"{max(0, target_count - verified)} câu"
        msg = (
            f"Đã tạo được {verified}/{target_count} câu hợp lệ "
            f"(Dễ: {counts[0]}, Trung bình: {counts[1]}, Khó: {counts[2]}), "
            f"còn thiếu {missing_str}. "
            + (
                "Các câu hợp lệ đã được giữ tạm — bấm Sinh bổ sung để hoàn thiện bộ câu hỏi."
                if can_resume
                else "Vui lòng bấm Thử lại để sinh bộ câu hỏi."
            )
        )
        return QuestionGenerationError(
            message=msg,
            error_code="insufficient_verified_questions",
            status_code=422,
            generation_id=generation_id,
            minimum=target_count,
            verified=verified,
            tier_counts=tier_counts_dict,
            missing_by_tier=missing_dict,
            can_resume=can_resume,
            stop_reason="deficit_remaining",
        )

    def _build_chunk_vectors(self, active_chunks: Sequence[DocumentChunk]) -> Dict[int, List[float]]:
        vectors: Dict[int, List[float]] = {}
        missing_chunks: List[DocumentChunk] = []
        for c in active_chunks:
            emb = getattr(c, "embedding", None)
            if emb is not None and len(emb) > 0:
                vectors[c.id] = [float(x) for x in emb]
            else:
                missing_chunks.append(c)
        if missing_chunks:
            computed = embedding_service.embed_batch([c.text or "" for c in missing_chunks])
            for c, vec in zip(missing_chunks, computed):
                vectors[c.id] = vec
        return vectors

    @staticmethod
    def _embed_existing_questions(items: Sequence[GeneratedQuestionItem]) -> List[List[float]]:
        if not items:
            return []
        return embedding_service.embed_batch([q.question_text for q in items])

    @staticmethod
    def _cosine(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    @staticmethod
    def _content_tokens(text: str) -> Set[str]:
        return {
            tok
            for tok in re.findall(r"[a-zA-Z0-9À-ỹ]{2,}", (text or "").casefold())
            if tok not in _VN_STOPWORDS
        }

    @classmethod
    def _content_token_overlap(cls, text_a: str, text_b: str) -> int:
        return len(cls._content_tokens(text_a) & cls._content_tokens(text_b))

    @staticmethod
    def _load_profile_data(db: Session, project_id: int) -> Optional[KnowledgeProfileData]:
        profile = knowledge_profile_repo.get_by_project_id(db, project_id)
        if not profile or profile.status != "ready" or not profile.profile_json:
            return None
        try:
            return KnowledgeProfileData(**profile.profile_json)
        except Exception:
            return None

    @staticmethod
    def _to_question_set(
        project_id: int,
        questions: List[GeneratedQuestionItem],
    ) -> GeneratedQuestionSet:
        counts = Counter(q.difficulty for q in questions)
        return GeneratedQuestionSet(
            project_id=project_id,
            questions=questions,
            total_questions=len(questions),
            easy_count=counts[QuestionDifficulty.EASY],
            medium_count=counts[QuestionDifficulty.MEDIUM],
            hard_count=counts[QuestionDifficulty.HARD],
        )

    def _build_fallback_questions(
        self,
        project: ThesisProject,
        active_chunks: Sequence[DocumentChunk],
        target_count: int,
    ) -> GeneratedQuestionSet:
        """Explicit user-requested general defense fallback when AI generation is bypassed."""
        title = project.title or "đề tài đồ án tốt nghiệp"
        chunk_ids = [c.id for c in active_chunks]
        templates: List[Tuple[QuestionDifficulty, str, str, str]] = [
            (
                QuestionDifficulty.EASY,
                "Tổng quan đề tài",
                f"Em hãy trình bày bài toán thực tế và mục tiêu cốt lõi mà đề tài '{title}' hướng tới giải quyết?",
                "- Bối cảnh và vấn đề thực tế đặt ra\n- Mục tiêu chính và đối tượng sử dụng của hệ thống\n- Phạm vi đã hoàn thành trong đồ án",
            ),
            (
                QuestionDifficulty.EASY,
                "Phạm vi chức năng",
                f"Các nhóm chức năng chính đã được xây dựng trong hệ thống '{title}' gồm những gì?",
                "- Liệt kê các phân hệ/vai trò người dùng chính\n- Luồng sử dụng cốt lõi từ đầu đến cuối",
            ),
            (
                QuestionDifficulty.EASY,
                "Công nghệ sử dụng",
                f"Em đã lựa chọn những công nghệ và công cụ chính nào để hiện thực hóa đề tài '{title}'?",
                "- Stack công nghệ Frontend, Backend và cơ sở dữ liệu\n- Vai trò của từng thành phần trong hệ thống",
            ),
            (
                QuestionDifficulty.MEDIUM,
                "Kiến trúc hệ thống",
                f"Em hãy giải thích kiến trúc tổng thể và luồng trao đổi dữ liệu giữa các thành phần trong '{title}'?",
                "- Sơ đồ phân tầng/module và trách nhiệm từng lớp\n- Cách giao tiếp và đồng bộ dữ liệu giữa các thành phần",
            ),
            (
                QuestionDifficulty.MEDIUM,
                "Thiết kế dữ liệu",
                f"Cơ sở dữ liệu trong '{title}' được thiết kế như thế nào để đáp ứng các nghiệp vụ chính?",
                "- Các thực thể chính và mối quan hệ giữa chúng\n- Cách bảo đảm toàn vẹn dữ liệu khi thao tác",
            ),
            (
                QuestionDifficulty.MEDIUM,
                "Quy trình xử lý lõi",
                f"Em hãy phân tích chi tiết luồng xử lý của nghiệp vụ quan trọng nhất trong hệ thống '{title}'?",
                "- Đầu vào, các bước xử lý trung gian và đầu ra\n- Cách xử lý ngoại lệ hoặc dữ liệu không hợp lệ",
            ),
            (
                QuestionDifficulty.MEDIUM,
                "Kiểm thử & Đánh giá",
                f"Em đã tiến hành kiểm thử và đánh giá chất lượng hệ thống '{title}' theo các tiêu chí nào?",
                "- Phương pháp kiểm thử (chức năng, tích hợp, hiệu năng)\n- Kết quả đạt được và các lỗi tiêu biểu đã khắc phục",
            ),
            (
                QuestionDifficulty.MEDIUM,
                "Trải nghiệm người dùng",
                f"Trong quá trình thiết kế giao diện và tương tác của '{title}', em đã tối ưu điều gì cho người dùng cuối?",
                "- Luồng thao tác chính và phản hồi trạng thái\n- Cách giảm lỗi thao tác và tăng tính trực quan",
            ),
            (
                QuestionDifficulty.HARD,
                "Đánh đổi kỹ thuật",
                f"Vì sao em chọn kiến trúc và công nghệ hiện tại cho '{title}' thay vì một phương án phổ biến khác?",
                "- So sánh ưu nhược điểm giữa phương án đã chọn và phương án thay thế\n- Sự phù hợp với ràng buộc nguồn lực và bài toán thực tế",
            ),
            (
                QuestionDifficulty.HARD,
                "An toàn & Bảo mật",
                f"Những rủi ro bảo mật hoặc toàn vẹn dữ liệu nào có thể xảy ra trong '{title}' và em phòng ngừa ra sao?",
                "- Xác thực, phân quyền và bảo vệ dữ liệu nhạy cảm\n- Cách xử lý truy cập trái phép hoặc dữ liệu sai lệch",
            ),
            (
                QuestionDifficulty.HARD,
                "Khả năng mở rộng",
                f"Nếu số lượng người dùng và dữ liệu của '{title}' tăng gấp 10 lần, điểm nghẽn nằm ở đâu và em sẽ tối ưu thế nào?",
                "- Xác định bottleneck về CPU, bộ nhớ hoặc truy vấn DB\n- Đề xuất giải pháp caching, tối ưu truy vấn hoặc mở rộng kiến trúc",
            ),
            (
                QuestionDifficulty.HARD,
                "Hạn chế & Hướng phát triển",
                f"Đâu là hạn chế lớn nhất hiện nay của đồ án '{title}' và lộ trình cải tiến cụ thể trong tương lai là gì?",
                "- Thẳng thắn chỉ ra giới hạn kỹ thuật hoặc phạm vi chưa giải quyết\n- Đề xuất hướng nâng cấp khả thi và ưu tiên triển khai",
            ),
        ]

        items: List[GeneratedQuestionItem] = []
        for idx in range(target_count):
            diff, topic, q_text, outline = templates[idx % len(templates)]
            cid = chunk_ids[idx % len(chunk_ids)]
            items.append(
                GeneratedQuestionItem(
                    order_index=idx + 1,
                    question_text=q_text,
                    difficulty=diff,
                    topic_competency=topic,
                    expected_answer_outline=outline,
                    source_chunk_ids=[cid],
                    recommended_seconds=_RECOMMENDED_SECONDS[diff],
                )
            )
        return self._to_question_set(project.id, items)


question_generator_service = QuestionGeneratorService()
