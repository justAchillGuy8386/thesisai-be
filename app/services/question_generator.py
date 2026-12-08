import contextvars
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


_run_metrics_var: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "question_gen_run_metrics", default=None
)
_batch_tier_plan_var: contextvars.ContextVar[Optional[Dict[str, int]]] = contextvars.ContextVar(
    "question_gen_batch_tier_plan", default=None
)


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
        self.detail: Dict[str, Any] = {
            "code": self.error_code,
            "message": self.message,
            "generation_id": self.generation_id,
            "minimum": self.minimum,
            "verified": self.verified,
            "tier_counts": self.tier_counts,
            "missing_by_tier": self.missing_by_tier,
        }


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

    MIN_QUESTIONS: int = 12
    TARGET_QUESTIONS: int = 14
    MAX_QUESTIONS: int = 15
    BATCH_SIZE: int = 5
    MAX_TOPUP_ROUNDS: int = 3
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
        self._last_generation_report: Dict[str, Any] = {}
        self._preserved_candidates: Dict[
            Tuple[int, int, str], Tuple[float, List[Tuple[GeneratedQuestionItem, float]]]
        ] = {}

    @classmethod
    def quota_for_size(cls, size: int) -> Dict[QuestionDifficulty, int]:
        """Return exact (Easy, Medium, Hard) quota summing to size."""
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
        med = max(1, size - easy - hard)
        # Guarantee exact sum == size
        diff = size - (easy + med + hard)
        med += diff
        return {
            QuestionDifficulty.EASY: easy,
            QuestionDifficulty.MEDIUM: med,
            QuestionDifficulty.HARD: hard,
        }

    def _get_current_metrics(self) -> Optional[Dict[str, Any]]:
        return _run_metrics_var.get()

    def _record_drop(self, reason: str) -> None:
        metrics = _run_metrics_var.get()
        if metrics is None:
            return
        drops = metrics.setdefault("drop_reasons", {})
        drops[reason] = drops.get(reason, 0) + 1

    @staticmethod
    def _compute_doc_signature(active_chunks: List[DocumentChunk]) -> str:
        if not active_chunks:
            return "empty"
        doc_ids = sorted({getattr(c, "document_id", 0) or 0 for c in active_chunks})
        first_id = active_chunks[0].id
        last_id = active_chunks[-1].id
        return f"docs:{','.join(map(str, doc_ids))}:n={len(active_chunks)}:{first_id}-{last_id}"

    def _load_preserved_pool(
        self, key: Tuple[int, int, str]
    ) -> List[Tuple[GeneratedQuestionItem, float]]:
        entry = self._preserved_candidates.get(key)
        if not entry:
            return []
        saved_at, items = entry
        if (time.monotonic() - saved_at) > self.PRESERVED_TTL_SECONDS:
            self._preserved_candidates.pop(key, None)
            return []
        return [(q.model_copy(deep=True), score) for q, score in items]

    def _save_preserved_pool(
        self, key: Tuple[int, int, str], pool: List[Tuple[GeneratedQuestionItem, float]]
    ) -> None:
        if not pool:
            return
        if len(self._preserved_candidates) >= 32:
            oldest_k = min(self._preserved_candidates, key=lambda k: self._preserved_candidates[k][0])
            self._preserved_candidates.pop(oldest_k, None)
        self._preserved_candidates[key] = (
            time.monotonic(),
            [(q.model_copy(deep=True), score) for q, score in pool],
        )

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

    @classmethod
    def _plan_initial_batches(
        cls,
        sample_chunks: List[DocumentChunk],
        initial_goal: int,
    ) -> List[Tuple[List[DocumentChunk], int, Dict[str, int]]]:
        """
        Plan compact initial micro-batches (default 5 + 5 + 4 = 14 with tier plans 1/2/2, 1/2/2, 1/2/1)
        across the document chunks. Works even when sample_chunks < 12 by reusing rich slices safely.
        """
        total_quota = cls.quota_for_size(initial_goal)
        if initial_goal <= cls.BATCH_SIZE or len(sample_chunks) <= 2:
            plan_dict = {
                "easy": total_quota[QuestionDifficulty.EASY],
                "medium": total_quota[QuestionDifficulty.MEDIUM],
                "hard": total_quota[QuestionDifficulty.HARD],
            }
            return [(sample_chunks, initial_goal, plan_dict)]

        batch_sizes: List[int] = []
        rem = initial_goal
        while rem > 0:
            step = min(cls.BATCH_SIZE, rem)
            # Avoid a tiny trailing batch of 1-2 items by balancing the last two batches (e.g. 14 -> 5, 5, 4; 12 -> 4, 4, 4)
            if 0 < (rem - step) < 3 and rem >= 6:
                step = (rem + 1) // 2
            batch_sizes.append(step)
            rem -= step

        num_batches = len(batch_sizes)
        rem_e = total_quota[QuestionDifficulty.EASY]
        rem_m = total_quota[QuestionDifficulty.MEDIUM]
        rem_h = total_quota[QuestionDifficulty.HARD]

        n_chunks = len(sample_chunks)
        batches: List[Tuple[List[DocumentChunk], int, Dict[str, int]]] = []
        for idx, b_size in enumerate(batch_sizes):
            batches_left = num_batches - idx
            b_e = min(b_size, math.ceil(rem_e / batches_left)) if rem_e > 0 else 0
            b_m = min(b_size - b_e, math.ceil(rem_m / batches_left)) if rem_m > 0 else 0
            b_h = max(0, b_size - b_e - b_m)
            if b_h > rem_h:
                surplus = b_h - rem_h
                b_h = rem_h
                add_m = min(surplus, max(0, rem_m - b_m))
                b_m += add_m
                b_e += surplus - add_m
            rem_e = max(0, rem_e - b_e)
            rem_m = max(0, rem_m - b_m)
            rem_h = max(0, rem_h - b_h)

            c_start = (idx * n_chunks) // num_batches
            c_end = ((idx + 1) * n_chunks) // num_batches
            b_chunks = sample_chunks[c_start:c_end]
            need_ctx = min(n_chunks, max(2, b_size))
            if len(b_chunks) < need_ctx:
                win_start = max(0, min(c_start, n_chunks - need_ctx))
                b_chunks = sample_chunks[win_start : win_start + need_ctx]
            batches.append((b_chunks or sample_chunks, b_size, {"easy": b_e, "medium": b_m, "hard": b_h}))

        return batches

    @staticmethod
    def _count_pool_by_tier(
        pool: List[Tuple[GeneratedQuestionItem, float]]
    ) -> Dict[QuestionDifficulty, int]:
        counts = {
            QuestionDifficulty.EASY: 0,
            QuestionDifficulty.MEDIUM: 0,
            QuestionDifficulty.HARD: 0,
        }
        for q, _ in pool:
            counts[q.difficulty] = counts.get(q.difficulty, 0) + 1
        return counts

    def _select_valid_set(
        self,
        pool: List[Tuple[GeneratedQuestionItem, float]],
        allowed_sizes: List[int],
        active_chunks: List[DocumentChunk],
    ) -> Optional[List[GeneratedQuestionItem]]:
        """
        Attempt to select the largest valid question set in allowed_sizes (e.g. [15, 14, 13, 12])
        whose real classified cognitive difficulties satisfy quota_for_size(size).
        NEVER relabels difficulty to force-fit a quota.
        """
        if not pool:
            return None

        buckets: Dict[QuestionDifficulty, List[Tuple[GeneratedQuestionItem, float]]] = {
            QuestionDifficulty.EASY: [],
            QuestionDifficulty.MEDIUM: [],
            QuestionDifficulty.HARD: [],
        }
        for q, score in pool:
            buckets[q.difficulty].append((q, score))

        for tier in buckets:
            buckets[tier].sort(key=lambda pair: pair[1], reverse=True)

        chosen_size: Optional[int] = None
        chosen_quota: Optional[Dict[QuestionDifficulty, int]] = None
        for candidate_size in sorted(allowed_sizes, reverse=True):
            quota = self.quota_for_size(candidate_size)
            if all(len(buckets[t]) >= quota[t] for t in quota):
                chosen_size = candidate_size
                chosen_quota = quota
                break

        if chosen_size is None or chosen_quota is None:
            return None

        # Within each tier, prefer diverse source chunks when grounding scores are close
        page_by_id = {c.id: (c.page_number or 10**9) for c in active_chunks}
        ordered: List[GeneratedQuestionItem] = []
        used_primary_chunks: Set[int] = set()

        for tier in (QuestionDifficulty.EASY, QuestionDifficulty.MEDIUM, QuestionDifficulty.HARD):
            needed_k = chosen_quota[tier]
            candidates = list(buckets[tier])
            picked: List[GeneratedQuestionItem] = []

            # Pass 1: pick items whose primary source chunk hasn't been over-used yet
            deferred: List[GeneratedQuestionItem] = []
            for q, _ in candidates:
                if len(picked) >= needed_k:
                    break
                primary_cid = q.source_chunk_ids[0] if q.source_chunk_ids else -1
                if primary_cid != -1 and primary_cid in used_primary_chunks:
                    deferred.append(q)
                else:
                    picked.append(q)
                    if primary_cid != -1:
                        used_primary_chunks.add(primary_cid)

            for q in deferred:
                if len(picked) >= needed_k:
                    break
                picked.append(q)

            picked.sort(
                key=lambda q: min((page_by_id.get(cid, 10**9) for cid in q.source_chunk_ids), default=10**9)
            )
            ordered.extend(picked)

        self._diversify_question_openers(ordered)
        self._review_topic_competencies(ordered)
        return ordered

    @classmethod
    def _build_topup_tier_plan(
        cls,
        missing_by_tier: Dict[QuestionDifficulty, int],
        batch_limit: int,
    ) -> Dict[str, int]:
        """
        Compute exact per-tier request counts for a top-up batch (max batch_limit).
        Tiers with 0 deficit receive 0 requests (never asks for extra HARD when HARD is already full!).
        Adds +1 buffer only on missing tiers if capacity allows.
        """
        plan = {
            QuestionDifficulty.EASY: 0,
            QuestionDifficulty.MEDIUM: 0,
            QuestionDifficulty.HARD: 0,
        }
        total_missing = sum(max(0, v) for v in missing_by_tier.values())
        if total_missing <= 0:
            return {"easy": 0, "medium": 0, "hard": 0}

        remaining_cap = batch_limit
        # Priority order: fill largest deficits first (breaking ties EASY -> MEDIUM -> HARD)
        tier_priority = sorted(
            (QuestionDifficulty.EASY, QuestionDifficulty.MEDIUM, QuestionDifficulty.HARD),
            key=lambda t: (
                -missing_by_tier.get(t, 0),
                0 if t == QuestionDifficulty.EASY else (1 if t == QuestionDifficulty.MEDIUM else 2),
            ),
        )
        for t in tier_priority:
            need = max(0, missing_by_tier.get(t, 0))
            if need <= 0 or remaining_cap <= 0:
                continue
            take = min(need, remaining_cap)
            plan[t] = take
            remaining_cap -= take

        # If batch capacity remains (e.g. only 1-2 questions missing), add +1 buffer ONLY to tiers that actually had a deficit
        if remaining_cap > 0:
            for t in tier_priority:
                if remaining_cap <= 0:
                    break
                if missing_by_tier.get(t, 0) > 0:
                    plan[t] += 1
                    remaining_cap -= 1

        return {
            "easy": plan[QuestionDifficulty.EASY],
            "medium": plan[QuestionDifficulty.MEDIUM],
            "hard": plan[QuestionDifficulty.HARD],
        }

    def generate_questions_for_project(
        self,
        db: Session,
        project_id: int,
        target_count: int = 12,
        allow_fallback: bool = False,
    ) -> GeneratedQuestionSet:
        """
        Generates evidence-grounded defense questions for a thesis project.
        Standard flow (target_count >= 12) strictly requires at least MIN_QUESTIONS (12)
        valid, grounded, non-duplicate questions satisfying exact tier quotas (12..15),
        topping up missing tiers up to MAX_TOPUP_ROUNDS without ever silently lowering
        the minimum to chunk count or substituting generic templates.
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

        # 3. Decouple session minimum/target from substantive chunk count (Section 5.1)
        substantive_chunks = self._get_substantive_chunks(active_chunks)
        is_standard_session = target_count >= self.MIN_QUESTIONS

        if allow_fallback:
            # Explicit general fallback mode only (never used implicitly for standard personalized sessions)
            fb_target = min(target_count, max(4, len(substantive_chunks)))
            fb_samples = self._select_representative_chunks(
                active_chunks, max_chunks=min(15, max(fb_target, 12)), vary_selection=False
            )
            fallback_raw = self._build_heuristic_questions(
                project=project,
                profile_data=profile_data,
                chunks=fb_samples,
                target_count=fb_target,
            )
            questions = self._audit_and_refine_spoken_questions(
                project=project,
                questions=fallback_raw,
                active_chunks=active_chunks,
                allow_llm_rewrite=False,
            )
            for idx_q, q in enumerate(questions, start=1):
                q.difficulty = self._classify_cognitive_difficulty(
                    q.question_text, q.expected_answer_outline
                )
            rank = {
                QuestionDifficulty.EASY: 0,
                QuestionDifficulty.MEDIUM: 1,
                QuestionDifficulty.HARD: 2,
            }
            questions.sort(key=lambda item: rank.get(item.difficulty, 1))
            for idx_q, q in enumerate(questions, start=1):
                q.order_index = idx_q
            e_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.EASY)
            m_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.MEDIUM)
            h_cnt = sum(1 for q in questions if q.difficulty == QuestionDifficulty.HARD)
            self._last_generation_report = {
                "generation_id": generation_id,
                "project_id": project_id,
                "requested_questions": target_count,
                "substantive_chunk_count": len(substantive_chunks),
                "final_questions": len(questions),
                "tier_counts": {"easy": e_cnt, "medium": m_cnt, "hard": h_cnt},
                "status": "fallback",
                "fallback_used": True,
                "stop_reason": "explicit_fallback",
                "generation_seconds": round(time.monotonic() - t_start, 2),
            }
            return GeneratedQuestionSet(
                project_id=project_id,
                questions=questions,
                total_questions=len(questions),
                easy_count=e_cnt,
                medium_count=m_cnt,
                hard_count=h_cnt,
            )

        if is_standard_session:
            min_required = target_count
            if target_count == self.MIN_QUESTIONS:
                initial_goal = self.TARGET_QUESTIONS  # 14 (5 + 5 + 4)
                allowed_sizes = [15, 14, 13, 12]
            elif target_count <= self.MAX_QUESTIONS:
                initial_goal = min(self.MAX_QUESTIONS, target_count + 1)
                allowed_sizes = list(range(self.MAX_QUESTIONS, target_count - 1, -1))
            else:
                # Respect explicit 16..20 requests without silently clamping to 15
                initial_goal = target_count
                allowed_sizes = [target_count]
        else:
            # Specialized sub-12 internal/custom request
            min_required = target_count
            initial_goal = target_count
            allowed_sizes = [target_count]

        # Early check for blatantly empty/TOC-only documents with almost zero substantive content
        total_substantive_chars = sum(len((c.text or "").strip()) for c in substantive_chunks)
        if is_standard_session and (not substantive_chunks or total_substantive_chars < 220):
            min_q = self.quota_for_size(min_required)
            missing_init = {
                "easy": min_q[QuestionDifficulty.EASY],
                "medium": min_q[QuestionDifficulty.MEDIUM],
                "hard": min_q[QuestionDifficulty.HARD],
            }
            msg = (
                "Tài liệu hiện tại quá ngắn hoặc chưa có đủ nội dung chuyên môn (ngoài mục lục/trang bìa) "
                f"để sinh tối thiểu {min_required} câu hỏi có căn cứ. Vui lòng tải lên báo cáo đầy đủ hơn."
            )
            self._last_generation_report = {
                "generation_id": generation_id,
                "project_id": project_id,
                "requested_questions": target_count,
                "minimum_required": min_required,
                "substantive_chunk_count": len(substantive_chunks),
                "final_questions": 0,
                "status": "failed",
                "fallback_used": False,
                "stop_reason": "insufficient_document_substance",
                "generation_seconds": round(time.monotonic() - t_start, 2),
            }
            raise QuestionGenerationError(
                message=msg,
                error_code="insufficient_document_substance",
                status_code=422,
                generation_id=generation_id,
                minimum=min_required,
                verified=0,
                tier_counts={"easy": 0, "medium": 0, "hard": 0},
                missing_by_tier=missing_init,
            )

        sample_chunks = self._select_representative_chunks(
            active_chunks,
            max_chunks=min(15, max(initial_goal, 12)),
            vary_selection=(len(substantive_chunks) >= 14),
        )
        planned_batches = self._plan_initial_batches(sample_chunks, initial_goal)

        doc_sig = self._compute_doc_signature(active_chunks)
        cache_key = (int(project.student_id or 0), int(project_id), doc_sig)
        preserved_seed = self._load_preserved_pool(cache_key)

        run_metrics: Dict[str, Any] = {
            "generation_id": generation_id,
            "project_id": project_id,
            "model": self.model,
            "requested_questions": target_count,
            "minimum_required": min_required,
            "effective_target": initial_goal,
            "substantive_chunk_count": len(substantive_chunks),
            "reused_preserved_candidates": len(preserved_seed),
            "batch_sizes": [b_target for _, b_target, _ in planned_batches],
            "batches": [],
            "topup_rounds": [],
            "parsed_items": 0,
            "passed_item_validation": 0,
            "passed_spoken_audit": 0,
            "passed_grounding": 0,
            "after_deduplication": 0,
            "final_questions": 0,
            "drop_reasons": {},
            "stop_reason": "",
            "status": "running",
            "fallback_used": False,
        }
        metrics_token = _run_metrics_var.set(run_metrics)

        # Bounded CPU wall-clock & LLM call budget (prevents runaway nested retries)
        max_wall_seconds = max(45.0, self.timeout * 1.4)
        max_total_batches = len(planned_batches) + self.MAX_TOPUP_ROUNDS + 1
        batches_executed = 0

        def _emit_summary(status_label: str, stop_reason: str, error_detail: Optional[str] = None) -> None:
            run_metrics["status"] = status_label
            run_metrics["stop_reason"] = stop_reason
            run_metrics["fallback_used"] = False
            run_metrics["generation_seconds"] = round(time.monotonic() - t_start, 2)
            if error_detail:
                run_metrics["error"] = error_detail
            self._last_generation_report = dict(run_metrics)
            logger.info("question_generation_summary %s", json.dumps(run_metrics, ensure_ascii=False))

        def _validate_and_merge_pool(
            existing_pool: List[Tuple[GeneratedQuestionItem, float]],
            new_raw: List[GeneratedQuestionItem],
        ) -> Tuple[List[Tuple[GeneratedQuestionItem, float]], int]:
            if not new_raw:
                return existing_pool, 0
            run_metrics["passed_item_validation"] += len(new_raw)
            audited = self._audit_and_refine_spoken_questions(
                project=project,
                questions=new_raw,
                active_chunks=active_chunks,
                allow_llm_rewrite=True,
            )
            run_metrics["passed_spoken_audit"] += len(audited)
            grounded = self._verify_and_reground_questions(
                db=db,
                project=project,
                questions=audited,
                active_chunks=active_chunks,
            )
            run_metrics["passed_grounding"] += len(grounded)
            for q_obj, _ in grounded:
                q_obj.difficulty = self._classify_cognitive_difficulty(
                    q_obj.question_text,
                    q_obj.expected_answer_outline,
                    initial_difficulty=q_obj.difficulty,
                )
            prev_len = len(existing_pool)
            merged = self._deduplicate_by_answer_equivalence(existing_pool + grounded)
            run_metrics["after_deduplication"] = len(merged)
            return merged, max(0, len(merged) - prev_len)

        try:
            pool: List[Tuple[GeneratedQuestionItem, float]] = list(preserved_seed)
            for q_seed, _ in pool:
                q_seed.difficulty = self._classify_cognitive_difficulty(
                    q_seed.question_text,
                    q_seed.expected_answer_outline,
                    initial_difficulty=q_seed.difficulty,
                )

            # If preserved candidates from a recent partial attempt already leave only a small deficit,
            # skip repeating all 3 initial batches and let the targeted top-up loop finish the missing tiers!
            ollama_transport_failures = 0
            total_batch_calls = 0
            last_transport_err: Optional[Exception] = None

            if len(pool) < max(4, min_required // 2):
                raw_round0: List[GeneratedQuestionItem] = [q for q, _ in pool]
                round0_new: List[GeneratedQuestionItem] = []

                for b_idx, (batch_chunks, batch_target, batch_plan) in enumerate(planned_batches):
                    if (time.monotonic() - t_start) >= max_wall_seconds:
                        break
                    total_batch_calls += 1
                    batches_executed += 1
                    plan_tok = _batch_tier_plan_var.set({**batch_plan, "round_index": 0, "batch_id": b_idx + 1})
                    try:
                        batch_items = self._call_ollama_generate_questions(
                            project=project,
                            profile_data=profile_data,
                            chunks=batch_chunks,
                            target_count=batch_target,
                            existing_questions=raw_round0 if raw_round0 else None,
                        )
                        if batch_items:
                            round0_new.extend(batch_items)
                            raw_round0.extend(batch_items)
                    except Exception as e:
                        logger.warning(
                            f"[{generation_id}] Initial batch {b_idx + 1}/{len(planned_batches)} failed: {type(e).__name__}: {e}"
                        )
                        if self._is_ollama_transport_error(e):
                            ollama_transport_failures += 1
                            last_transport_err = e
                            if isinstance(e, httpx.ConnectError) and ollama_transport_failures >= 2:
                                break
                    finally:
                        _batch_tier_plan_var.reset(plan_tok)

                pool, _ = _validate_and_merge_pool(pool, round0_new)

            # Fast fail with 503 if Ollama refused / timed out on every initial batch and pool is empty
            if not pool and total_batch_calls > 0 and ollama_transport_failures >= total_batch_calls and last_transport_err is not None:
                msg = (
                    "Dịch vụ AI local (Ollama) đang gián đoạn hoặc phản hồi quá chậm. "
                    "Tài liệu đồ án của bạn vẫn được giữ nguyên — hãy kiểm tra Ollama và bấm Thử lại."
                )
                _emit_summary("failed", stop_reason="ollama_unavailable", error_detail=f"ollama_unavailable:{type(last_transport_err).__name__}")
                raise QuestionGenerationError(
                    message=msg,
                    error_code="ollama_unavailable",
                    status_code=503,
                    generation_id=generation_id,
                    minimum=min_required,
                    verified=0,
                )

            # 5. Multi-round tier-aware top-up loop (Section 5.3: up to MAX_TOPUP_ROUNDS = 3)
            max_topup = self.MAX_TOPUP_ROUNDS if is_standard_session else 1
            stalled_rounds = 0
            used_topup_chunk_Windows: Set[Tuple[int, ...]] = set()
            stop_reason = "max_topup_rounds_reached"

            for round_idx in range(max_topup + 1):
                selected = self._select_valid_set(pool, allowed_sizes, active_chunks)
                if selected is not None:
                    stop_reason = "quota_satisfied"
                    # Clear preserved cache once a complete session succeeds
                    self._preserved_candidates.pop(cache_key, None)
                    for idx_q, q in enumerate(selected, start=1):
                        q.order_index = idx_q
                    easy_cnt = sum(1 for q in selected if q.difficulty == QuestionDifficulty.EASY)
                    med_cnt = sum(1 for q in selected if q.difficulty == QuestionDifficulty.MEDIUM)
                    hard_cnt = sum(1 for q in selected if q.difficulty == QuestionDifficulty.HARD)
                    run_metrics["final_questions"] = len(selected)
                    run_metrics["tier_counts"] = {"easy": easy_cnt, "medium": med_cnt, "hard": hard_cnt}
                    _emit_summary("completed", stop_reason=stop_reason)
                    return GeneratedQuestionSet(
                        project_id=project_id,
                        questions=selected,
                        total_questions=len(selected),
                        easy_count=easy_cnt,
                        medium_count=med_cnt,
                        hard_count=hard_cnt,
                    )

                if round_idx == max_topup:
                    stop_reason = "max_topup_rounds_reached"
                    break
                if (time.monotonic() - t_start) >= max_wall_seconds:
                    stop_reason = "wall_time_budget_exhausted"
                    break
                if batches_executed >= max_total_batches:
                    stop_reason = "batch_call_budget_exhausted"
                    break

                min_quota = self.quota_for_size(min_required)
                cur_tier_counts = self._count_pool_by_tier(pool)
                missing_by_tier = {
                    t: max(0, min_quota[t] - cur_tier_counts.get(t, 0))
                    for t in (QuestionDifficulty.EASY, QuestionDifficulty.MEDIUM, QuestionDifficulty.HARD)
                }
                tier_plan = self._build_topup_tier_plan(missing_by_tier, self.BATCH_SIZE)
                needed_batch = sum(tier_plan.values())
                if needed_batch <= 0:
                    stop_reason = "no_tier_deficit"
                    break

                # Select chunks for this top-up round: uncovered sections first, or rotated rich chunks on compact docs (T07)
                covered_chunk_ids = {cid for q, _ in pool for cid in q.source_chunk_ids}
                covered_pages = {
                    c.page_number
                    for c in active_chunks
                    if c.id in covered_chunk_ids and c.page_number is not None
                }
                topup_chunks = self._select_uncovered_chunks(
                    substantive_chunks=substantive_chunks,
                    covered_chunk_ids=covered_chunk_ids,
                    covered_pages=covered_pages,
                    max_chunks=min(7, needed_batch + 2),
                )
                if len(topup_chunks) < 2 and substantive_chunks:
                    # Rich compact document: rotate across highest-askability chunks not used together in the exact same window
                    ranked_rich = sorted(
                        substantive_chunks,
                        key=lambda c: (
                            0 if c.id in covered_chunk_ids else 1,
                            self._score_chunk_askability(c),
                            len(c.text or ""),
                        ),
                        reverse=True,
                    )
                    win_size = min(len(ranked_rich), max(2, min(6, needed_batch + 1)))
                    offset = (round_idx * 2) % max(1, len(ranked_rich))
                    rotated = (ranked_rich[offset:] + ranked_rich[:offset])[:win_size]
                    topup_chunks = sorted(
                        rotated,
                        key=lambda c: (c.page_number or 10**9, c.chunk_index or 10**9, c.id),
                    )

                if not topup_chunks:
                    stop_reason = "no_available_chunks"
                    break

                win_sig = tuple(c.id for c in topup_chunks)
                if stalled_rounds >= 1 and win_sig in used_topup_chunk_Windows and len(substantive_chunks) <= len(topup_chunks):
                    stop_reason = "no_progress_exhausted_sources"
                    break
                used_topup_chunk_Windows.add(win_sig)

                deficit_before_str = {
                    "easy": missing_by_tier[QuestionDifficulty.EASY],
                    "medium": missing_by_tier[QuestionDifficulty.MEDIUM],
                    "hard": missing_by_tier[QuestionDifficulty.HARD],
                }
                batches_executed += 1
                plan_tok = _batch_tier_plan_var.set(
                    {**tier_plan, "round_index": round_idx + 1, "batch_id": batches_executed}
                )
                new_unique = 0
                topup_err_str: Optional[str] = None
                try:
                    extra_raw = self._call_ollama_generate_questions(
                        project=project,
                        profile_data=profile_data,
                        chunks=topup_chunks,
                        target_count=needed_batch,
                        existing_questions=[q for q, _ in pool] if pool else None,
                    )
                    pool, new_unique = _validate_and_merge_pool(pool, extra_raw)
                except Exception as topup_err:
                    topup_err_str = f"{type(topup_err).__name__}: {str(topup_err)[:140]}"
                    logger.warning(f"[{generation_id}] Top-up round {round_idx + 1} error: {topup_err}")
                    if isinstance(topup_err, httpx.ConnectError):
                        last_transport_err = topup_err
                        stop_reason = "ollama_unavailable"
                        break
                finally:
                    _batch_tier_plan_var.reset(plan_tok)

                after_counts = self._count_pool_by_tier(pool)
                after_counts_str = {
                    "easy": after_counts[QuestionDifficulty.EASY],
                    "medium": after_counts[QuestionDifficulty.MEDIUM],
                    "hard": after_counts[QuestionDifficulty.HARD],
                }
                run_metrics["topup_rounds"].append(
                    {
                        "round_index": round_idx + 1,
                        "requested_plan": tier_plan,
                        "tier_deficit_before": deficit_before_str,
                        "new_unique_valid": new_unique,
                        "tier_counts_after": after_counts_str,
                        "pool_size_after": len(pool),
                        **({"error": topup_err_str} if topup_err_str else {}),
                    }
                )

                if new_unique == 0:
                    stalled_rounds += 1
                    if stalled_rounds >= 2:
                        stop_reason = "no_progress"
                        break
                else:
                    stalled_rounds = 0

            # 6. Exhausted budget without meeting full session contract -> preserve valid candidates & raise structured error
            if pool:
                self._save_preserved_pool(cache_key, pool)

            final_tier_counts_enum = self._count_pool_by_tier(pool)
            tier_counts_out = {
                "easy": final_tier_counts_enum[QuestionDifficulty.EASY],
                "medium": final_tier_counts_enum[QuestionDifficulty.MEDIUM],
                "hard": final_tier_counts_enum[QuestionDifficulty.HARD],
            }
            min_quota = self.quota_for_size(min_required)
            missing_out = {
                "easy": max(0, min_quota[QuestionDifficulty.EASY] - tier_counts_out["easy"]),
                "medium": max(0, min_quota[QuestionDifficulty.MEDIUM] - tier_counts_out["medium"]),
                "hard": max(0, min_quota[QuestionDifficulty.HARD] - tier_counts_out["hard"]),
            }
            run_metrics["final_questions"] = len(pool)
            run_metrics["tier_counts"] = tier_counts_out
            run_metrics["missing_by_tier"] = missing_out

            if not pool and stop_reason == "ollama_unavailable" and last_transport_err is not None:
                msg = (
                    "Dịch vụ AI local (Ollama) đang gián đoạn hoặc phản hồi quá chậm. "
                    "Tài liệu đồ án của bạn vẫn được giữ nguyên — hãy kiểm tra Ollama và bấm Thử lại."
                )
                _emit_summary("failed", stop_reason="ollama_unavailable", error_detail=str(last_transport_err)[:160])
                raise QuestionGenerationError(
                    message=msg,
                    error_code="ollama_unavailable",
                    status_code=503,
                    generation_id=generation_id,
                    minimum=min_required,
                    verified=0,
                    tier_counts=tier_counts_out,
                    missing_by_tier=missing_out,
                )

            if not pool:
                msg = (
                    "Hệ thống chưa tạo được câu hỏi đạt chuẩn căn cứ từ tài liệu trong lượt này "
                    f"(mã phiên sinh: {generation_id}). Tài liệu của bạn vẫn được giữ nguyên — vui lòng bấm Thử lại."
                )
                _emit_summary("failed", stop_reason=stop_reason, error_detail="generation_empty")
                raise QuestionGenerationError(
                    message=msg,
                    error_code="generation_empty",
                    status_code=422,
                    generation_id=generation_id,
                    minimum=min_required,
                    verified=0,
                    tier_counts=tier_counts_out,
                    missing_by_tier=missing_out,
                )

            if len(pool) >= min_required:
                err_code = "insufficient_difficulty_coverage"
                missing_desc = ", ".join(
                    f"{cnt} câu {lbl}"
                    for k, lbl in (("easy", "Dễ"), ("medium", "Trung bình"), ("hard", "Khó"))
                    if (cnt := missing_out[k]) > 0
                )
                msg = (
                    f"Đã có {len(pool)} câu hợp lệ nhưng phân bố độ khó chưa đạt chuẩn (còn thiếu {missing_desc}). "
                    "Các câu hợp lệ đã được giữ tạm — bạn có thể bấm Thử lại để sinh bổ sung phần còn thiếu."
                )
            else:
                err_code = "insufficient_verified_questions"
                msg = (
                    f"Đã có {len(pool)}/{min_required} câu đạt chuẩn căn cứ "
                    f"(Dễ: {tier_counts_out['easy']}, Trung bình: {tier_counts_out['medium']}, Khó: {tier_counts_out['hard']}). "
                    "Các câu hợp lệ đã được giữ tạm — bạn hãy bấm Thử lại để sinh bổ sung đủ bộ câu hỏi."
                )

            _emit_summary("failed", stop_reason=stop_reason, error_detail=err_code)
            raise QuestionGenerationError(
                message=msg,
                error_code=err_code,
                status_code=422,
                generation_id=generation_id,
                minimum=min_required,
                verified=len(pool),
                tier_counts=tier_counts_out,
                missing_by_tier=missing_out,
            )
        finally:
            _run_metrics_var.reset(metrics_token)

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
        active_plan = _batch_tier_plan_var.get()
        if active_plan is not None:
            easy_target = max(0, int(active_plan.get("easy", 0)))
            medium_target = max(0, int(active_plan.get("medium", 0)))
            hard_target = max(0, int(active_plan.get("hard", 0)))
        else:
            q_default = self.quota_for_size(target_count)
            easy_target = q_default[QuestionDifficulty.EASY]
            medium_target = q_default[QuestionDifficulty.MEDIUM]
            hard_target = q_default[QuestionDifficulty.HARD]

        major_str = project.topic or "đào tạo Đại học"
        system_prompt = (
            f"Bạn là Giảng viên Phản biện trong Hội đồng Bảo vệ Đồ Án / Khóa Luận Tốt Nghiệp chuyên ngành {major_str}.\n"
            f"Nhiệm vụ: Đọc các đoạn nội dung trích từ tài liệu của sinh viên và đặt đúng {target_count} câu hỏi vấn đáp trực tiếp "
            "bám sát đúng những gì sinh viên thực sự đã trình bày, lựa chọn, đo đạc hoặc giới hạn trong tài liệu.\n\n"
            "NGUYÊN TẮC BẮT BUỘC:\n"
            "1. PHÂN BẬC THAO TÁC TƯ DUY RÕ RÀNG (CHỈ ĐẶT ĐÚNG SỐ LƯỢNG TỪNG MỨC ĐƯỢC YÊU CẦU):\n"
            "   - Mức 'easy' (Nhận biết & Tóm tắt): Yêu cầu sinh viên xác định, nêu rõ hoặc tóm tắt mục tiêu, đối tượng, phạm vi, quy trình chính hoặc kết quả đã nêu trực tiếp trong tài liệu. Không bắt giả định mở rộng hay phân tích đánh đổi ở câu 'easy'.\n"
            "   - Mức 'medium' (Giải thích & Vận dụng): Yêu cầu sinh viên giải thích căn cứ lựa chọn phương pháp/công cụ, liên hệ dữ kiện trong bài với quyết định thực hiện, hoặc giải thích cách cơ chế trong đề tài xử lý một trường hợp cụ thể.\n"
            "   - Mức 'hard' (Phản biện & Đánh giá): Yêu cầu sinh viên đánh giá giới hạn của bằng chứng/kết quả hiện có, bảo vệ sự đánh đổi giữa các phương án, hoặc phân tích tác động khi điều kiện áp dụng thay đổi.\n"
            "2. BÁM CHẶT TÀI LIỆU RIÊNG CỦA ĐỀ TÀI (KHÔNG DÙNG KHUÔN MẪU CỐ ĐỊNH):\n"
            "   - Không mặc định mọi đề tài đều có khảo sát, phần mềm, kiểm thử hiệu năng hay kế hoạch mở rộng; chỉ hỏi về nội dung thực sự xuất hiện trong các đoạn nguồn được cấp.\n"
            "   - Mệnh đề khẳng định về việc sinh viên đã làm hoặc hạn chế đang gặp phải có căn cứ trực tiếp trong đoạn nguồn; chỉ phần mở rộng mới dùng giả định ('Nếu...', 'Giả sử...').\n"
            "   - Không đặt hai câu có cùng nội dung trả lời.\n"
            "3. TIÊU CHUẨN ĐỌC THÀNH TIẾNG TRƯỚC HỘI ĐỒNG:\n"
            "   - Hỏi trực tiếp sinh viên bằng ngôi 'bạn', 100% tiếng Việt tự nhiên, kết thúc bằng dấu '?', tuyệt đối không dùng chữ Hán và không để sót dấu ngoặc vuông mẫu '[...]'.\n"
            "   - TUYỆT ĐỐI CẤM viết mã đoạn nguồn ('S1', 'S2', 'chunk', '#123', 'đoạn trích'), cấm lấy tên mục làm chủ ngữ ('Mục ... đã', 'Chương 1 trình bày gì'), cấm gọi số hiệu bảng/hình/công thức đứng trơ trọi ('công thức 2.2', 'bảng 3.3') mà không nêu bản chất nội dung, và cấm hỏi ngôi thứ ba ('tác giả', 'sinh viên đã nói').\n"
            "4. ĐỊNH DẠNG ĐẦU RA JSON (KHỚP SCHEMA):\n"
            "   - Trả về duy nhất 1 đối tượng JSON có khóa 'questions' là mảng các phần tử, mỗi phần tử gồm:\n"
            "     + 'question_text': chuỗi câu hỏi hoàn chỉnh.\n"
            "     + 'difficulty': 'easy' | 'medium' | 'hard' (khớp đúng thao tác tư duy và số lượng yêu cầu).\n"
            "     + 'topic_competency': cụm danh từ ngắn 2-4 từ chỉ chủ đề chuyên môn (không viết động từ hướng dẫn).\n"
            "     + 'expected_answer_outline': mảng gồm 2 đến 3 chuỗi ngắn nêu các ý chính và bằng chứng cần có trong câu trả lời.\n"
            "     + 'source_refs': mảng mã nguồn đã dùng như [\"S1\"] (chỉ đặt tại trường này, cấm đưa vào lời hỏi).\n"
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

        tier_parts: List[str] = []
        if easy_target > 0:
            tier_parts.append(
                f"{easy_target} câu 'easy' (nhận biết, xác định, tóm tắt mục tiêu/phạm vi hoặc kết quả thực tế đã trình bày rõ trong đoạn trích)"
            )
        if medium_target > 0:
            tier_parts.append(
                f"{medium_target} câu 'medium' (giải thích lý do lựa chọn giải pháp/phương pháp hoặc liên hệ dữ kiện với cách thực hiện)"
            )
        if hard_target > 0:
            tier_parts.append(
                f"{hard_target} câu 'hard' (phản biện giới hạn bằng chứng, bảo vệ đánh đổi hoặc xét tình huống mới)"
            )
        tier_req = (
            "Phân bổ bắt buộc của lượt này: " + "; ".join(tier_parts) + ". "
            if tier_parts
            else ""
        )

        if existing_questions:
            user_content = (
                f"{chr(10).join(context_parts)}\n\n"
                f"Hãy đặt đúng {target_count} câu hỏi vấn đáp MỚI trực tiếp cho sinh viên ('bạn') từ các đoạn nội dung trên. "
                f"{tier_req}"
                f"KHÔNG đặt thêm mức độ khó không được yêu cầu ở trên, KHÔNG trùng đáp án với các câu đã hỏi, KHÔNG lấy tên mục làm chủ ngữ ('Mục ... đã'), KHÔNG nhắc mã S1/S2 hay số hiệu công thức/bảng trơ trọi trong 'question_text', điền đủ 'expected_answer_outline' và 'source_refs' dưới dạng JSON hợp lệ."
            )
        else:
            user_content = (
                f"{chr(10).join(context_parts)}\n\n"
                f"Hãy đặt đúng {target_count} câu hỏi vấn đáp bảo vệ trực tiếp cho sinh viên ('bạn') từ các đoạn nội dung trên. "
                f"{tier_req}"
                f"Câu hỏi phải tự nhiên khi đọc thành tiếng (tuyệt đối không viết mã S1/S2, chữ 'chunk', chữ 'tác giả', 'Mục ... đã', hay số hiệu công thức/bảng như '(2.2)' vào 'question_text'), "
                f"điền đầy đủ 'expected_answer_outline' (2-3 ý) và 'source_refs' dưới dạng JSON hợp lệ."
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
                "round_index": active_plan.get("round_index", 0) if active_plan else 0,
                "batch_id": active_plan.get("batch_id", 1) if active_plan else 1,
                "requested": target_count,
                "target": target_count,
                "tier_plan": {"easy": easy_target, "medium": medium_target, "hard": hard_target},
                "attempt": attempt + 1,
                "used_schema": attempt == 0,
            }
            cur_metrics = self._get_current_metrics()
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
                if cur_metrics is not None:
                    cur_metrics["batches"].append(batch_stat)

                if extracted_items:
                    raw_questions = extracted_items
                    if cur_metrics is not None:
                        cur_metrics["parsed_items"] += len(extracted_items)
                    break

                logger.warning(
                    f"Ollama question JSON yielded 0 items on attempt {attempt + 1}/2 (shape={json_shape}). Raw snippet: {raw_content[:180]}"
                )
            except Exception as req_err:
                batch_stat["error"] = f"{type(req_err).__name__}: {str(req_err)[:160]}"
                if cur_metrics is not None:
                    cur_metrics["batches"].append(batch_stat)
                # Avoid nested double timeouts: only retry inside _call_ollama on fast schema/HTTP status issues, never on ReadTimeout/ConnectError
                if attempt == 0 and not isinstance(req_err, (httpx.ConnectError, httpx.ReadTimeout)):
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
        Check each clause/sentence of a question independently so that a trailing hypothetical
        clause ('Nếu...') NEVER excuses an unsupported factual assertion in an earlier clause
        (e.g. 'Hệ thống đã thử nghiệm với 5.000 người dùng. Nếu mở rộng thêm thì sao?').
        """
        q_text = (question_text or "").strip()
        if not q_text:
            return False, ""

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

        hypothetical_re = re.compile(
            r"\b(?:nếu|giả sử|giả định|trong trường hợp|khi mở rộng|khi lượng|khi số lượng|khi quy mô|khi\s+(?:có|đạt|lên\s+tới)\s+\d+|nếu tăng|nếu mở rộng|giả thiết)\b",
            re.IGNORECASE,
        )
        # Also split before mid-sentence hypothetical scale clauses ("... nằm ở đâu khi có 10.000 người dùng...")
        clauses = re.split(
            r"(?<=[.?!;])\s+|\s*,\s*(?=(?:nếu|giả sử|giả định|vậy nếu|trong trường hợp)\b)|\s+(?=khi\s+(?:có|đạt|mở\s+rộng|quy\s+mô|số\s+lượng|lượng)\b)",
            q_text,
            flags=re.IGNORECASE,
        )

        for raw_clause in clauses:
            clause = raw_clause.strip()
            if not clause:
                continue

            # If a single sentence has "..., nếu ..." inside it, still check the asserted prefix before "nếu"
            hyp_match = hypothetical_re.search(clause)
            if hyp_match:
                prefix_before_hyp = clause[: hyp_match.start()].strip(" ,;:-")
                # Purely hypothetical clause (marker is at/near the beginning) -> allowed critique
                if len(prefix_before_hyp) < 18:
                    continue
                clause = prefix_before_hyp

            # Strip contrast/negative phrases ("thay vì ...", "chưa triển khai ...", "không sử dụng ...")
            asserted_text = re.sub(
                r"(?:thay vì|so với|chưa\s+(?:triển khai|áp dụng|hỗ trợ|kiểm thử|sử dụng|tích hợp)|không\s+(?:sử dụng|dùng|áp dụng))[^,?.:;]*",
                " ",
                clause,
                flags=re.IGNORECASE,
            )

            # 1. Check explicit quantitative claims with units in this asserted clause
            unit_matches = re.findall(
                r"\b(\d+(?:[.,]\d+)?)\s*(?:%|ms|req/s|người dùng|users?|mẫu|chi nhánh|bản ghi|khách hàng|bệnh nhân|gb|mb|triệu|nghìn)\b",
                asserted_text.lower(),
            )
            for raw_num in unit_matches:
                norm_num = self._normalize_number_str(raw_num)
                if len(norm_num) >= 2 and norm_num not in corpus_numbers and raw_num not in corpus_lower:
                    return True, f"unsupported_metric:{raw_num}"

            # 2. Check concrete proper technical acronyms / CamelCase / named tools in this asserted clause
            entity_candidates: Set[str] = set()
            for m in re.findall(
                r"\b(?:[A-Z]{2,}[0-9-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]{2,}-\d+)\b",
                asserted_text,
            ):
                entity_candidates.add(m.lower())

            for match in re.finditer(r"(?<![.?!:\n]\s)(?<!^)\b([A-Z][a-z]{3,})\b", asserted_text):
                word = match.group(1)
                if word.isascii():
                    entity_candidates.add(word.lower())

            for ent in entity_candidates:
                if ent in allowed_generic:
                    continue
                if ent not in corpus_lower:
                    return True, f"unsupported_entity:{ent}"

            # 3. Check explicit factual failure/trouble assertions ("hiện đang gặp khó khăn...", "kết quả cho thấy ... không đạt")
            trouble_match = re.search(
                r"(?:hiện\s+đang\s+gặp\s+khó\s+khăn|kết\s+quả\s+thử\s+nghiệm\s+cho\s+thấy\s+.{3,60}?\s+không\s+đạt)",
                asserted_text.lower(),
            )
            if trouble_match:
                clause_toks = self._question_content_tokens(asserted_text)
                missing_toks = [t for t in clause_toks if len(t) >= 4 and t not in corpus_lower]
                if len(clause_toks) >= 3 and (len(missing_toks) / len(clause_toks)) >= 0.45:
                    return True, "unsupported_factual_claim"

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
            else:
                self._record_drop("dedup:answer_equivalence")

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

        # 3b. Unfilled square-bracket template placeholder copied from prompt ("Nếu [điều kiện biên/quy mô thay đổi]...")
        if re.search(r"\[[^\[\]\n]{2,80}\]", q_text):
            return "rewrite", "unfilled_template_bracket"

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

        # 6. Third-person reading-comprehension framing ("tác giả đã khảo sát...", "sinh viên đã nói rằng...")
        if re.search(r"\b(?:tác\s+giả|sinh\s+viên\s+đã\s+(?:nói|viết|nêu|trình\s+bày))\b", q_lower):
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
        initial_difficulty: Optional[QuestionDifficulty] = None,
    ) -> QuestionDifficulty:
        """
        Determine question difficulty based on actual cognitive demand across question + outline,
        using the model's initial label only as a tie-breaking signal when phrasing is ambiguous:
        - EASY: Direct identification, listing, recounting scope/objectives/features/results/examples already stated in the document.
        - MEDIUM: Explaining rationale ('why'), connecting findings to design choices, or walking through how a mechanism handles a case.
        - HARD: Defending trade-offs, critiquing limits of evidence/generalizability, or reasoning through a counterfactual/failure scenario.
        """
        q_lower = (question_text or "").strip().lower()
        o_lower = (outline_text or "").strip().lower()
        combined = f"{q_lower} {o_lower}"

        # Strip purely illustrative "recount an existing example from the thesis" tail so it doesn't falsely inflate recall -> Medium
        q_core = re.sub(
            r"(?:hãy\s+)?(?:đưa\s+ra|lấy|nêu)\s+một\s+ví\s+dụ\s+(?:cụ\s+thể\s+)?(?:từ|trong)\s+(?:nội\s+dung\s+)?(?:đề\s+tài|đề\s+án|đồ\s+án|báo\s+cáo|tài\s+liệu)[^?.!]*[?.!]?",
            " ",
            q_lower,
        ).strip()

        # 1. Check direct recall / listing / identification FIRST (prevents 'khi có đơn hàng mới... hiển thị trường nào?' or 'liệt kê... khi mất kết nối' from becoming HARD!)
        is_direct_listing_or_recall = bool(
            re.search(
                r"\b(?:liệt\s+kê|kể\s+tên|nêu\s+(?:rõ\s+)?(?:mục\s+tiêu|phạm\s+vi|đối\s+tượng|các\s+bước|danh\s+sách|những\s+chức\s+năng)|"
                r"tóm\s+tắt\s+(?:mục\s+tiêu|nội\s+dung|phạm\s+vi|kết\s+quả)|phạm\s+vi\s+.*?\s+giới\s+hạn|"
                r"bao\s+gồm\s+những\s+(?:nội\s+dung|chức\s+năng|thành\s+phần|bước|gì)|gồm\s+những\s+gì|"
                r"hiển\s+thị\s+những\s+(?:trường|thông\s+tin|nội\s+dung|dữ\s+liệu)\s+nào|những\s+trường\s+thông\s+tin\s+nào|"
                r"tập\s+trung\s+vào\s+bài\s+toán\s+nào|sử\s+dụng\s+những\s+công\s+nghệ|tích\s+hợp\s+các\s+module|"
                r"chỉ\s+ra\s+những\s+hạn\s+chế\s+nào|những\s+hạn\s+chế\s+nào|đề\s+cập\s+đến\s+hướng\s+phát\s+triển|"
                r"đối\s+tượng\s+thụ\s+hưởng|bạn\s+nhận\s+thấy\s+gì\s+về)\b",
                q_core,
            )
        )
        has_deep_reasoning_or_critique = bool(
            re.search(
                r"\b(?:vì\s+sao|tại\s+sao|lý\s+do\s+nào|cơ\s+sở\s+nào|căn\s+cứ\s+nào|thay\s+vì|so\s+sánh|đánh\s+đổi|trade-?off|"
                r"ảnh\s+hưởng\s+(?:nhiều\s+nhất|như\s+thế\s+nào|thế\s+nào)\s+đến\s+(?:thiết\s+kế|kết\s+luận|độ\s+chính\s+xác|độ\s+tin\s+cậy|hiệu\s+suất)|"
                r"nếu\s+.*?(?:tăng|giảm|thay\s+đổi|mở\s+rộng|không\s+hoạt\s+động|gặp\s+sự\s+cố)|giả\s+sử|giả\s+định|"
                r"kết\s+luận\s+nào\s+vẫn\s+cần|cần\s+đo\s+kiểm\s+thêm)\b",
                q_core,
            )
        )
        if is_direct_listing_or_recall and not has_deep_reasoning_or_critique:
            return QuestionDifficulty.EASY

        # 2. Genuine HARD signals: counterfactual reasoning, limits of evidence, trade-offs, failure/exception recovery analysis
        hard_q_patterns = (
            r"\b(?:nếu|giả\s+sử|giả\s+định|giả\s+thiết)\b",
            r"\btrong\s+trường\s+hợp\s+.*?(?:tăng|giảm|thay\s+đổi|quá\s+tải|lỗi|sự\s+cố|không\s+hoạt\s+động|không\s+cho\s+phép|bị\s+hạn\s+chế|mất\s+kết\s+nối)",
            r"\bkhi\s+(?:mở\s+rộng\s+quy\s+mô|quy\s+mô\s+.*?tăng|số\s+lượng\s+.*?tăng|lượng\s+truy\s+cập\s+tăng|biến\s+động\s+bất\s+lợi|có\s+\d+[\d.,]*\s*(?:người\s+dùng|truy\s+cập|yêu\s+cầu))",
            r"kết\s+luận\s+(?:được\s+gì|nào|đến\s+đâu|chắc\s+chắn)",
            r"cần\s+(?:đo|kiểm\s+chứng|khảo\s+sát|thu\s+thập|thử\s+nghiệm|đo\s+kiểm)\s+(?:thêm\s+)?gì",
            r"(?:cần\s+thêm|vẫn\s+cần)\s+(?:phép\s+đo|bằng\s+chứng|dữ\s+liệu|đo\s+kiểm)",
            r"ảnh\s+hưởng\s+(?:như\s+)?thế\s+nào\s+đến\s+(?:kết\s+luận|độ\s+chính\s+xác|độ\s+tin\s+cậy|tính\s+khách\s+quan|khả\s+năng\s+khái\s+quát|tính\s+ổn\s+định)",
            r"\b(?:đánh\s+đổi|trade-?off|điểm\s+nghẽn|rủi\s+ro\s+(?:lớn\s+nhất|nghiêm\s+trọng|tiềm\s+ẩn|kỹ\s+thuật)|rò\s+rỉ\s+dữ\s+liệu|sai\s+lệch\s+chọn\s+mẫu|xung\s+đột\s+dữ\s+liệu|lỗ\s+hổng)\b",
            r"\b(?:xử\s+lý\s+ngoại\s+lệ|tình\s+huống\s+ngoại\s+lệ|edge\s*cases?)\b",
            r"\b(?:xử\s+lý|ứng\s+phó|khắc\s+phục|đảm\s+bảo)\s+.*?\b(?:khi\s+mất\s+kết\s+nối|khi\s+.*?gặp\s+sự\s+cố|khi\s+quá\s+tải)\b",
        )
        if any(re.search(pat, q_core) for pat in hard_q_patterns):
            return QuestionDifficulty.HARD

        # Multi-part critique: asks both cause/mechanism AND failure/limitation/mitigation/trade-off
        has_why_or_how = bool(
            re.search(
                r"\b(?:vì\s+sao|tại\s+sao|làm\s+thế\s+nào|bằng\s+cách\s+nào|cơ\s+sở\s+nào|căn\s+cứ\s+nào|nguyên\s+nhân)\b",
                q_core,
            )
        )
        has_critique_tail = bool(
            re.search(
                r"\b(?:rủi\s+ro|dự\s+phòng|chưa\s+giải\s+quyết\s+triệt\s+để|lộ\s+trình\s+nâng\s+cấp|thất\s+bại|giới\s+hạn\s+của\s+bằng\s+chứng|khả\s+năng\s+mở\s+rộng|chịu\s+tải)\b",
                q_core,
            )
        )
        if has_why_or_how and has_critique_tail:
            return QuestionDifficulty.HARD

        if re.search(r"\b(?:tính\s+ổn\s+định|độ\s+nhạy|khắt\s+khe\s+và\s+khách\s+quan\s+nhất|khả\s+năng\s+mở\s+rộng|chịu\s+tải)\b", q_core) and any(
            k in o_lower for k in ("kịch bản dự phòng", "hạn chế cốt lõi", "lộ trình phát triển", "phòng ngừa", "điểm nghẽn", "đánh đổi")
        ):
            return QuestionDifficulty.HARD

        # 3. MEDIUM signals: rationale, comparison, mechanism walkthrough, applying to a concrete input case
        medium_q_patterns = (
            r"\b(?:vì\s+sao|tại\s+sao|lý\s+do|cơ\s+sở\s+nào|căn\s+cứ\s+nào|thúc\s+đẩy|quyết\s+định\s+chọn|quyết\s+định\s+sử\s+dụng)\b",
            r"\b(?:so\s+sánh|thay\s+vì|khác\s+biệt\s+cốt\s+lõi|ưu\s+nhược\s+điểm)\b",
            r"\b(?:luồng\s+xử\s+lý|vận\s+hành\s+như\s+thế\s+nào|hoạt\s+động\s+như\s+thế\s+nào|tổ\s+chức\s+như\s+thế\s+nào|xử\s+lý\s+.*?\s+như\s+thế\s+nào|áp\s+dụng\s+.*?\s+như\s+thế\s+nào|triển\s+khai\s+.*?\s+như\s+thế\s+nào)\b",
            r"\b(?:tối\s+ưu|cải\s+thiện|khắc\s+phục|tuân\s+thủ|đảm\s+bảo\s+tính|kiểm\s+chứng|điều\s+kiện\s+tiên\s+quyết)\b",
            r"\b(?:ảnh\s+hưởng\s+(?:nhiều\s+nhất|lớn\s+nhất|thế\s+nào|ra\s+sao)\s+đến\s+thiết\s+kế|lấy\s+một\s+(?:trường\s+hợp\s+đầu\s+vào|chức\s+năng|câu\s+trả\s+lời)|giải\s+thích\s+cách)\b",
        )
        if any(re.search(pat, q_core) for pat in medium_q_patterns):
            return QuestionDifficulty.MEDIUM

        # 4. Use initial LLM label + outline depth when phrasing is neutral
        outline_has_tradeoff = any(k in o_lower for k in ("đánh đổi", "giới hạn bằng chứng", "kịch bản dự phòng", "sai lệch"))
        outline_has_mechanism = any(k in combined for k in ("so sánh", "cơ chế", "quy trình", "kiểm chứng", "lý do"))
        if initial_difficulty == QuestionDifficulty.HARD and outline_has_tradeoff:
            return QuestionDifficulty.HARD
        if initial_difficulty == QuestionDifficulty.EASY and not outline_has_tradeoff:
            return QuestionDifficulty.EASY
        if initial_difficulty == QuestionDifficulty.MEDIUM or outline_has_mechanism:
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
                q.question_text,
                q.expected_answer_outline,
                initial_difficulty=q.difficulty,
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

