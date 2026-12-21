"""
Evidence-Based Presentation Evaluation Service for Phase 12.4 (Mode B).

Evaluates a completed Mode B presentation run across 3 pillars:
1. Timing (already computed objectively in timing_metrics; available even while AI runs).
2. Content per slide: cross-checks aligned spoken transcript against slide text AND
   relevant thesis report chunks (via single-batch bge-m3 embedding), attaching exact
   slide_index + audio timestamps (start_ms/end_ms) to every comment. Explicitly notes
   insufficient visual evidence on image-only slides (has_text=False).
3. Holistic presentation quality: evaluates structure, transitions, results explanation,
   and 2-3 actionable improvements using local Ollama Structured Outputs (num_ctx=8192).
"""
import json
import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.presentation_run import PresentationRun
from app.repositories.project_repo import project_repo
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)

IMAGE_ONLY_EVIDENCE_NOTE = (
    "Slide này chỉ chứa hình ảnh/sơ đồ (không có văn bản trích xuất được) nên hệ thống "
    "chưa đủ bằng chứng trực tiếp để kiểm chứng chi tiết nội dung trên hình; nhận xét chỉ "
    "dựa trên lời thuyết trình và tài liệu đồ án liên quan (nếu có)."
)

DISCLAIMER_TEXT = (
    "Báo cáo được tạo tự động bởi AI cục bộ nhằm hỗ trợ luyện tập thuyết trình bảo vệ đồ án; "
    "không thay thế đánh giá chính thức của Hội đồng."
)


def _citation_label(citation: Dict[str, Any]) -> str:
    """DOCX passages have no page number, only the section they belong to."""
    if citation.get("page_number"):
        return f"Trang {citation['page_number']}"
    section = citation.get("section_title")
    return f"Mục {section}" if section else "Tài liệu"


def _require_non_empty_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Trường '{field_name}' phải là chuỗi văn bản hợp lệ.")
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not cleaned:
        raise ValueError(f"Trường '{field_name}' không được để trống.")
    return cleaned


class _LLMSlideCommentSchema(BaseModel):
    slide_index: int
    alignment_status: Literal["aligned", "partial", "off_slide", "limited_evidence"]
    comment: str
    suggestion: str

    @field_validator("slide_index", mode="before")
    @classmethod
    def _validate_slide_index(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("slide_index phải là số nguyên dương.")
        return value

    @field_validator("alignment_status", mode="before")
    @classmethod
    def _normalize_alignment_status(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("comment", "suggestion", mode="before")
    @classmethod
    def _validate_text_fields(cls, value: Any, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class _LLMSlideBatchEvalSchema(BaseModel):
    slides: List[_LLMSlideCommentSchema]


class _LLMHolisticEvalSchema(BaseModel):
    overall_score: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)
    structure_feedback: str
    transition_feedback: str
    results_explanation_feedback: str
    overall_summary: str
    improvements: List[str] = Field(min_length=2, max_length=3)

    @field_validator("overall_score", mode="before")
    @classmethod
    def _validate_overall_score(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("overall_score phải là giá trị số hợp lệ trong thang 0.0–10.0.")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("overall_score phải là số hữu hạn.")
        return score

    @field_validator(
        "structure_feedback",
        "transition_feedback",
        "results_explanation_feedback",
        "overall_summary",
        mode="before",
    )
    @classmethod
    def _validate_holistic_text(cls, value: Any, info) -> str:
        return _require_non_empty_text(value, info.field_name)

    @field_validator("improvements", mode="before")
    @classmethod
    def _validate_improvements(cls, value: Any) -> List[str]:
        if not isinstance(value, list):
            raise ValueError("improvements phải là danh sách chuỗi.")
        cleaned: List[str] = []
        for item in value:
            cleaned.append(_require_non_empty_text(item, "improvements"))
        return cleaned


class PresentationEvaluationService:
    """Grounded Mode B evaluation engine optimized for local CPU 16 GB RAM (Ollama)."""

    BATCH_SIZE: int = 6
    NUM_CTX: int = 8192

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 240.0,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.LLM_MODEL
        self.timeout = timeout_seconds

    def evaluate_presentation(
        self,
        db: Session,
        session_id: int,
        project_id: int,
        run: PresentationRun,
    ) -> Dict[str, Any]:
        """
        Evaluate slide-by-slide content alignment (with slide & audio evidence) and
        holistic presentation quality. Raises on Ollama error so caller preserves saved transcript.
        """
        project = project_repo.get_by_id(db, project_id)
        project_title = project.title if project else "Đồ án tốt nghiệp"

        manifest_by_slide = {
            int(s["slide_index"]): s
            for s in (run.slides_manifest or [])
            if "slide_index" in s
        }
        slide_transcripts = list(run.slide_transcripts or [])
        transcript_by_slide = {
            int(st["slide_index"]): st
            for st in slide_transcripts
            if "slide_index" in st
        }
        timing = dict(run.timing_metrics or {})
        speech_metrics = dict(run.speech_metrics or {})
        total_slides = max(1, int(run.total_slides or len(manifest_by_slide) or 1))

        # 1. Load slide text chunks (from slide document) & thesis report chunks (non-slide active docs)
        slide_text_by_idx = self._load_slide_texts(db, run, manifest_by_slide)
        thesis_chunks = self._load_thesis_report_chunks(db, project_id, run.document_id)

        # 2. Match visited spoken slides against thesis report chunks in 1 single batch embed call
        spoken_indices: List[int] = []
        spoken_texts: List[str] = []
        for idx in range(1, total_slides + 1):
            st = transcript_by_slide.get(idx) or {}
            txt = (st.get("full_text") or "").strip()
            if not st.get("skipped") and len(txt.split()) >= 5:
                spoken_indices.append(idx)
                spoken_texts.append(txt[:600])

        citations_by_slide = self._match_thesis_citations(
            spoken_indices=spoken_indices,
            spoken_texts=spoken_texts,
            thesis_chunks=thesis_chunks,
        )

        # 3. Handle completely silent / empty recording honestly without wasting LLM calls
        total_words = len((run.transcript or "").split())
        if total_words < 5:
            return self._build_silent_evaluation(
                total_slides=total_slides,
                manifest_by_slide=manifest_by_slide,
                transcript_by_slide=transcript_by_slide,
                timing=timing,
            )

        # 4. Build per-slide context payloads for visited spoken slides, and deterministic notes for skipped/silent
        llm_targets: List[Dict[str, Any]] = []
        base_records: Dict[int, Dict[str, Any]] = {}

        for idx in range(1, total_slides + 1):
            m = manifest_by_slide.get(idx) or {}
            st = transcript_by_slide.get(idx) or {}
            has_text = bool(m.get("has_text", False))
            slide_title = m.get("title")
            slide_text = slide_text_by_idx.get(idx, "")
            skipped = bool(st.get("skipped", True))
            spoken = (st.get("full_text") or "").strip()
            word_count = int(st.get("word_count", len(spoken.split()) if spoken else 0))
            visits = st.get("visits") or []

            audio_start_ms, audio_end_ms = self._resolve_primary_audio_anchor(visits)
            cites = citations_by_slide.get(idx, [])

            record: Dict[str, Any] = {
                "slide_index": idx,
                "slide_title": slide_title,
                "has_slide_text": has_text,
                "skipped": skipped,
                "duration_seconds": float(st.get("total_duration_seconds", 0.0)),
                "visit_count": int(st.get("visit_count", len(visits))),
                "word_count": word_count,
                "audio_start_ms": audio_start_ms,
                "audio_end_ms": audio_end_ms,
                "evidence_status": "grounded" if has_text else "image_only_insufficient_visual_evidence",
                "evidence_note": None if has_text else IMAGE_ONLY_EVIDENCE_NOTE,
                "alignment_status": None,
                "comment": "",
                "suggestion": "",
                "thesis_citations": cites,
            }

            if skipped:
                record["evidence_status"] = "skipped"
                record["alignment_status"] = "skipped"
                record["comment"] = f"Slide {idx} đã bị bỏ qua và không được trình bày trong buổi thuyết trình."
                record["suggestion"] = f"Cân nhắc dành thời gian ngắn để điểm qua nội dung chính của Slide {idx} hoặc lược bỏ nếu không cần thiết."
            elif word_count < 5:
                record["evidence_status"] = "no_speech"
                record["alignment_status"] = "no_speech"
                record["comment"] = (
                    f"Không ghi nhận đủ lời giải thích tại Slide {idx} "
                    f"(thời lượng hiển thị {record['duration_seconds']:.0f}s)."
                )
                record["suggestion"] = f"Nêu ít nhất 1–2 ý trọng tâm khi trình chiếu Slide {idx} thay vì lướt qua nhanh."
            else:
                llm_targets.append(
                    {
                        "slide_index": idx,
                        "slide_title": slide_title or "",
                        "has_slide_text": has_text,
                        "slide_text": slide_text[:400],
                        "spoken_text": spoken[:550],
                        "duration_seconds": record["duration_seconds"],
                        "audio_timestamp": self._fmt_ms(audio_start_ms),
                        "thesis_snippets": [
                            f"[{_citation_label(c)} - {c['document_filename']}]: {c['snippet'][:180]}"
                            for c in cites[:2]
                        ],
                    }
                )

            base_records[idx] = record

        # 5. Evaluate visited spoken slides in compact batches of <= 6 via Ollama Structured Outputs
        for start in range(0, len(llm_targets), self.BATCH_SIZE):
            batch = llm_targets[start : start + self.BATCH_SIZE]
            llm_comments = self._call_ollama_slide_batch(project_title, batch)
            by_idx = {int(c["slide_index"]): c for c in llm_comments}

            for target in batch:
                idx = target["slide_index"]
                rec = base_records[idx]
                got = by_idx.get(idx)
                if got is None:
                    raise ValueError(f"Thiếu kết quả đánh giá hợp lệ từ AI cho Slide {idx}.")

                if not rec["has_slide_text"]:
                    # Strictly preserve honest evidence status on image-only slides
                    rec["alignment_status"] = "limited_evidence"
                else:
                    rec["alignment_status"] = got["alignment_status"]
                rec["comment"] = got["comment"]
                rec["suggestion"] = got["suggestion"]

        slide_feedback = [base_records[idx] for idx in range(1, total_slides + 1)]
        for rec in slide_feedback:
            if not rec.get("alignment_status") or not rec.get("comment"):
                raise ValueError(
                    f"Kết quả đánh giá cho Slide {rec['slide_index']} chưa đầy đủ căn cứ."
                )

        # 6. Holistic presentation evaluation (structure, transitions, results explanation, 2-3 improvements)
        holistic = self._call_ollama_holistic(
            project_title=project_title,
            timing=timing,
            speech_metrics=speech_metrics,
            slide_feedback=slide_feedback,
            slide_transcripts=slide_transcripts,
        )

        return {
            "model": self.model,
            "disclaimer": DISCLAIMER_TEXT,
            "holistic": holistic,
            "slide_feedback": slide_feedback,
        }

    # ------------------------------------------------------------------
    # Ollama Structured Output calls
    # ------------------------------------------------------------------

    def _call_ollama_slide_batch(
        self,
        project_title: str,
        batch: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        blocks: List[str] = []
        for item in batch:
            slide_content_desc = (
                item["slide_text"]
                if item["has_slide_text"] and item["slide_text"]
                else "(SLIDE CHỈ CÓ HÌNH ẢNH / SƠ ĐỒ — KHÔNG CÓ VĂN BẢN TRÍCH XUẤT)"
            )
            thesis_block = (
                "\n  Tài liệu đồ án liên quan: " + " | ".join(item["thesis_snippets"])
                if item["thesis_snippets"]
                else ""
            )
            blocks.append(
                f"Slide {item['slide_index']} (mốc audio {item['audio_timestamp']}, thời lượng {item['duration_seconds']:.0f}s, "
                f"tiêu đề: {item['slide_title'] or 'Không rõ'}):\n"
                f"  Văn bản slide: {slide_content_desc}\n"
                f"  Lời sinh viên nói: {item['spoken_text']}"
                f"{thesis_block}"
            )

        system_prompt = (
            "Bạn là giảng viên hội đồng chấm thuyết trình bảo vệ đồ án tốt nghiệp tại Việt Nam.\n"
            "Nhiệm vụ: Đối chiếu lời thuyết trình của sinh viên với văn bản slide và tài liệu đồ án liên quan cho từng slide.\n"
            "Quy tắc bắt buộc:\n"
            "1. Viết 100% tiếng Việt học thuật ngắn gọn, khách quan, mang tính xây dựng (tuyệt đối không dùng chữ Trung/Nhật/Hàn).\n"
            "2. Mỗi slide trả đúng 1 nhận xét (comment, 1–2 câu cụ thể nêu rõ số slide và mốc audio) và 1 gợi ý cải thiện (suggestion, 1 câu).\n"
            "3. Nếu slide ghi 'CHỈ CÓ HÌNH ẢNH / SƠ ĐỒ', BẮT BUỘC đặt alignment_status='limited_evidence' và nêu rõ chưa đủ văn bản slide để kiểm chứng nội dung hình ảnh — tuyệt đối không bịa chi tiết trên hình.\n"
            "4. Các giá trị alignment_status: 'aligned' (bám sát nội dung slide), 'partial' (chỉ đề cập một phần hoặc hơi lướt), 'off_slide' (nói lệch trọng tâm slide), 'limited_evidence' (slide chỉ có hình/thiếu văn bản đối chiếu)."
        )

        user_prompt = (
            f"Đề tài: {project_title}\n"
            f"Hãy đánh giá đúng {len(batch)} slide sau đây:\n\n"
            + "\n\n".join(blocks)
        )

        raw = self._post_ollama_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_LLMSlideBatchEvalSchema.model_json_schema(),
            num_predict=1800,
        )
        parsed = self._parse_json_dict(raw)
        try:
            validated = _LLMSlideBatchEvalSchema.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(
                f"Phản hồi đánh giá từng slide từ AI không đúng cấu trúc: {exc.errors()[0].get('msg', exc)}"
            ) from exc

        expected = sorted(int(item["slide_index"]) for item in batch)
        received = sorted(item.slide_index for item in validated.slides)
        if received != expected:
            raise ValueError(
                f"Kết quả đánh giá từng slide thiếu, thừa hoặc trùng mã slide "
                f"(kỳ vọng {expected}, nhận được {received})."
            )

        return [item.model_dump() for item in validated.slides]

    def _call_ollama_holistic(
        self,
        project_title: str,
        timing: Dict[str, Any],
        speech_metrics: Dict[str, Any],
        slide_feedback: List[Dict[str, Any]],
        slide_transcripts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        total_sec = float(timing.get("total_duration_seconds", 0.0))
        skipped = timing.get("skipped_slides") or []
        revisited = timing.get("revisited_slides") or []
        wpm = speech_metrics.get("speaking_rate_wpm")
        pauses = speech_metrics.get("hesitation_pauses_count")

        digest_lines: List[str] = []
        selected_feedback = self._select_holistic_slides(slide_feedback, max_items=25)
        for sf in selected_feedback:
            idx = sf["slide_index"]
            ts = self._fmt_ms(sf.get("audio_start_ms"))
            st_flag = sf["alignment_status"]
            digest_lines.append(
                f"- Slide {idx} ({sf['duration_seconds']:.0f}s, mốc {ts}, trạng thái={st_flag}): "
                f"{sf['comment'][:180]}"
            )

        delivery_note = (
            f"Tốc độ nói trung bình: {wpm} từ/phút, số khoảng ngập ngừng dài: {pauses}."
            if wpm is not None
            else "Chưa có thống kê tốc độ nói."
        )

        system_prompt = (
            "Bạn là chủ tịch hội đồng chấm bảo vệ đồ án tốt nghiệp đại học tại Việt Nam.\n"
            "Nhiệm vụ: Đánh giá CẤP TOÀN BÀI cho buổi thuyết trình slide của sinh viên dựa trên tóm tắt thời lượng và nhận xét từng slide.\n"
            "Quy tắc bắt buộc:\n"
            "1. Viết 100% tiếng Việt học thuật rõ ràng, công tâm (không dùng chữ Trung/Nhật/Hàn).\n"
            "2. Đánh giá đủ 3 khía cạnh:\n"
            "   - structure_feedback: Bố cục tổng thể & phân bổ thời gian giữa các phần (mở đầu, giải pháp, kết quả, kết luận; nhắc các slide bị bỏ qua nếu có).\n"
            "   - transition_feedback: Mạch chuyển ý giữa các slide (và tác động của các lần quay lại slide cũ nếu có).\n"
            "   - results_explanation_feedback: Cách giải thích phương pháp, số liệu và kết quả đạt được (trung thực nếu sinh viên chưa trình bày rõ kết quả).\n"
            "3. improvements: Đưa ra đúng 2–3 điều cụ thể nhất sinh viên nên cải thiện ngay cho lần bảo vệ thật (nên gắn số slide cụ thể).\n"
            "4. overall_score: Điểm ước tính tham khảo thang 0.0–10.0 phản ánh đúng chất lượng trình bày."
        )

        user_prompt = (
            f"Đề tài: {project_title}\n"
            f"Tổng thời lượng: {total_sec:.0f}s | Tổng slide: {timing.get('total_slides', len(slide_feedback))} "
            f"| Đã trình bày: {timing.get('visited_slides_count', 0)} | Bỏ qua: {skipped or 'Không'} "
            f"| Quay lại: {revisited or 'Không'}\n"
            f"{delivery_note}\n\n"
            f"TÓM TẮT TỪNG SLIDE:\n" + "\n".join(digest_lines)
        )

        raw = self._post_ollama_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_LLMHolisticEvalSchema.model_json_schema(),
            num_predict=1400,
        )
        parsed = self._parse_json_dict(raw)
        try:
            validated = _LLMHolisticEvalSchema.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(
                f"Phản hồi đánh giá tổng thể từ AI không hợp lệ hoặc thiếu điểm: {exc.errors()[0].get('msg', exc)}"
            ) from exc

        data = validated.model_dump()
        data["overall_score"] = round(float(validated.overall_score), 1)
        return data

    def _post_ollama_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Dict[str, Any],
        num_predict: int,
    ) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_ctx": self.NUM_CTX,
                "num_predict": num_predict,
                "repeat_penalty": 1.1,
            },
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str((data.get("message") or {}).get("content") or "")

    # ------------------------------------------------------------------
    # Evidence helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_slide_texts(
        db: Session,
        run: PresentationRun,
        manifest_by_slide: Dict[int, Dict[str, Any]],
    ) -> Dict[int, str]:
        texts: Dict[int, List[str]] = {}
        if run.document_id:
            chunks = (
                db.query(DocumentChunk)
                .filter(
                    DocumentChunk.document_id == run.document_id,
                    DocumentChunk.is_active == True,
                )
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            for ch in chunks:
                if ch.page_number and (ch.text or "").strip():
                    texts.setdefault(ch.page_number, []).append(ch.text.strip())

        out: Dict[int, str] = {}
        for idx, m in manifest_by_slide.items():
            if idx in texts:
                out[idx] = " ".join(texts[idx]).strip()
            else:
                out[idx] = str(m.get("text_preview") or "").strip()
        return out

    @staticmethod
    def _load_thesis_report_chunks(
        db: Session,
        project_id: int,
        slide_document_id: Optional[int],
    ) -> List[Tuple[DocumentChunk, str, List[float]]]:
        """Load active chunks from thesis report documents (distinct from the slide deck itself)."""
        query = (
            db.query(DocumentChunk, Document.original_filename)
            .join(Document, DocumentChunk.document_id == Document.id)
            .filter(
                DocumentChunk.project_id == project_id,
                DocumentChunk.is_active == True,
                Document.is_archived == False,
            )
        )
        if slide_document_id is not None:
            query = query.filter(DocumentChunk.document_id != slide_document_id)

        rows = query.order_by(DocumentChunk.chunk_index.asc()).all()
        results: List[Tuple[DocumentChunk, str, List[float]]] = []
        missing_idx: List[int] = []
        for ch, fname in rows:
            if not (ch.text or "").strip():
                continue
            emb = getattr(ch, "embedding", None)
            if emb is not None and len(emb) > 0:
                results.append((ch, fname, [float(x) for x in emb]))
            else:
                missing_idx.append(len(results))
                results.append((ch, fname, []))

        if missing_idx:
            vecs = embedding_service.embed_batch(
                [results[i][0].text or "" for i in missing_idx]
            )
            for i, vec in zip(missing_idx, vecs):
                ch, fname, _ = results[i]
                results[i] = (ch, fname, vec)

        return results

    def _match_thesis_citations(
        self,
        spoken_indices: List[int],
        spoken_texts: List[str],
        thesis_chunks: List[Tuple[DocumentChunk, str, List[float]]],
    ) -> Dict[int, List[Dict[str, Any]]]:
        if not spoken_indices or not thesis_chunks:
            return {}
        try:
            spoken_vecs = embedding_service.embed_batch(spoken_texts)
        except Exception as exc:
            logger.warning("Could not embed spoken slide texts for thesis matching: %s", exc)
            return {}

        citations: Dict[int, List[Dict[str, Any]]] = {}
        for idx, s_vec in zip(spoken_indices, spoken_vecs):
            scored: List[Tuple[float, DocumentChunk, str]] = []
            for ch, fname, c_vec in thesis_chunks:
                sim = self._cosine(s_vec, c_vec)
                if sim >= settings.RAG_MIN_SIMILARITY:
                    scored.append((sim, ch, fname))
            scored.sort(key=lambda x: x[0], reverse=True)
            top: List[Dict[str, Any]] = []
            for sim, ch, fname in scored[:2]:
                snippet = re.sub(r"\s+", " ", ch.text or "").strip()[:220]
                top.append(
                    {
                        "chunk_id": ch.id,
                        "document_filename": fname,
                        "page_number": ch.page_number,
                        "section_title": ch.section_title,
                        "snippet": snippet,
                        "similarity": round(sim, 3),
                    }
                )
            citations[idx] = top
        return citations

    @staticmethod
    def _resolve_primary_audio_anchor(
        visits: List[Dict[str, Any]],
    ) -> Tuple[Optional[int], Optional[int]]:
        if not visits:
            return None, None
        first = visits[0]
        segs = first.get("segments") or []
        if segs:
            s_ms = int(round(float(segs[0].get("start", 0.0)) * 1000))
            e_ms = int(round(float(segs[-1].get("end", 0.0)) * 1000))
            return s_ms, max(s_ms, e_ms)
        return int(first.get("start_ms", 0)), int(first.get("end_ms", 0))

    @staticmethod
    def _build_silent_evaluation(
        total_slides: int,
        manifest_by_slide: Dict[int, Dict[str, Any]],
        transcript_by_slide: Dict[int, Dict[str, Any]],
        timing: Dict[str, Any],
    ) -> Dict[str, Any]:
        slide_feedback: List[Dict[str, Any]] = []
        for idx in range(1, total_slides + 1):
            m = manifest_by_slide.get(idx) or {}
            st = transcript_by_slide.get(idx) or {}
            has_text = bool(m.get("has_text", False))
            skipped = bool(st.get("skipped", True))
            visits = st.get("visits") or []
            start_ms, end_ms = PresentationEvaluationService._resolve_primary_audio_anchor(visits)
            slide_feedback.append(
                {
                    "slide_index": idx,
                    "slide_title": m.get("title"),
                    "has_slide_text": has_text,
                    "skipped": skipped,
                    "duration_seconds": float(st.get("total_duration_seconds", 0.0)),
                    "visit_count": int(st.get("visit_count", len(visits))),
                    "word_count": 0,
                    "audio_start_ms": start_ms,
                    "audio_end_ms": end_ms,
                    "evidence_status": "skipped" if skipped else "no_speech",
                    "evidence_note": None if has_text else IMAGE_ONLY_EVIDENCE_NOTE,
                    "alignment_status": "skipped" if skipped else "no_speech",
                    "comment": (
                        f"Slide {idx} không được trình chiếu."
                        if skipped
                        else f"Không phát hiện lời nói rõ ràng trong bản thu tại Slide {idx}."
                    ),
                    "suggestion": "Kiểm tra lại micro và thuyết trình rõ ràng nội dung chính của slide.",
                    "thesis_citations": [],
                }
            )
        return {
            "model": "none_silent_audio",
            "disclaimer": DISCLAIMER_TEXT,
            "holistic": {
                "overall_score": 0.0,
                "structure_feedback": "Chưa ghi nhận lời thuyết trình rõ ràng trong bản thu để đánh giá bố cục trình bày.",
                "transition_feedback": "Không có đủ dữ liệu lời nói để đánh giá mạch chuyển ý giữa các slide.",
                "results_explanation_feedback": "Chưa có phần giải trình kết quả bằng giọng nói trong bản ghi âm.",
                "overall_summary": "Bản ghi âm không có lời nói rõ ràng hoặc quá ngắn; vui lòng kiểm tra micro và thu lại.",
                "improvements": [
                    "Kiểm tra micro trước khi bắt đầu để đảm bảo thu được giọng nói rõ ràng.",
                    "Trình bày tối thiểu 1–2 ý cốt lõi cho mỗi slide trước khi chuyển sang slide tiếp theo.",
                ],
            },
            "slide_feedback": slide_feedback,
        }

    @staticmethod
    def _select_holistic_slides(
        slide_feedback: Sequence[Dict[str, Any]],
        max_items: int = 25,
    ) -> List[Dict[str, Any]]:
        """
        Keep all slides when <= max_items; otherwise sample max_items evenly spaced
        slides including both the first and last slide so experiments & conclusions
        at the end of long decks are represented in holistic evaluation.
        """
        total = len(slide_feedback)
        if total <= max_items or max_items <= 1:
            return list(slide_feedback[:max_items])
        last = total - 1
        step_count = max_items - 1
        return [slide_feedback[round(i * last / step_count)] for i in range(max_items)]

    @staticmethod
    def _parse_json_dict(raw: str) -> Dict[str, Any]:
        text = (raw or "").strip()
        if not text:
            raise ValueError("Mô hình AI trả về phản hồi rỗng.")
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
        raise ValueError("Phản hồi từ mô hình AI không phải đối tượng JSON hợp lệ (có thể bị cắt dở).")

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", text or "").strip()

    @staticmethod
    def _fmt_ms(ms: Optional[int]) -> str:
        if ms is None:
            return "0:00"
        sec = max(0, int(round(ms / 1000)))
        return f"{sec // 60}:{sec % 60:02d}"

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)


presentation_evaluation_service = PresentationEvaluationService()

