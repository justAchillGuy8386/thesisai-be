import logging
import re
import time
from typing import Any, Dict, List, Optional, Set
import httpx
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.answer import Answer
from app.models.question import Question
from app.models.evaluation import AnswerEvaluation
from app.repositories.answer_repo import answer_repo
from app.repositories.question_repo import question_repo
from app.repositories.session_repo import session_repo
from app.repositories.project_repo import project_repo
from app.repositories.chunk_repo import chunk_repo
from app.services.embedding_service import EmbeddingUnavailableError
from app.services.rag_retriever import rag_retriever
from app.repositories.evaluation_repo import evaluation_repo
from app.services.answer_rubric import (
    FINDINGS_JSON_SCHEMA,
    RUBRIC_VERSION,
    RubricFindings,
    build_system_prompt,
    build_user_prompt,
    score_findings,
    split_outline,
)

logger = logging.getLogger(__name__)


class EvaluationUnavailableError(RuntimeError):
    """The LLM could not grade this answer. The message is shown to the student."""


class EvaluationService:
    """
    Dịch vụ chấm điểm và phản hồi đa chiều (Multi-dimensional Rubric Evaluation Engine):
    - Đánh giá Nội dung học thuật (Content Score - 80% trọng số) qua mô hình LLM cục bộ (settings.LLM_MODEL).
    - Đánh giá Phong thái trình bày (Delivery Score - 20% trọng số) từ các chỉ số âm thanh thực tế (WPM, quãng ngập ngừng).
    - Cung cấp nhận xét mang tính xây dựng: Điểm mạnh, Thiếu sót, Hướng khắc phục, và Câu trả lời mẫu chuẩn.
    - Khi LLM không chấm được thì báo lỗi (EvaluationUnavailableError), không bao giờ tạo điểm thay thế.
    """

    NUM_CTX = 8192
    MAX_ATTEMPTS = 2
    # Passages retrieved by what the student said, besides those tied to the question
    SPOKEN_EVIDENCE = 2

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 180.0,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.LLM_MODEL
        self.timeout = timeout_seconds

    def evaluate_answer(
        self,
        db: Session,
        answer_id: int,
    ) -> AnswerEvaluation:
        """
        Thực thi quy trình đánh giá toàn diện cho câu trả lời của sinh viên.
        """
        start_time = time.time()
        logger.info(f"Bắt đầu quy trình đánh giá LLM Rubric cho Answer #{answer_id}...")

        answer = answer_repo.get_by_id(db, answer_id)
        if not answer:
            raise ValueError(f"Không tìm thấy câu trả lời #{answer_id}")

        question = question_repo.get_by_id(db, answer.question_id)
        if not question:
            raise ValueError(f"Không tìm thấy câu hỏi #{answer.question_id}")

        session_obj = session_repo.get_by_id(db, question.session_id)
        project = project_repo.get_by_id(db, session_obj.project_id) if session_obj else None

        transcript = (answer.transcript or "").strip()
        speech_metrics = (answer.error_fields or {}).get("speech_metrics", {})

        # 1. Tính toán Delivery Score (Phong thái - 20% trọng số)
        delivery_score, delivery_rubric = self._calculate_delivery_score(speech_metrics)

        # 2. Xử lý trường hợp không có nội dung phát biểu
        if not transcript or len(transcript.split()) < 3:
            logger.warning(f"Answer #{answer_id} không có nội dung phát biểu hợp lệ (transcript rỗng).")
            evaluation = evaluation_repo.create_or_update(
                db=db,
                answer_id=answer.id,
                overall_score=0.0,
                content_score=0.0,
                delivery_score=None,
                criterion_scores_json={
                    "technical_accuracy": 0.0,
                    "completeness": 0.0,
                    "reasoning_defense": 0.0,
                    "speech_pace": None,
                    "fluency": None,
                },
                feedback_json={
                    "strengths": [],
                    "weaknesses": ["Không phát hiện thấy phát biểu hoặc câu trả lời quá ngắn trong bản ghi âm."],
                    "suggestions": ["Hãy đảm bảo micro hoạt động tốt và trả lời rõ ràng, tự tin trước câu hỏi."],
                    "model_answer": question.expected_answer_outline,
                },
                evidence_json={"cited_chunk_ids": question.source_chunk_ids, "matched_keywords": []},
                model_metadata_json={
                    "model": self.model,
                    "evaluation_latency_seconds": round(time.time() - start_time, 2),
                    "disclaimer": "Đánh giá được tạo tự động bởi AI nhằm mục đích rèn luyện phản xạ bảo vệ đồ án tốt nghiệp.",
                },
            )
            return evaluation

        # 3. Thu thập tài liệu căn cứ (Provenance Chunks)
        source_chunks_text = []
        if question.source_chunk_ids:
            for cid in question.source_chunk_ids:
                chk = chunk_repo.get_by_id(db, cid)
                if chk and chk.text:
                    source_chunks_text.append(f"[{chk.location_label}]: {chk.text[:800]}")

        source_chunks_text.extend(
            self._retrieve_spoken_evidence(
                db,
                project_id=project.id if project else None,
                transcript=transcript,
                exclude_ids=set(question.source_chunk_ids or []),
            )
        )

        # 4. Gọi LLM để đánh giá Content Score (80% trọng số)
        llm_result = self._evaluate_with_llm(
            question=question,
            transcript=transcript,
            source_chunks=source_chunks_text,
            project_title=project.title if project else "Đồ án tốt nghiệp",
            project_topic=project.topic if project and project.topic else "Khoa học & Đào tạo Đại học",
        )

        # 5. Tổng hợp điểm số Rubric
        tech_score = llm_result["technical_accuracy"]
        comp_score = llm_result["completeness"]
        reason_score = llm_result["reasoning_defense"]

        # Content score = 40% accuracy + 35% completeness + 25% reasoning
        content_score = round(tech_score * 0.40 + comp_score * 0.35 + reason_score * 0.25, 1)

        # Overall score = 80% content + 20% delivery; content alone when delivery was not measured
        if delivery_score is None:
            overall_score = content_score
        else:
            overall_score = round(content_score * 0.80 + delivery_score * 0.20, 1)

        criterion_scores = {
            "technical_accuracy": tech_score,
            "completeness": comp_score,
            "reasoning_defense": reason_score,
            "speech_pace": delivery_rubric["speech_pace"],
            "fluency": delivery_rubric["fluency"],
        }

        feedback = {
            "strengths": llm_result["strengths"],
            "weaknesses": llm_result["weaknesses"],
            "suggestions": llm_result["suggestions"],
            "model_answer": llm_result["model_answer"] or question.expected_answer_outline,
        }

        evidence = {
            "cited_chunk_ids": question.source_chunk_ids,
            "matched_keywords": self._extract_matching_keywords(transcript, question.expected_answer_outline),
            "points": llm_result["points"],
            "errors": llm_result["errors"],
        }

        latency = round(time.time() - start_time, 2)
        model_metadata = {
            "model": self.model,
            "evaluation_latency_seconds": latency,
            "is_fallback": False,
            "rubric_version": RUBRIC_VERSION,
            "disclaimer": "Đánh giá được tạo tự động bởi AI nhằm mục đích rèn luyện phản xạ bảo vệ đồ án tốt nghiệp, không thay thế nhận xét trực tiếp của Hội đồng Chuyên môn.",
        }

        # 6. Lưu vào cơ sở dữ liệu
        evaluation = evaluation_repo.create_or_update(
            db=db,
            answer_id=answer.id,
            overall_score=overall_score,
            content_score=content_score,
            delivery_score=delivery_score,
            criterion_scores_json=criterion_scores,
            feedback_json=feedback,
            evidence_json=evidence,
            model_metadata_json=model_metadata,
        )

        logger.info(
            f"Đã hoàn thành đánh giá Answer #{answer_id} trong {latency}s: "
            f"Overall={overall_score}/10 (Content={content_score}, Delivery={delivery_score})"
        )
        return evaluation

    def _retrieve_spoken_evidence(
        self,
        db: Session,
        project_id: Optional[int],
        transcript: str,
        exclude_ids: Set[int],
    ) -> List[str]:
        """
        Passages of the thesis closest to what the student said, so a correct detail from another
        part of the thesis is not mistaken for an error. Scoring continues without them.
        """
        if project_id is None:
            return []
        try:
            found = rag_retriever.retrieve(
                db,
                project_id=project_id,
                query=transcript[:1500],
                top_k=self.SPOKEN_EVIDENCE + len(exclude_ids),
            )
        except EmbeddingUnavailableError as e:
            logger.warning("Không tìm được bằng chứng theo lời sinh viên: %s", e)
            return []
        extra = [c for c in found if c.chunk_id not in exclude_ids][: self.SPOKEN_EVIDENCE]
        return [f"{c.format_citation()}: {c.text[:500]}" for c in extra]

    def _calculate_delivery_score(
        self, speech_metrics: Dict[str, Any]
    ) -> tuple[Optional[float], Dict[str, Optional[float]]]:
        """
        Tính điểm phong thái trình bày (Delivery Score) từ các chỉ số đo lường vật lý.
        Trả về None khi không đo được, kể cả bản ghi cũ còn lưu số mặc định kèm "error".
        """
        wpm = speech_metrics.get("speaking_rate_wpm")
        fluency_base = speech_metrics.get("fluency_score")
        if speech_metrics.get("error") or not wpm or fluency_base is None:
            return None, {"speech_pace": None, "fluency": None}

        # Đánh giá tốc độ nói (chuẩn thuyết trình bảo vệ đồ án là 120-160 WPM)
        if 120 <= wpm <= 160:
            pace_score = 9.5
        elif 100 <= wpm < 120 or 160 < wpm <= 180:
            pace_score = 8.0
        elif 80 <= wpm < 100 or 180 < wpm <= 210:
            pace_score = 6.5
        else:
            pace_score = 5.0

        fluency_score = max(1.0, min(10.0, float(fluency_base)))
        delivery_score = round(pace_score * 0.5 + fluency_score * 0.5, 1)

        return delivery_score, {"speech_pace": pace_score, "fluency": fluency_score}

    def _evaluate_with_llm(
        self,
        question: Question,
        transcript: str,
        source_chunks: List[str],
        project_title: str,
        project_topic: str = "Khoa học & Đào tạo Đại học",
    ) -> Dict[str, Any]:
        """
        Nhờ LLM đối chiếu câu trả lời với từng ý đáp án, rồi tính điểm bằng mã (answer_rubric).
        Ném EvaluationUnavailableError nếu LLM không phản hồi hoặc trả kết quả không hợp lệ.
        """
        points = split_outline(question.expected_answer_outline)
        if not points:
            raise EvaluationUnavailableError("Câu hỏi này chưa có đáp án mong đợi nên không thể chấm điểm.")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": build_system_prompt(project_topic)},
                {
                    "role": "user",
                    "content": build_user_prompt(
                        project_title=project_title,
                        question_text=question.question_text,
                        points=points,
                        source_chunks=source_chunks,
                        transcript=transcript,
                    ),
                },
            ],
            "format": FINDINGS_JSON_SCHEMA,
            "stream": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {"temperature": 0.1, "num_ctx": self.NUM_CTX, "num_predict": 1600},
        }

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    resp.raise_for_status()
                    raw_text = resp.json()["message"]["content"]
            except httpx.HTTPError as e:
                logger.error("Ollama không phản hồi khi chấm điểm: %s", e)
                raise EvaluationUnavailableError(
                    "Mô hình AI chấm điểm không phản hồi. Bản ghi lời đã được lưu, bạn có thể thử lại sau."
                ) from e
            except (KeyError, TypeError, ValueError) as e:
                logger.warning("Phản hồi Ollama không đúng cấu trúc (lần %d): %s", attempt, e)
                continue

            try:
                findings = RubricFindings.model_validate_json(raw_text)
            except ValidationError as e:
                logger.warning("LLM trả nhận định không hợp lệ (lần %d): %s", attempt, e)
                continue
            return score_findings(findings, points, transcript, question.question_text)

        raise EvaluationUnavailableError(
            "Mô hình AI trả về kết quả chấm không hợp lệ. Bản ghi lời đã được lưu, bạn có thể thử lại."
        )

    def _extract_matching_keywords(self, transcript: str, outline: str) -> List[str]:
        """Trích xuất các từ khóa học thuật/kỹ thuật chung giữa câu trả lời và đề cương."""
        stopwords = {
            "và", "là", "của", "trong", "để", "với", "các", "những", "cho", "về",
            "được", "có", "này", "đó", "một", "theo", "khi", "như", "em", "thầy",
            "cô", "xin", "dạ", "ạ", "thì", "mà", "sẽ", "tại", "từ", "ra", "vào"
        }
        words_tr = set(re.findall(r"\b[a-zA-ZÀ-ỹ0-9_]{3,}\b", transcript.lower()))
        words_out = set(re.findall(r"\b[a-zA-ZÀ-ỹ0-9_]{3,}\b", outline.lower()))

        matched = [w for w in (words_tr & words_out) if w not in stopwords]
        return sorted(matched)[:8]


evaluation_service = EvaluationService()

