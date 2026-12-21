import os
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document_chunk import DocumentChunk
from app.models.project import ThesisProject
from app.models.session import PracticeSession
from app.repositories.chunk_repo import chunk_repo
from app.repositories.session_repo import session_repo
from app.schemas.report import (
    CitedSourceItem,
    ProgressCurvePoint,
    ProjectProgressCurveResponse,
    ReportQuestionItem,
    SessionReportResponse,
)


class SessionReportService:
    """
    Service tổng hợp Báo cáo Đánh giá Phiên luyện tập (Phase 10)
    và Đường cong Tiến bộ qua nhiều phiên (Learning Progress Curve).
    """

    def build_session_report(
        self,
        db: Session,
        session_obj: PracticeSession,
        project: ThesisProject,
    ) -> SessionReportResponse:
        sorted_questions = sorted(session_obj.questions, key=lambda q: q.order_index)
        session_num = session_repo.get_session_number(db, session_obj.project_id, session_obj.id)

        # 1. Collect all referenced chunk IDs across questions & evaluations in a single pass
        all_chunk_ids: List[int] = []
        for q in sorted_questions:
            if q.source_chunk_ids:
                all_chunk_ids.extend(q.source_chunk_ids)
            if q.answer and q.answer.evaluation and isinstance(q.answer.evaluation.evidence_json, dict):
                ev_cids = q.answer.evaluation.evidence_json.get("cited_chunk_ids") or []
                all_chunk_ids.extend(ev_cids)

        # Batch fetch chunks + document filenames (zero N+1 queries)
        chunk_map: Dict[int, DocumentChunk] = {}
        if all_chunk_ids:
            chunks = chunk_repo.get_by_ids_with_document(db, all_chunk_ids)
            chunk_map = {c.id: c for c in chunks}

        # 2. Build per-question items and aggregate metrics
        report_questions: List[ReportQuestionItem] = []
        overall_scores: List[float] = []
        content_scores: List[float] = []
        delivery_scores: List[float] = []
        failed_orders: List[int] = []
        pending_orders: List[int] = []

        answered_count = 0
        completed_count = 0
        failed_count = 0
        pending_count = 0
        unanswered_count = 0
        total_duration_seconds = 0.0
        active_audio_count = 0

        for q in sorted_questions:
            ans = q.answer
            ev = ans.evaluation if ans is not None else None

            # Resolve provenance citations (preserve order, deduplicate)
            ordered_cids: List[int] = []
            seen_cids = set()
            raw_cids = list(q.source_chunk_ids or [])
            if ev and isinstance(ev.evidence_json, dict):
                raw_cids.extend(ev.evidence_json.get("cited_chunk_ids") or [])
            for cid in raw_cids:
                if isinstance(cid, int) and cid not in seen_cids:
                    seen_cids.add(cid)
                    ordered_cids.append(cid)

            cited_sources: List[CitedSourceItem] = []
            for cid in ordered_cids:
                chk = chunk_map.get(cid)
                if chk is not None:
                    doc_name = chk.document.original_filename if chk.document is not None else None
                    raw_text = (chk.text or "").strip().replace("\n", " ")
                    excerpt = raw_text[:280] + ("..." if len(raw_text) > 280 else "")
                    cited_sources.append(
                        CitedSourceItem(
                            chunk_id=chk.id,
                            document_id=chk.document_id,
                            document_filename=doc_name,
                            page_number=chk.page_number,
                            section_title=chk.section_title,
                            excerpt=excerpt,
                        )
                    )

            if ans is None:
                unanswered_count += 1
                report_questions.append(
                    ReportQuestionItem(
                        question_id=q.id,
                        order_index=q.order_index,
                        question_text=q.question_text,
                        difficulty=q.difficulty,
                        topic_competency=q.topic_competency,
                        expected_answer_outline=q.expected_answer_outline,
                        recommended_seconds=q.recommended_seconds,
                        processing_status="unanswered",
                        audio_status="none",
                        cited_sources=cited_sources,
                    )
                )
                continue

            answered_count += 1
            st = ans.processing_status or "queued"
            if st == "completed":
                completed_count += 1
            elif st == "failed":
                failed_count += 1
                failed_orders.append(q.order_index)
            else:
                pending_count += 1
                pending_orders.append(q.order_index)

            if ans.duration_seconds:
                total_duration_seconds += float(ans.duration_seconds)

            audio_url = None
            audio_status = ans.audio_status or "purged"
            if audio_status == "active" and ans.audio_path and os.path.exists(ans.audio_path):
                audio_url = f"{settings.API_V1_STR}/answers/{ans.id}/audio"
                active_audio_count += 1
            elif audio_status == "active":
                # File missing on disk even though marked active -> reflect honestly
                audio_status = "expired"

            speech_metrics = {}
            error_message = None
            if isinstance(ans.error_fields, dict):
                speech_metrics = ans.error_fields.get("speech_metrics") or {}
                if st == "failed":
                    error_message = ans.error_fields.get("error")

            overall_val = None
            content_val = None
            delivery_val = None
            criterion_scores = {}
            feedback = {}
            model_metadata = {}

            if ev is not None and ev.is_placeholder:
                model_metadata = ev.model_metadata_json
            elif ev is not None and st == "completed":
                overall_val = round(float(ev.overall_score), 1)
                content_val = round(float(ev.content_score), 1)
                overall_scores.append(overall_val)
                content_scores.append(content_val)
                if ev.delivery_score is not None:
                    delivery_val = round(float(ev.delivery_score), 1)
                    delivery_scores.append(delivery_val)
                criterion_scores = ev.criterion_scores_json or {}
                feedback = ev.feedback_json or {}
                model_metadata = ev.model_metadata_json or {}

            report_questions.append(
                ReportQuestionItem(
                    question_id=q.id,
                    order_index=q.order_index,
                    question_text=q.question_text,
                    difficulty=q.difficulty,
                    topic_competency=q.topic_competency,
                    expected_answer_outline=q.expected_answer_outline,
                    recommended_seconds=q.recommended_seconds,
                    answer_id=ans.id,
                    processing_status=st,
                    audio_status=audio_status,
                    audio_url=audio_url,
                    duration_seconds=round(float(ans.duration_seconds), 1)
                    if ans.duration_seconds is not None
                    else None,
                    transcript=ans.transcript,
                    speech_metrics=speech_metrics,
                    error_message=error_message,
                    overall_score=overall_val,
                    content_score=content_val,
                    delivery_score=delivery_val,
                    criterion_scores=criterion_scores,
                    feedback=feedback,
                    model_metadata=model_metadata,
                    cited_sources=cited_sources,
                )
            )

        total_questions = len(sorted_questions)
        completion_rate_pct = (
            round((completed_count / total_questions) * 100.0, 1)
            if total_questions > 0
            else 0.0
        )

        avg_overall = (
            round(sum(overall_scores) / len(overall_scores), 1)
            if overall_scores
            else None
        )
        avg_content = (
            round(sum(content_scores) / len(content_scores), 1)
            if content_scores
            else None
        )
        avg_delivery = (
            round(sum(delivery_scores) / len(delivery_scores), 1)
            if delivery_scores
            else None
        )

        readiness_level, readiness_label, readiness_summary = self._assess_readiness(
            avg_overall=avg_overall,
            avg_content=avg_content,
            avg_delivery=avg_delivery,
            completed_count=completed_count,
            total_questions=total_questions,
            failed_count=failed_count,
            pending_count=pending_count,
        )

        return SessionReportResponse(
            session_id=session_obj.id,
            session_number=session_num,
            project_id=project.id,
            project_title=project.title,
            project_topic=project.topic,
            student_name=project.student.name if project.student else None,
            student_email=project.student.email if project.student else None,
            mode=session_obj.mode,
            status=session_obj.status,
            knowledge_profile_version=session_obj.knowledge_profile_version,
            started_at=session_obj.started_at,
            ended_at=session_obj.ended_at,
            lecturer_note=getattr(session_obj, "lecturer_note", None),
            lecturer_note_updated_at=getattr(session_obj, "lecturer_note_updated_at", None),
            total_questions=total_questions,
            answered_count=answered_count,
            completed_count=completed_count,
            failed_count=failed_count,
            pending_count=pending_count,
            unanswered_count=unanswered_count,
            completion_rate_pct=completion_rate_pct,
            total_duration_seconds=round(total_duration_seconds, 1),
            active_audio_count=active_audio_count,
            avg_overall_score=avg_overall,
            avg_content_score=avg_content,
            avg_delivery_score=avg_delivery,
            readiness_level=readiness_level,
            readiness_label=readiness_label,
            readiness_summary=readiness_summary,
            has_failed_questions=(failed_count > 0),
            failed_question_orders=failed_orders,
            pending_question_orders=pending_orders,
            questions=report_questions,
        )

    def _assess_readiness(
        self,
        avg_overall: Optional[float],
        avg_content: Optional[float],
        avg_delivery: Optional[float],
        completed_count: int,
        total_questions: int,
        failed_count: int,
        pending_count: int,
    ) -> Tuple[str, str, str]:
        """Derive a truthful, constructive defense readiness summary from session scores."""
        if completed_count == 0 or avg_overall is None:
            if pending_count > 0:
                return (
                    "incomplete",
                    "Đang xử lý kết quả",
                    f"Còn {pending_count} câu trả lời đang được hệ thống gỡ băng và chấm điểm ngầm.",
                )
            return (
                "incomplete",
                "Chưa đủ dữ liệu đánh giá",
                "Phiên luyện tập chưa có câu trả lời nào hoàn tất chấm điểm để ước tính mức độ sẵn sàng.",
            )

        ratio = (completed_count / total_questions) if total_questions > 0 else 0.0
        extra_note = ""
        if failed_count > 0:
            extra_note = f" Lưu ý: có {failed_count} câu xử lý lỗi chưa được tính vào điểm trung bình."
        elif ratio < 0.5:
            extra_note = f" Mới hoàn thành {completed_count}/{total_questions} câu — nên luyện thêm các câu còn lại để đánh giá toàn diện hơn."

        if avg_overall >= 8.0 and ratio >= 0.7:
            return (
                "ready",
                "Sẵn sàng bảo vệ",
                f"Phong độ ổn định với điểm trung bình ước tính {avg_overall:.1f}/10 (Nội dung {avg_content:.1f}, Phong thái {avg_delivery or 0:.1f}). Bạn nắm chắc trọng tâm đề tài và lập luận tốt.{extra_note}",
            )
        if avg_overall >= 6.5:
            return (
                "needs_practice",
                "Khá tốt — Cần rèn thêm",
                f"Điểm trung bình ước tính đạt {avg_overall:.1f}/10. Bạn đã nắm được ý chính, nên xem lại các trích dẫn tài liệu và bổ sung lập luận phản biện ở những câu điểm thấp hơn.{extra_note}",
            )
        return (
            "not_ready",
            "Cần ôn tập trọng tâm",
            f"Điểm trung bình ước tính hiện ở mức {avg_overall:.1f}/10. Nên ôn kỹ lại các mục trích dẫn từ tài liệu đồ án và luyện trả lời trực diện vào câu hỏi trước buổi bảo vệ thật.{extra_note}",
        )

    def build_project_progress_curve(
        self,
        db: Session,
        project: ThesisProject,
    ) -> ProjectProgressCurveResponse:
        """Compile chronological score trajectory across all sessions of a project."""
        sessions = session_repo.list_by_project_id_with_evaluations(db, project.id)
        points: List[ProgressCurvePoint] = []
        evaluated_scores: List[float] = []

        for idx, s in enumerate(sessions, start=1):
            total_q = len(s.questions)
            completed_q = 0
            failed_q = 0
            overalls: List[float] = []
            contents: List[float] = []
            deliveries: List[float] = []

            for q in s.questions:
                ans = q.answer
                if ans is None:
                    continue
                if ans.processing_status == "failed":
                    failed_q += 1
                elif ans.processing_status == "completed" and ans.evaluation is not None:
                    completed_q += 1
                    if ans.evaluation.is_placeholder:
                        continue
                    overalls.append(float(ans.evaluation.overall_score))
                    contents.append(float(ans.evaluation.content_score))
                    if ans.evaluation.delivery_score is not None:
                        deliveries.append(float(ans.evaluation.delivery_score))

            avg_o = round(sum(overalls) / len(overalls), 1) if overalls else None
            avg_c = round(sum(contents) / len(contents), 1) if contents else None
            avg_d = round(sum(deliveries) / len(deliveries), 1) if deliveries else None

            if avg_o is not None:
                evaluated_scores.append(avg_o)

            points.append(
                ProgressCurvePoint(
                    session_id=s.id,
                    session_number=idx,
                    status=s.status,
                    mode=s.mode,
                    started_at=s.started_at,
                    ended_at=s.ended_at,
                    total_questions=total_q,
                    completed_questions=completed_q,
                    failed_questions=failed_q,
                    avg_overall_score=avg_o,
                    avg_content_score=avg_c,
                    avg_delivery_score=avg_d,
                )
            )

        best_score = max(evaluated_scores) if evaluated_scores else None
        latest_score = evaluated_scores[-1] if evaluated_scores else None
        score_delta = (
            round(evaluated_scores[-1] - evaluated_scores[-2], 1)
            if len(evaluated_scores) >= 2
            else None
        )

        return ProjectProgressCurveResponse(
            project_id=project.id,
            project_title=project.title,
            total_sessions=len(sessions),
            evaluated_sessions=len(evaluated_scores),
            best_score=best_score,
            latest_score=latest_score,
            score_delta=score_delta,
            points=points,
        )


session_report_service = SessionReportService()

