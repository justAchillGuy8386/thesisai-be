"""
Pure-Python slide presentation timing analytics for Mode B (Full Slide Presentation).

Converts raw slide-change event logs [(slide_index, elapsed_ms), ...] and total audio
duration into:
- Ordered chronological slide visits (preserving every revisit separately)
- Aggregated per-slide durations, visit counts, revisit counts, and skipped flags
- Session-level summary metrics (total duration, visited/skipped/revisited slides)
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple


def compute_slide_timing(
    events: Sequence[Dict[str, Any]],
    total_slides: int,
    total_duration_ms: int,
) -> Dict[str, Any]:
    """
    Compute exact per-visit intervals and per-slide aggregated timing metrics.

    Example:
      events = [{slide_index: 1, elapsed_ms: 0}, {slide_index: 2, elapsed_ms: 20000},
                {slide_index: 1, elapsed_ms: 50000}]
      total_duration_ms = 60000
      -> visits: 3 visits (slide 1: 0-20s, slide 2: 20-50s, slide 1: 50-60s)
      -> per_slide: slide 1 = 30.0s (2 visits, 1 revisit), slide 2 = 30.0s (1 visit, 0 revisits)
    """
    safe_total_slides = max(1, int(total_slides or 1))
    max_event_ms = max(
        (int(ev.get("elapsed_ms", 0) or 0) for ev in events),
        default=0,
    )
    effective_total_ms = max(int(total_duration_ms or 0), max_event_ms, 0)

    # Normalize & validate slide_change events, preserving chronological order
    normalized: List[Dict[str, int]] = []
    for raw in events:
        event_type = str(raw.get("event_type") or "slide_change").strip().lower()
        if event_type != "slide_change":
            continue
        slide_idx = int(raw.get("slide_index", 0) or 0)
        if slide_idx < 1 or slide_idx > safe_total_slides:
            continue
        elapsed = max(0, min(effective_total_ms, int(raw.get("elapsed_ms", 0) or 0)))
        normalized.append({"slide_index": slide_idx, "elapsed_ms": elapsed})

    # Stable sort by elapsed_ms
    normalized.sort(key=lambda item: item["elapsed_ms"])

    # Deduplicate consecutive identical-slide events (e.g. accidental double-click on same slide)
    deduped: List[Dict[str, int]] = []
    for item in normalized:
        if deduped and deduped[-1]["slide_index"] == item["slide_index"]:
            continue
        # If two different slides occur at the exact same timestamp, keep the latest transition
        if deduped and deduped[-1]["elapsed_ms"] == item["elapsed_ms"]:
            deduped[-1] = item
        else:
            deduped.append(item)

    if not deduped:
        deduped = [{"slide_index": 1, "elapsed_ms": 0}]

    # Build chronological visits list
    visits: List[Dict[str, Any]] = []
    for i, ev in enumerate(deduped):
        start_ms = ev["elapsed_ms"]
        end_ms = deduped[i + 1]["elapsed_ms"] if i + 1 < len(deduped) else effective_total_ms
        if end_ms < start_ms:
            end_ms = start_ms
        dur_ms = end_ms - start_ms
        visits.append(
            {
                "visit_index": i + 1,
                "slide_index": ev["slide_index"],
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": dur_ms,
                "duration_seconds": round(dur_ms / 1000.0, 2),
            }
        )

    # Aggregate per slide across 1..safe_total_slides
    agg_duration: Dict[int, int] = {idx: 0 for idx in range(1, safe_total_slides + 1)}
    agg_visits: Dict[int, int] = {idx: 0 for idx in range(1, safe_total_slides + 1)}
    for v in visits:
        s_idx = v["slide_index"]
        agg_duration[s_idx] += v["duration_ms"]
        agg_visits[s_idx] += 1

    per_slide: List[Dict[str, Any]] = []
    skipped_slides: List[int] = []
    revisited_slides: List[int] = []

    for idx in range(1, safe_total_slides + 1):
        dur_ms = agg_duration[idx]
        v_count = agg_visits[idx]
        revisit_count = max(0, v_count - 1)
        skipped = v_count == 0
        if skipped:
            skipped_slides.append(idx)
        if revisit_count > 0:
            revisited_slides.append(idx)
        per_slide.append(
            {
                "slide_index": idx,
                "total_duration_ms": dur_ms,
                "total_duration_seconds": round(dur_ms / 1000.0, 2),
                "visit_count": v_count,
                "revisit_count": revisit_count,
                "skipped": skipped,
            }
        )

    return {
        "total_duration_ms": effective_total_ms,
        "total_duration_seconds": round(effective_total_ms / 1000.0, 2),
        "total_slides": safe_total_slides,
        "visited_slides_count": safe_total_slides - len(skipped_slides),
        "total_visits": len(visits),
        "skipped_slides": skipped_slides,
        "revisited_slides": revisited_slides,
        "visits": visits,
        "per_slide": per_slide,
    }


def align_transcript_to_slides(
    segments: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
    total_slides: int,
    actual_duration_seconds: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Recompute slide visit intervals ending at actual Whisper audio duration, then
    assign every Whisper transcript segment (start/end in seconds) to the slide visit
    with the greatest temporal overlap (in ms). Preserves multiple visits per slide.

    Returns (updated_timing_metrics, slide_transcripts).
    """
    max_seg_end_ms = max(
        (int(round(float(seg.get("end", 0.0) or 0.0) * 1000)) for seg in segments),
        default=0,
    )
    actual_ms = (
        int(round(float(actual_duration_seconds) * 1000))
        if actual_duration_seconds is not None and actual_duration_seconds > 0
        else 0
    )
    total_duration_ms = max(actual_ms, max_seg_end_ms)

    timing_metrics = compute_slide_timing(
        events=events,
        total_slides=total_slides,
        total_duration_ms=total_duration_ms,
    )
    visits = timing_metrics["visits"]

    visit_buckets: Dict[int, List[Dict[str, Any]]] = {
        v["visit_index"]: [] for v in visits
    }

    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start_sec = max(0.0, float(seg.get("start", 0.0) or 0.0))
        end_sec = max(start_sec, float(seg.get("end", start_sec) or start_sec))
        seg_start_ms = int(round(start_sec * 1000))
        seg_end_ms = int(round(end_sec * 1000))

        best_visit_idx: Optional[int] = None
        best_overlap = -1

        for v in visits:
            overlap = min(seg_end_ms, v["end_ms"]) - max(seg_start_ms, v["start_ms"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_visit_idx = v["visit_index"]

        # Fallback for zero-length or boundary segments with <= 0 overlap: pick nearest visit by midpoint
        if best_overlap <= 0 and visits:
            mid_ms = (seg_start_ms + seg_end_ms) // 2
            best_visit_idx = min(
                visits,
                key=lambda v: (
                    0
                    if v["start_ms"] <= mid_ms <= v["end_ms"]
                    else min(abs(mid_ms - v["start_ms"]), abs(mid_ms - v["end_ms"])),
                    v["visit_index"],
                ),
            )["visit_index"]

        if best_visit_idx is not None:
            visit_buckets[best_visit_idx].append(
                {
                    "start": round(start_sec, 2),
                    "end": round(end_sec, 2),
                    "text": text,
                }
            )

    # Group populated visits by slide_index (preserving exact chronological visit order)
    visits_by_slide: Dict[int, List[Dict[str, Any]]] = {
        idx: [] for idx in range(1, timing_metrics["total_slides"] + 1)
    }
    for v in visits:
        segs = visit_buckets.get(v["visit_index"], [])
        visit_text = " ".join(s["text"] for s in segs).strip()
        visits_by_slide[v["slide_index"]].append(
            {
                "visit_index": v["visit_index"],
                "start_ms": v["start_ms"],
                "end_ms": v["end_ms"],
                "duration_seconds": v["duration_seconds"],
                "text": visit_text,
                "word_count": len(visit_text.split()) if visit_text else 0,
                "segments": segs,
            }
        )

    per_slide_by_idx = {item["slide_index"]: item for item in timing_metrics["per_slide"]}
    slide_transcripts: List[Dict[str, Any]] = []
    for idx in range(1, timing_metrics["total_slides"] + 1):
        meta = per_slide_by_idx[idx]
        s_visits = visits_by_slide[idx]
        combined_text = " ".join(v["text"] for v in s_visits if v["text"]).strip()
        slide_transcripts.append(
            {
                "slide_index": idx,
                "total_duration_seconds": meta["total_duration_seconds"],
                "visit_count": meta["visit_count"],
                "revisit_count": meta["revisit_count"],
                "skipped": meta["skipped"],
                "word_count": len(combined_text.split()) if combined_text else 0,
                "full_text": combined_text,
                "visits": s_visits,
            }
        )

    return timing_metrics, slide_transcripts

