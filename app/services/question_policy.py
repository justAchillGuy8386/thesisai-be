"""
Pure-Python 12-question difficulty policy and evidence-focused excerpt extraction
for ThesisAI Question Generator.
"""
from itertools import product
import re
from typing import Iterable, Optional, Tuple

STRICT_12: bool = False
POLICY_VERSION: str = f"simple_v2_strict_{int(STRICT_12)}"

IDEAL: Tuple[int, int, int] = (3, 5, 4)

# Accept any balanced 12-question mix where all 3 difficulty tiers have at least 2 questions
# (e.g. 3/5/4, 4/5/3, 5/4/3, 4/4/4, 3/6/3, 2/6/4). When >12 candidates exist, choose12()
# automatically selects the subset closest to IDEAL (3, 5, 4).
VALID: Tuple[Tuple[int, int, int], ...] = tuple(
    q
    for q in product(range(2, 9), range(2, 9), range(2, 9))
    if sum(q) == 12
)


def deficit(
    counts: Tuple[int, int, int],
    target: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    return tuple(max(0, want - have) for have, want in zip(counts, target))  # type: ignore[return-value]


def choose12(
    counts: Tuple[int, int, int],
    strict: bool = False,
) -> Optional[Tuple[int, int, int]]:
    """Return the feasible 12-question tier tuple closest to IDEAL, or None if not yet satisfiable."""
    options = (IDEAL,) if strict else VALID
    feasible = [q for q in options if not any(deficit(counts, q))]
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda q: (sum(abs(a - b) for a, b in zip(q, IDEAL)), q),
    )


def gap12(counts: Tuple[int, int, int], strict: bool = False) -> int:
    """Minimum number of additional questions required to reach any valid 12-question mix."""
    options = (IDEAL,) if strict else VALID
    return min(sum(deficit(counts, q)) for q in options)


def plan12(
    counts: Tuple[int, int, int],
    strict: bool = False,
) -> Tuple[int, int, int]:
    """Return the exact (easy, medium, hard) deficit needed to complete a valid 12-question mix."""
    if choose12(counts, strict) is not None:
        return (0, 0, 0)
    options = (IDEAL,) if strict else VALID
    target = min(
        options,
        key=lambda q: (
            sum(deficit(counts, q)),
            sum(abs(a - b) for a, b in zip(q, IDEAL)),
            q,
        ),
    )
    return deficit(counts, target)


def evidence_excerpt(
    text: str,
    focus: Iterable[str] = (),
    limit: int = 600,
    alternate: bool = False,
) -> str:
    """Extract a clean, sentence-bounded excerpt from a document chunk."""
    body = re.sub(r"\s+", " ", text or "").strip()
    if not body or limit <= 0:
        return ""
    if len(body) <= limit:
        return "" if alternate else body

    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+", body)]
    terms = [x.casefold() for x in focus if x and x.strip()]

    def score(i: int) -> Tuple[int, int]:
        sample = body[i : i + limit].casefold()
        return (sum(t in sample for t in terms), -i)

    first = max(starts, key=score)
    start = first
    if alternate:
        others = [i for i in starts if abs(i - first) >= limit // 2]
        if not others:
            return ""
        start = max(others, key=score)

    excerpt = body[start : start + limit]
    if start + limit < len(body):
        ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", excerpt)]
        if ends and ends[-1] >= limit // 2:
            excerpt = excerpt[: ends[-1]]
    return excerpt.strip()
