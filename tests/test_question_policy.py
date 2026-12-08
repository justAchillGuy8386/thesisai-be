"""Pure-Python unit tests for app.services.question_policy (Hướng A)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.question_policy import (
    choose12,
    evidence_excerpt,
    gap12,
    plan12,
)


def test_policy_accepts_balanced_12_mixes():
    # Exact screenshot regression case: 5 Easy / 4 Medium / 3 Hard MUST pass immediately!
    assert choose12((5, 4, 3)) == (5, 4, 3)
    assert choose12((4, 5, 3)) == (4, 5, 3)
    assert choose12((3, 6, 3)) == (3, 6, 3)
    assert choose12((5, 5, 2)) == (5, 5, 2)
    assert choose12((2, 6, 4)) == (2, 6, 4)

    # Strict mode still requires exact IDEAL (3, 5, 4)
    assert choose12((3, 5, 4), strict=True) == (3, 5, 4)
    assert choose12((5, 4, 3), strict=True) is None

    # Surplus candidates pick the subset closest to IDEAL (3, 5, 4)
    assert choose12((6, 7, 6)) == (3, 5, 4)

    # Missing tier (< 2 in any tier) is rejected with exact minimal deficit
    assert choose12((6, 4, 1)) is None
    assert plan12((6, 4, 1)) == (0, 0, 1)
    assert choose12((7, 5, 0)) is None
    assert plan12((7, 5, 0)) == (0, 0, 2)
    assert choose12((0, 4, 8)) is None
    assert gap12((1, 5, 6)) > gap12((2, 5, 5))
    assert gap12((0, 4, 8)) == gap12((0, 4, 9))
    print("PASS: test_policy_accepts_balanced_12_mixes")


def test_evidence_excerpt():
    body = "Giới thiệu. " * 60 + "Kết quả đạt 93%. " + "Phụ lục. " * 70
    excerpt = evidence_excerpt(body, ["93%"], limit=400)
    assert "93%" in excerpt and len(excerpt) <= 400
    alt = evidence_excerpt(body, ["93%"], limit=400, alternate=True)
    assert alt and alt != excerpt
    print("PASS: test_evidence_excerpt")


if __name__ == "__main__":
    test_policy_accepts_balanced_12_mixes()
    test_evidence_excerpt()
    print("ALL QUESTION POLICY TESTS PASSED!")
