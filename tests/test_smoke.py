"""
Smoke tests for the core invariants that make the system trustworthy.

Runnable two ways (no pytest required):
    python -m pytest tests/           # if pytest is installed
    python tests/test_smoke.py        # standalone runner

These are fast and fully offline - no API key needed.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "generator"))
sys.path.insert(0, str(ROOT / "evaluation"))

import semantic  # noqa: E402
from generate_replies import build_retriever, build_messages, fallback_reply  # noqa: E402
from evaluate import (  # noqa: E402
    coverage_score, relevance_score, tone_score, actionability_score, WEIGHTS_BASE,
)

EMAILS = json.loads((ROOT / "data" / "dataset.json").read_text(encoding="utf-8"))
CORPUS = [e["gold_reply"] for e in EMAILS]


def _overall(reply, email):
    s = {
        "coverage": coverage_score(reply, email["key_points"]),
        "relevance": relevance_score(reply, email["gold_reply"], CORPUS, CORPUS),
        "tone": tone_score(reply, email["tone"]),
        "actionability": actionability_score(reply),
    }
    return sum(WEIGHTS_BASE[k] * s[k] for k in WEIGHTS_BASE) * 100


def test_retrieval_is_leave_one_out():
    """The retriever must never return the query email itself (no gold leakage)."""
    for mode in (["tfidf", "semantic"] if semantic.available() else ["tfidf"]):
        retr = build_retriever(EMAILS, mode=mode)
        for email in EMAILS[:15]:
            got = [e["id"] for e in retr(email, 3)]
            assert email["id"] not in got, f"{mode}: leaked self for {email['id']}"


def test_fewshot_messages_are_multiturn():
    """Few-shot must be alternating user/assistant turns, ending on the real email."""
    retr = build_retriever(EMAILS, mode="tfidf")
    email = EMAILS[0]
    _, turns = build_messages(email, retr(email, 2))
    roles = [t["role"] for t in turns]
    assert roles == ["user", "assistant", "user", "assistant", "user"], roles
    assert turns[-1]["content"].endswith(email["body"])


def test_metric_discriminates_good_from_bad():
    """A gold reply must outscore obviously-damaged variants (metric has signal)."""
    for email in EMAILS[:15]:
        gold = email["gold_reply"]
        near_empty = "Thanks."
        assert _overall(gold, email) > _overall(near_empty, email), email["id"]


def test_fallback_generator_always_produces_reply():
    """The zero-setup path must return a non-trivial reply for every email."""
    for email in EMAILS:
        reply = fallback_reply(email)
        assert isinstance(reply, str) and len(reply.split()) >= 15


def test_semantic_backend_is_optional_and_sane():
    """available() is a bool; if present, paraphrase > unrelated."""
    assert isinstance(semantic.available(), bool)
    if semantic.available():
        para = semantic.cosine_pair("Refund issued in 3-5 business days.",
                                    "Your money will be back in about 3 to 5 days.")
        unrel = semantic.cosine_pair("Refund issued in 3-5 business days.",
                                     "The conference room is booked till noon.")
        assert para > unrel + 0.2, (para, unrel)


def _run_standalone():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_standalone() else 0)
