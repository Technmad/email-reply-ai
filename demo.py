"""
demo.py

Single-email walkthrough of the whole system, end to end:

    incoming email
      -> retrieve similar past emails (leave-one-out)
      -> generate a suggested reply (LLM if a key is set, else deterministic fallback)
      -> score the reply on every dimension + overall, with the judge's reason

Run:
    python demo.py                 # picks a representative email from the dataset
    python demo.py --id EM-002     # a specific dataset email
    python demo.py --shots 3       # change number of retrieved examples

This is the fastest way to see one concrete input/output/score without running
the full 60-email pipeline. It works with zero setup (fallback generator +
offline heuristics); add GROQ_API_KEY for a real LLM reply and the LLM judge.
"""

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "generator"))
sys.path.insert(0, str(ROOT / "evaluation"))

from generate_replies import (  # noqa: E402
    build_retriever, call_groq, call_claude, fallback_reply,
    DEFAULT_GROQ_MODEL, DEFAULT_ANTHROPIC_MODEL,
)
from evaluate import (  # noqa: E402
    coverage_score, relevance_score, tone_score, actionability_score,
    relevance_backend, WEIGHTS_BASE, WEIGHTS_WITH_JUDGE,
)
from llm_judge import judge_reply  # noqa: E402

DATASET_PATH = ROOT / "data" / "dataset.json"
RULE = "=" * 74


def pick_provider():
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "fallback"


def generate(email, provider, examples):
    if provider == "groq":
        return call_groq(email, DEFAULT_GROQ_MODEL, examples)
    if provider == "anthropic":
        return call_claude(email, DEFAULT_ANTHROPIC_MODEL, examples)
    return fallback_reply(email)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default=None, help="Dataset email id to use (e.g. EM-002)")
    parser.add_argument("--shots", type=int, default=2, help="Number of few-shot examples to retrieve")
    args = parser.parse_args()

    emails = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in emails}

    if args.id:
        if args.id not in by_id:
            sys.exit(f"No email with id {args.id}. Available e.g.: {emails[0]['id']}")
        email = by_id[args.id]
    else:
        # A frustrated multi-fact refund email makes a good default: it exercises
        # coverage (order #, amount), tone (frustrated), and actionability at once.
        email = next((e for e in emails if e["category"] == "refund_request"), emails[0])

    provider = pick_provider()
    retriever = build_retriever(emails, mode="auto")
    examples = retriever(email, args.shots)

    print(RULE)
    print(f"INCOMING EMAIL  [{email['id']}]  category={email['category']}  tone={email['tone']}")
    print(RULE)
    print(f"Subject: {email['subject']}")
    print(f"From:    {email['customer_name']}\n")
    print(email["body"])

    print("\n" + RULE)
    print(f"RETRIEVED EXAMPLES  (backend={retriever.backend}, leave-one-out)")
    print(RULE)
    for ex in examples:
        print(f"  [{ex['id']}] {ex['category']} - {ex['subject']}")
    if not examples:
        print("  (none)")

    reply = generate(email, provider, examples)
    print("\n" + RULE)
    print(f"GENERATED REPLY  (provider={provider})")
    print(RULE)
    print(reply)

    # Score it exactly as the evaluator would.
    corpus = [e["gold_reply"] for e in emails]
    scores = {
        "coverage": coverage_score(reply, email["key_points"]),
        "relevance": relevance_score(reply, email["gold_reply"], corpus, corpus),
        "tone": tone_score(reply, email["tone"]),
        "actionability": actionability_score(reply),
    }
    judge = judge_reply(email, reply) if os.environ.get("GROQ_API_KEY") else None
    if judge:
        scores["llm_judge"] = judge["score_0_1"]
        weights = WEIGHTS_WITH_JUDGE
    else:
        weights = WEIGHTS_BASE
    overall = sum(weights[k] * scores[k] for k in weights) * 100

    print("\n" + RULE)
    print("SCORES")
    print(RULE)
    labels = {
        "coverage": "Coverage (key_points addressed)",
        "relevance": f"Relevance ({relevance_backend()} vs gold)",
        "tone": "Tone (contextual to customer)",
        "actionability": "Actionability (next step + length)",
        "llm_judge": "LLM judge (holistic rubric)",
    }
    for k in ["coverage", "relevance", "tone", "actionability", "llm_judge"]:
        if k in scores:
            bar = "#" * int(round(scores[k] * 20))
            print(f"  {labels[k]:38s} {scores[k]:.2f}  {bar}")
    print(f"\n  {'OVERALL':38s} {overall:.1f} / 100")
    if judge and judge.get("reason"):
        print(f"\n  Judge reason: {judge['reason']}")
    print(RULE)


if __name__ == "__main__":
    main()
