"""
evaluate.py

Scores generated email replies against the dataset's ground truth.

WHY THIS METRIC:
A single "is it good?" number is not trustworthy for email replies, because
a reply can fail in different independent ways: it can be fluent but miss
the customer's actual request, or cover every fact but sound cold, or be
accurate but never tell the customer what happens next. So instead of one
opaque score, we measure four independently-motivated dimensions and combine
them with fixed, documented weights:

  1. Coverage (35%) - Did the reply address every key fact/intent we know
     the customer needs handled (order numbers, amounts, explicit asks)?
     This is checked against `key_points` in the dataset, which were
     authored as the ground-truth "must mention" list for each email.
     This is the most important dimension for a support inbox: a reply
     that reads beautifully but ignores the refund amount is a bad reply.

  2. Relevance / semantic alignment (30%) - similarity between the
     generated reply and the human-authored `gold_reply`. Uses a local
     sentence-embedding model (all-MiniLM-L6-v2) when available, which
     credits valid paraphrases; falls back to lexical TF-IDF cosine
     otherwise so the evaluator still runs fully offline/free. The chosen
     backend is recorded in the output.

  3. Tone appropriateness (20%) - does the reply contain empathetic/
     de-escalating language when the customer's tone is frustrated or
     urgent (apology, acknowledgment), vs. a lighter touch when the
     customer is polite/positive? Checked via phrase lists, not ML,
     to keep the score auditable and debuggable.

  4. Actionability & length (15%) - does the reply give a concrete next
     step (an offer to help, a timeframe, a clear action) and is its
     length reasonable (not a one-liner, not a wall of text)?

Overall score = weighted average of the four dimensions, expressed 0-100.
Weights are configurable at the top of this file.

Run:
    python evaluation/evaluate.py
Output:
    evaluation/scores.json   (per-response + aggregate)
    evaluation/report.md     (human-readable summary)
"""

import json
import os
import re
from pathlib import Path
from collections import defaultdict

# Load a .env at the repo root if python-dotenv is installed. Optional: any
# vars already set in the shell still work, and a missing .env / missing
# python-dotenv is a no-op rather than an error.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional sentence-embedding backend (repo root). When available, the relevance
# dimension uses semantic similarity instead of lexical TF-IDF.
sys.path.insert(0, str(Path(__file__).parent.parent))
import semantic  # noqa: E402

from llm_judge import judge_reply

DATASET_PATH = Path(__file__).parent.parent / "data" / "dataset.json"
REPLIES_PATH = Path(__file__).parent.parent / "generator" / "replies.json"
SCORES_PATH = Path(__file__).parent / "scores.json"
REPORT_PATH = Path(__file__).parent / "report.md"

# Base weights: used when no LLM judge is available (no GROQ_API_KEY, or the
# groq package isn't installed). These 4 heuristic dimensions always run -
# they're free, offline, and auditable, so they're the floor every response gets.
WEIGHTS_BASE = {
    "coverage": 0.35,
    "relevance": 0.30,
    "tone": 0.20,
    "actionability": 0.15,
}

# When GROQ_API_KEY is set, the LLM judge becomes a 5th signal and gets the
# single largest weight, since a holistic judge call catches things the
# heuristics structurally can't (subtle wrongness, awkward phrasing).
# The heuristics are down-weighted proportionally, not dropped - they stay
# as an auditable check even when the judge is available.
WEIGHTS_WITH_JUDGE = {
    "coverage": 0.25,
    "relevance": 0.20,
    "tone": 0.15,
    "actionability": 0.10,
    "llm_judge": 0.30,
}

EMPATHY_PHRASES = ["sorry", "apolog", "understand", "frustrat", "appreciate your patience"]
ACTION_PHRASES = ["will", "i've", "i have", "please", "let me know", "reach out",
                   "reply", "follow up", "within", "next step"]


def normalize(text):
    return re.sub(r"[^a-z0-9\s]", " ", text.lower())


def coverage_score(reply, key_points):
    """Fraction of key_points whose important words appear in the reply."""
    reply_n = normalize(reply)
    if not key_points:
        return 1.0
    hits = 0
    for kp in key_points:
        # strip generic verbs so we're matching on the substantive words
        words = [w for w in normalize(kp).split()
                 if w not in {"acknowledge", "reference", "state", "give", "provide",
                              "mention", "offer", "answer", "set", "thank", "the", "for",
                              "of", "a", "if", "it", "was", "error", "on"}]
        if not words:
            hits += 1
            continue
        matched = sum(1 for w in words if w in reply_n)
        if matched / len(words) >= 0.5:
            hits += 1
    return hits / len(key_points)


def relevance_backend():
    """'semantic' if sentence-transformers is installed, else 'tfidf'."""
    return "semantic" if semantic.available() else "tfidf"


def relevance_score(reply, gold_reply, corpus_replies, corpus_golds):
    """Similarity between the generated reply and its human gold reply.

    Uses sentence-embedding cosine (all-MiniLM-L6-v2) when available - which
    credits valid paraphrases that say the same thing in different words - and
    falls back to lexical TF-IDF cosine otherwise. The TF-IDF vectorizer is fit
    across the whole corpus for stable IDF weights."""
    if semantic.available():
        return semantic.cosine_pair(reply, gold_reply)
    vectorizer = TfidfVectorizer(stop_words="english")
    all_docs = corpus_replies + corpus_golds
    vectorizer.fit(all_docs)
    vecs = vectorizer.transform([reply, gold_reply])
    sim = cosine_similarity(vecs[0], vecs[1])[0][0]
    return float(sim)


def tone_score(reply, tone):
    reply_l = reply.lower()
    has_empathy = any(p in reply_l for p in EMPATHY_PHRASES)
    if tone in ("frustrated", "urgent"):
        return 1.0 if has_empathy else 0.3
    # polite/confused customers: empathy is a nice-to-have, not required
    return 1.0 if has_empathy else 0.75


def actionability_score(reply):
    reply_l = reply.lower()
    has_action = any(p in reply_l for p in ACTION_PHRASES)
    word_count = len(reply.split())
    length_ok = 20 <= word_count <= 180
    if has_action and length_ok:
        return 1.0
    if has_action or length_ok:
        return 0.6
    return 0.2


def evaluate(use_judge=None):
    dataset = {e["id"]: e for e in json.loads(DATASET_PATH.read_text(encoding="utf-8"))}
    replies = json.loads(REPLIES_PATH.read_text(encoding="utf-8"))

    corpus_replies = [r["generated_reply"] for r in replies]
    corpus_golds = [dataset[r["id"]]["gold_reply"] for r in replies if r["id"] in dataset]

    # Decide once whether the judge is usable at all, so we don't retry a
    # broken/missing key 60 times. judge_reply() itself also fails soft
    # per-call, so a single flaky response can't take down the whole run.
    if use_judge is None:
        use_judge = bool(os.environ.get("GROQ_API_KEY"))
    weights = WEIGHTS_WITH_JUDGE if use_judge else WEIGHTS_BASE

    per_response = []
    judge_failures = 0
    for r in replies:
        email = dataset.get(r["id"])
        if email is None:
            continue
        reply_text = r["generated_reply"]

        cov = coverage_score(reply_text, email["key_points"])
        rel = relevance_score(reply_text, email["gold_reply"], corpus_replies, corpus_golds)
        tone = tone_score(reply_text, email["tone"])
        action = actionability_score(reply_text)

        scores = {"coverage": cov, "relevance": rel, "tone": tone, "actionability": action}
        judge_detail = None

        if use_judge:
            judge_detail = judge_reply(email, reply_text)
            if judge_detail is None:
                judge_failures += 1
                # This one response falls back to the base weights (renormalized
                # over the 4 heuristics) rather than silently scoring 0 on a
                # 30%-weighted dimension it has no data for.
                local_weights = WEIGHTS_BASE
                overall = sum(local_weights[k] * scores[k] for k in local_weights) * 100
            else:
                scores["llm_judge"] = judge_detail["score_0_1"]
                overall = sum(weights[k] * scores[k] for k in weights) * 100
        else:
            overall = sum(weights[k] * scores[k] for k in weights) * 100

        entry_scores = {k: round(v, 3) for k, v in scores.items()}
        entry_scores["overall"] = round(overall, 1)

        entry = {
            "id": r["id"],
            "category": email["category"],
            "tone": email["tone"],
            "mode": r.get("mode"),
            "scores": entry_scores,
        }
        if judge_detail:
            entry["judge_reason"] = judge_detail.get("reason")
        per_response.append(entry)

    n = len(per_response)
    avg = lambda key: round(
        sum(p["scores"][key] for p in per_response if key in p["scores"]) /
        max(1, sum(1 for p in per_response if key in p["scores"])), 3
    ) if n else 0

    by_category = defaultdict(list)
    for p in per_response:
        by_category[p["category"]].append(p["scores"]["overall"])
    category_breakdown = {
        cat: round(sum(v) / len(v), 1) for cat, v in sorted(by_category.items())
    }

    aggregate = {
        "n_responses": n,
        "judge_enabled": use_judge,
        "judge_failures": judge_failures,
        "relevance_backend": relevance_backend(),
        "avg_coverage": avg("coverage"),
        "avg_relevance": avg("relevance"),
        "avg_tone": avg("tone"),
        "avg_actionability": avg("actionability"),
        "avg_overall": round(sum(p["scores"]["overall"] for p in per_response) / n, 1) if n else 0,
        "category_breakdown": category_breakdown,
        "weights": weights,
    }
    if use_judge:
        aggregate["avg_llm_judge"] = avg("llm_judge")

    output = {"per_response": per_response, "aggregate": aggregate}
    SCORES_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    write_report(output)
    print(f"Evaluated {n} responses. Overall avg score: {aggregate['avg_overall']}/100"
          f" (LLM judge: {'on, ' + str(judge_failures) + ' failures' if use_judge else 'off'})")
    print(f"Wrote {SCORES_PATH} and {REPORT_PATH}")
    return output


def write_report(output):
    agg = output["aggregate"]
    lines = ["# Evaluation Report\n"]
    lines.append(f"**Responses evaluated:** {agg['n_responses']}\n")
    lines.append(f"**LLM judge:** {'enabled (Groq)' if agg['judge_enabled'] else 'disabled - set GROQ_API_KEY to enable'}"
                 + (f", {agg['judge_failures']} call(s) fell back to heuristics-only" if agg.get('judge_failures') else ""))
    lines.append(f"\n**Overall average score:** {agg['avg_overall']} / 100\n")
    lines.append("## Dimension averages\n")
    lines.append(f"- Coverage: {agg['avg_coverage']}")
    lines.append(f"- Relevance ({agg.get('relevance_backend', 'tfidf')}): {agg['avg_relevance']}")
    lines.append(f"- Tone: {agg['avg_tone']}")
    lines.append(f"- Actionability: {agg['avg_actionability']}")
    if agg.get("judge_enabled"):
        lines.append(f"- LLM judge: {agg.get('avg_llm_judge')}")
    lines.append("\n## By category\n")
    for cat, score in agg["category_breakdown"].items():
        lines.append(f"- {cat}: {score}/100")
    lines.append("\n## Lowest-scoring responses (worth reviewing)\n")
    worst = sorted(output["per_response"], key=lambda p: p["scores"]["overall"])[:5]
    for w in worst:
        reason = f" - judge: {w['judge_reason']}" if w.get("judge_reason") else ""
        lines.append(f"- {w['id']} ({w['category']}, {w['tone']}): {w['scores']['overall']}/100{reason}")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    evaluate()
