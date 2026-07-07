"""
generate_replies.py

Generates a customer-support reply for every email in data/dataset.json.

Grounding (RAG): for each incoming email we retrieve the k most similar PAST
emails (leave-one-out, so the query's own gold reply never leaks) and supply
their (email -> reply we sent) pairs to the model as multi-turn few-shot
examples. Retrieval uses sentence-embedding similarity when available and
falls back to TF-IDF (see --retrieval / --grounding / --shots).

Three provider modes, chosen automatically by what's available (in this
priority order):

1. Groq (preferred if GROQ_API_KEY is set): free/fast inference, OpenAI-
   compatible API. Default model is openai/gpt-oss-20b (fast + cheap).
   This is the primary "Gen-AI" path if you don't have an Anthropic key.

2. Anthropic (used if ANTHROPIC_API_KEY is set and Groq isn't): calls Claude
   instead. Useful if you have both keys and want to compare providers.

3. Fallback (used if neither key is set): a deterministic, intent-based
   template generator. This exists ONLY so the whole pipeline
   (dataset -> generate -> evaluate) is runnable end-to-end out of the box
   with zero setup. It is intentionally simple and the README is explicit
   that this is a baseline, not the real system.

Run:
    export GROQ_API_KEY=gsk_...        # preferred: free, no Anthropic key needed
    python generator/generate_replies.py

    # or force a specific provider:
    python generator/generate_replies.py --provider groq
    python generator/generate_replies.py --provider anthropic
    python generator/generate_replies.py --provider fallback

Output:
    generator/replies.json
"""

import json
import os
import re
import sys
import time
import argparse
from pathlib import Path

# Load a .env at the repo root if python-dotenv is installed. Optional: any
# vars already set in the shell still work, and a missing .env / missing
# python-dotenv is a no-op rather than an error.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

# Optional sentence-embedding backend (repo root). Used for semantic retrieval
# when available; falls back to TF-IDF otherwise.
sys.path.insert(0, str(Path(__file__).parent.parent))
import semantic  # noqa: E402

DATASET_PATH = Path(__file__).parent.parent / "data" / "dataset.json"
OUTPUT_PATH = Path(__file__).parent / "replies.json"

DEFAULT_GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"

# Seconds to wait between successive live API calls, to stay under Groq's
# free-tier tokens-per-minute limit. 0 = no pacing (rely on backoff alone).
REQUEST_INTERVAL = float(os.environ.get("LLM_REQUEST_INTERVAL", "0"))

SYSTEM_PROMPT = (
    "You are a customer support agent for a SaaS/e-commerce company writing replies "
    "inside a shared team inbox (like Hiver). Write a warm, professional, concise reply "
    "to the customer's email below. Address every concrete fact/request in the email "
    "(order numbers, amounts, dates, product names) explicitly. Match your tone to the "
    "customer's tone: extra empathetic if they sound frustrated or urgent. End with a "
    "clear next step or offer of further help. Sign off as 'Support Team'. "
    "Do not invent policies you are not told about (e.g. don't promise a specific refund "
    "percentage unless the email or context implies one). Keep it under 130 words."
)


# ---------------------------------------------------------------------------
# Grounding: retrieve similar PAST emails + the replies our team actually sent,
# and feed them to the model as few-shot examples. This is the "learn from the
# dataset" path (lightweight RAG): rather than answering from a generic system
# prompt alone, the model sees how real prior emails of the same shape were
# handled, which anchors style, structure, and level of detail to our data.
#
# CRITICAL - leave-one-out: retrieval NEVER returns the query email's own
# entry, so we never leak the gold reply we're about to be scored against.
# ---------------------------------------------------------------------------
def build_retriever(emails, mode="auto"):
    """Return retrieve(email, k) -> the k most similar OTHER emails.

    Backends:
      - 'semantic': sentence-embedding cosine (all-MiniLM-L6-v2) - credits
        paraphrases and topical similarity, not just shared words.
      - 'tfidf': lexical cosine (scikit-learn) - always available.
      - 'auto' (default): semantic if sentence-transformers is installed, else tfidf.

    Retrieval is always LEAVE-ONE-OUT: the query email's own entry is never
    returned, so its gold reply can't leak into the prompt it will be scored on.
    """
    use_semantic = (mode == "semantic") or (mode == "auto" and semantic.available())
    docs = [f"{e['subject']} {e['body']}" for e in emails]
    id_to_idx = {e["id"]: i for i, e in enumerate(emails)}

    if use_semantic:
        matrix = semantic.embed(docs)  # (N, d), L2-normalized -> dot == cosine
        backend = "semantic"

        def all_sims(idx):
            return matrix @ matrix[idx]
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(docs)
        backend = "tfidf"

        def all_sims(idx):
            return cosine_similarity(matrix[idx], matrix)[0]

    def retrieve(email, k):
        idx = id_to_idx[email["id"]]
        sims = all_sims(idx).copy()
        sims[idx] = -1.0  # leave-one-out: never retrieve the query email itself
        top = sims.argsort()[::-1][:k]
        return [emails[j] for j in top if sims[j] > 0]

    retrieve.backend = backend
    return retrieve


def format_incoming(email):
    """Render an email as the customer-facing text the model sees."""
    return f"Subject: {email['subject']}\n\nFrom: {email['customer_name']}\n\n{email['body']}"


FEWSHOT_SYSTEM_SUFFIX = (
    " The conversation below contains past customer emails and the replies our team "
    "actually sent, as worked examples. Study their style, structure, and level of "
    "detail, then write the reply to the FINAL customer email only. Do NOT reuse the "
    "examples' specific names, order numbers, or amounts."
)


def build_messages(email, examples):
    """Build the chat messages for generation.

    When examples are retrieved they're supplied as genuine multi-turn few-shot
    demonstrations - alternating user (past email) / assistant (reply we sent)
    turns - rather than concatenated into one blob. This matches how chat models
    are trained to consume examples, so they imitate the reply turns more
    faithfully. Returns (system_prompt, turns) where turns is a list of
    {role, content} ending with the actual incoming email as the final user turn.
    """
    turns = []
    for ex in examples or []:
        turns.append({"role": "user", "content": format_incoming(ex)})
        turns.append({"role": "assistant", "content": ex["gold_reply"]})
    turns.append({"role": "user", "content": format_incoming(email)})
    system = SYSTEM_PROMPT + (FEWSHOT_SYSTEM_SUFFIX if examples else "")
    return system, turns


def _parse_retry_after(msg):
    """Pull the 'try again in 2.5s' / '345ms' hint out of a Groq 429 message."""
    m = re.search(r"try again in ([\d.]+)\s*(ms|s)", msg, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    return val / 1000.0 if m.group(2).lower() == "ms" else val


def call_with_backoff(fn, *, max_retries=6, base_delay=2.0, label=""):
    """Run fn(), retrying on rate-limit (429) errors with backoff. We own the
    retry loop (clients are created with max_retries=0) so we can honor the
    server's suggested wait and log clearly instead of failing silently.

    Empty or truncated completions are also retried: gpt-oss reasoning models
    occasionally return no content or a reply cut off mid-sentence, and a quick
    retry usually gets a clean reply rather than dropping the item to the
    template fallback."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            text = str(e).lower()
            is_rate = "rate_limit" in text or "429" in text or "too many requests" in text
            is_bad_output = "empty completion" in text or "truncated completion" in text
            if not (is_rate or is_bad_output) or attempt == max_retries:
                raise
            if is_rate:
                delay = _parse_retry_after(str(e)) or base_delay * (2 ** attempt)
                reason = "rate-limited"
            else:
                delay = 0.5  # empty/truncated: just retry promptly
                reason = "bad output, retrying"
            print(f"    {reason}{(' ' + label) if label else ''}; waiting {delay:.1f}s "
                  f"(retry {attempt + 1}/{max_retries})", file=sys.stderr)
            time.sleep(delay + 0.25)  # small cushion over the server's estimate


def call_groq(email, model, examples=None):
    from groq import Groq
    client = Groq(max_retries=0)  # we handle retries in call_with_backoff
    system, turns = build_messages(email, examples)

    def _do():
        resp = client.chat.completions.create(
            model=model,
            # Headroom matters: gpt-oss reasoning models spend a chunk of the
            # budget on internal reasoning tokens, and too tight a cap leaves
            # too little for the visible reply - which shows up as either empty
            # content or a reply cut off mid-sentence. 1024 gives comfortable
            # room for reasoning + a full <130-word reply.
            max_tokens=1024,
            temperature=0.4,
            messages=[{"role": "system", "content": system}] + turns,
        )
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if not text:
            # Empty completion (reasoning consumed the whole budget). Retriable.
            raise ValueError("empty completion from model")
        if choice.finish_reason == "length":
            # Reply was cut off mid-sentence. Retriable - a retry usually
            # finishes cleanly; if not, the item falls back to a template
            # rather than storing a truncated reply.
            raise ValueError("truncated completion from model")
        return text

    return call_with_backoff(_do, label=email["id"])


def call_claude(email, model, examples=None):
    import anthropic
    client = anthropic.Anthropic(max_retries=0)
    system, turns = build_messages(email, examples)

    def _do():
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system,
            messages=turns,
        )
        text = "".join(block.text for block in resp.content if block.type == "text").strip()
        if not text:
            raise ValueError("empty completion from model")
        if resp.stop_reason == "max_tokens":
            raise ValueError("truncated completion from model")
        return text

    return call_with_backoff(_do, label=email["id"])


# ---------------------------------------------------------------------------
# Fallback generator: no API key needed. Rule-based, but genuinely reads the
# email (extracts order/amount/date via regex, matches category by keyword,
# adapts opener to detected tone) rather than being a single static string.
# ---------------------------------------------------------------------------
CATEGORY_KEYWORDS = {
    "refund_request": ["refund", "money back"],
    "shipping_delay": ["arrive", "shipping", "delay", "late", "delivery"],
    "billing_issue": ["charge", "charged", "billing", "invoice"],
    "account_access": ["log in", "login", "locked out", "password"],
    "product_defect": ["damaged", "broken", "not working", "defect"],
    "cancellation_request": ["cancel"],
    "technical_support": ["syncing", "sync", "bug", "not working", "troubleshoot"],
    "positive_feedback": ["great", "loving", "thank you", "thanks for"],
    "feature_request": ["feature", "would be great if", "reporting/export", "support better"],
    "general_inquiry": [],
}

TONE_OPENER = {
    "frustrated": "I'm really sorry for the frustration this has caused.",
    "urgent": "I understand this is urgent, so let's sort it out right away.",
    "confused": "Happy to clarify what's going on here.",
    "polite": "Thanks so much for reaching out.",
}


def detect_category(body):
    body_l = body.lower()
    best, best_hits = "general_inquiry", 0
    for cat, kws in CATEGORY_KEYWORDS.items():
        hits = 0
        for kw in kws:
            if " " in kw:
                # multi-word phrase: plain substring match is safe/specific enough
                if kw in body_l:
                    hits += 1
            else:
                # single word: require a word boundary so "cancel" doesn't match
                # inside "noise-cancelling", etc.
                if re.search(r"\b" + re.escape(kw) + r"\b", body_l):
                    hits += 1
        if hits > best_hits:
            best, best_hits = cat, hits
    return best


def detect_tone(body):
    body_l = body.lower()
    if any(w in body_l for w in ["ridiculous", "annoyed", "had it"]):
        return "frustrated"
    if any(w in body_l for w in ["urgent", "today", "time-sensitive", "critical"]):
        return "urgent"
    if any(w in body_l for w in ["not totally sure", "lost on this", "understand something"]):
        return "confused"
    return "polite"


def extract_entities(body):
    order = re.search(r"ORD-\d+", body)
    amount = re.search(r"\$\d+(\.\d+)?", body)
    date = re.search(r"(June|July)\s+\d{1,2}", body)
    return {
        "order": order.group(0) if order else None,
        "amount": amount.group(0) if amount else None,
        "date": date.group(0) if date else None,
    }


def fallback_reply(email):
    body = email["body"]
    category = detect_category(body)
    tone = detect_tone(body)
    ents = extract_entities(body)
    name = email.get("customer_name", "there").split(" ")[0]
    opener = TONE_OPENER[tone]

    facts = []
    if ents["order"]:
        facts.append(f"regarding order {ents['order']}")
    if ents["amount"]:
        facts.append(f"for {ents['amount']}")
    if ents["date"]:
        facts.append(f"related to {ents['date']}")
    fact_str = " ".join(facts)

    body_by_category = {
        "refund_request": f"I've located your request {fact_str} and started the refund process. "
                           "You should see it reflected on your original payment method within 5-7 business days.",
        "shipping_delay": f"I checked your shipment {fact_str} and I'm sorry for the delay. "
                           "I've escalated it with our courier and expect it to arrive within 2-3 business days.",
        "billing_issue": f"I looked into the charge {fact_str} and will get you a clear explanation, "
                          "plus a corrected invoice if anything looks off.",
        "account_access": "I've triggered a fresh password reset to your account email - please also check spam/junk. "
                           "If it still doesn't arrive shortly, reply here and I'll reset it manually.",
        "product_defect": f"I'm sorry the item arrived damaged {fact_str}. "
                           "I've arranged a free replacement, no return needed for the faulty unit.",
        "cancellation_request": "I've gone ahead and cancelled this for you effective immediately. "
                                 "You won't be charged again and will keep access until the end of the current period.",
        "technical_support": "This is usually resolved by unpairing and re-pairing the device in Settings > Devices. "
                              "If that doesn't help, let me know and I'll escalate to our hardware team.",
        "positive_feedback": "Thank you so much for the kind words - I'll be sure to pass this along to the team!",
        "feature_request": "Thanks for the suggestion - I've logged this with our product team for consideration. "
                            "I can't promise a timeline, but I'll follow up if it ships.",
        "general_inquiry": "Happy to help with any questions you have - let me know a bit more about what you're looking for "
                            "and I'll point you in the right direction.",
    }

    reply = (
        f"Hi {name},\n\n"
        f"{opener} {body_by_category[category]}\n\n"
        "Let me know if there's anything else I can help with.\n\n"
        "Best,\nSupport Team"
    )
    return reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["auto", "groq", "anthropic", "fallback"], default="auto",
                         help="Which generator to use. 'auto' picks Groq if GROQ_API_KEY is set, "
                              "else Anthropic if ANTHROPIC_API_KEY is set, else the fallback templates.")
    parser.add_argument("--model", default=None,
                         help="Model name to use for the chosen provider. Defaults: "
                              f"groq={DEFAULT_GROQ_MODEL}, anthropic={DEFAULT_ANTHROPIC_MODEL}")
    parser.add_argument("--force-fallback", action="store_true",
                         help="Shortcut for --provider fallback (kept for backwards compatibility)")
    parser.add_argument("--grounding", choices=["fewshot", "zero-shot"], default="fewshot",
                         help="How to ground the LLM in the dataset. 'fewshot' (default) retrieves "
                              "similar PAST emails+replies (leave-one-out) as examples; 'zero-shot' "
                              "uses only the system prompt. Ignored by the fallback generator.")
    parser.add_argument("--shots", type=int, default=2,
                         help="Number of retrieved past emails to include as few-shot examples "
                              "(only used with --grounding fewshot). Default 2.")
    parser.add_argument("--retrieval", choices=["auto", "semantic", "tfidf"], default="auto",
                         help="Retrieval backend for few-shot examples. 'semantic' uses "
                              "sentence-embedding cosine (all-MiniLM-L6-v2); 'tfidf' uses lexical "
                              "cosine; 'auto' (default) uses semantic if sentence-transformers is "
                              "installed, else tfidf.")
    args = parser.parse_args()

    if args.force_fallback:
        args.provider = "fallback"

    provider = args.provider
    if provider == "auto":
        if os.environ.get("GROQ_API_KEY"):
            provider = "groq"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            provider = "fallback"

    if provider == "groq":
        try:
            import groq  # noqa: F401
        except ImportError:
            print("groq package not installed (pip install groq). Falling back to templates.", file=sys.stderr)
            provider = "fallback"
    elif provider == "anthropic":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            print("anthropic package not installed (pip install anthropic). Falling back to templates.", file=sys.stderr)
            provider = "fallback"

    model = args.model or (DEFAULT_GROQ_MODEL if provider == "groq" else DEFAULT_ANTHROPIC_MODEL)

    emails = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    # Few-shot grounding only applies to the LLM providers; the fallback
    # generator is template-based and doesn't consume examples.
    is_llm = provider in ("groq", "anthropic")
    use_fewshot = is_llm and args.grounding == "fewshot" and args.shots > 0
    retriever = build_retriever(emails, mode=args.retrieval) if use_fewshot else None
    grounding = args.grounding if is_llm else "n/a"
    retrieval_backend = retriever.backend if retriever else "n/a"

    print(f"Generating replies with provider='{provider}'"
          f"{f' (model={model})' if provider != 'fallback' else ''}"
          f"{f', grounding={grounding} (shots={args.shots}, retrieval={retrieval_backend})' if is_llm else ''} "
          f"for {len(emails)} emails...")
    if is_llm and REQUEST_INTERVAL:
        print(f"  pacing: {REQUEST_INTERVAL}s between calls (LLM_REQUEST_INTERVAL)")

    results = []
    for i, email in enumerate(emails, 1):
        examples = retriever(email, args.shots) if retriever else None
        start = time.time()
        try:
            if provider == "groq":
                reply = call_groq(email, model, examples)
            elif provider == "anthropic":
                reply = call_claude(email, model, examples)
            else:
                reply = fallback_reply(email)
        except Exception as e:
            print(f"  [{email['id']}] {provider} call failed ({e}); using fallback for this item.", file=sys.stderr)
            reply = fallback_reply(email)
        latency = round(time.time() - start, 3)
        results.append({
            "id": email["id"],
            "mode": provider,
            "grounding": grounding,
            "retrieval": retrieval_backend,
            "example_ids": [ex["id"] for ex in examples] if examples else [],
            "generated_reply": reply,
            "latency_sec": latency,
        })
        if i % 10 == 0 or i == len(emails):
            print(f"  {i}/{len(emails)} done")
        if is_llm and REQUEST_INTERVAL and i < len(emails):
            time.sleep(REQUEST_INTERVAL)

    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} generated replies to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
