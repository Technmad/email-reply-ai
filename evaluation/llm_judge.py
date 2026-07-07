"""
llm_judge.py

Optional 5th evaluation signal: an LLM-as-judge rubric score, run on Groq's
free/fast inference API.

This is deliberately isolated in its own module and fails soft:
- If GROQ_API_KEY isn't set, or the `groq` package isn't installed, or a
  call errors/times out, `judge_reply()` returns None for that response and
  evaluate.py falls back to the 4 heuristic dimensions only.
- Nothing else in the pipeline depends on this module importing successfully.

Why an LLM judge is a useful *addition* rather than a replacement for the
heuristic scores: the heuristics (coverage/relevance/tone/actionability) are
fast, free, fully offline, and auditable - you can see exactly why a score
landed where it did. But they can't catch things like "this reply is
factually plausible-sounding but subtly wrong" or "this is technically
covering the key points but reads awkwardly." An LLM judge catches more
holistic quality issues; the heuristics catch specific, debuggable ones.
Using both gives a more complete picture than either alone.

Why Groq specifically: it's free/very cheap and fast (LPU inference), so
running a judge call per response doesn't meaningfully slow down or cost
anything for a 60-item dataset - the whole judge pass takes well under a
minute even sequentially.

Note on model choice: Groq deprecated its older Llama chat models
(llama-3.3-70b-versatile, llama-3.1-8b-instant, etc.) in favor of the
GPT-OSS family. Default here is openai/gpt-oss-120b (deliberately the
larger model, and deliberately different from the generator's default of
openai/gpt-oss-20b in generate_replies.py) - using the same small model to
both generate and judge a reply risks the model rating its own style/blind
spots favorably. Override with the GROQ_JUDGE_MODEL env var if Groq's
lineup has changed again by the time you're reading this - check
https://console.groq.com/docs/models for the current list.
"""

import json
import os
import re
import time
import sys

DEFAULT_MODEL = os.environ.get("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")

JUDGE_SYSTEM_PROMPT = """You are grading a customer-support email reply. You will be given the \
original customer email, the required facts/asks the reply must address, and the generated reply.

Score the reply from 1 (poor) to 5 (excellent) on each of these criteria:
- correctness: does it accurately address the customer's actual request, with no invented facts or wrong claims?
- completeness: does it cover every required fact/ask listed?
- tone: is the tone appropriate and empathetic given the customer's message?
- professionalism: is it well-written, clear, and appropriately concise?

Respond with ONLY a JSON object, no other text, in this exact shape:
{"correctness": <1-5>, "completeness": <1-5>, "tone": <1-5>, "professionalism": <1-5>, "reason": "<one short sentence>"}
"""


def _parse_retry_after(msg):
    """Pull the 'try again in 2.5s' / '345ms' hint out of a Groq 429 message."""
    m = re.search(r"try again in ([\d.]+)\s*(ms|s)", msg, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    return val / 1000.0 if m.group(2).lower() == "ms" else val


def _create_with_backoff(client, *, max_retries=6, base_delay=2.0, **kwargs):
    """Call the chat completion, retrying on rate-limit (429) errors. The client
    is created with max_retries=0 so this loop is the single place retries happen
    and it can honor the server's suggested wait rather than failing soft on a
    transient throttle (which would needlessly drop a response to heuristics-only)."""
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            text = str(e).lower()
            is_rate = "rate_limit" in text or "429" in text or "too many requests" in text
            if not is_rate or attempt == max_retries:
                raise
            delay = _parse_retry_after(str(e)) or base_delay * (2 ** attempt)
            print(f"    judge rate-limited; waiting {delay:.1f}s "
                  f"(retry {attempt + 1}/{max_retries})", file=sys.stderr)
            time.sleep(delay + 0.25)


def _extract_json(text):
    """Grab the first {...} block, in case the model adds stray text despite instructions."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def judge_reply(email, reply_text, model=None, client=None):
    """
    Returns a dict like:
        {"correctness": 4, "completeness": 3, "tone": 5, "professionalism": 4,
         "reason": "...", "score_0_1": 0.8}
    or None if the judge is unavailable/fails for this item.
    """
    if client is None:
        if not os.environ.get("GROQ_API_KEY"):
            return None
        try:
            from groq import Groq
            client = Groq(max_retries=0)  # retries handled in _create_with_backoff
        except Exception:
            return None

    user_msg = (
        f"Customer email:\nSubject: {email['subject']}\n{email['body']}\n\n"
        f"Required facts/asks the reply must cover: {email['key_points']}\n\n"
        f"Generated reply:\n{reply_text}"
    )

    try:
        resp = _create_with_backoff(
            client,
            model=model or DEFAULT_MODEL,
            temperature=0,
            # Headroom for gpt-oss reasoning tokens: too tight a cap can leave
            # no room for the JSON verdict, which would drop this item to
            # heuristics-only. 600 comfortably covers reasoning + the JSON.
            max_tokens=600,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw = resp.choices[0].message.content
        parsed = _extract_json(raw)
        if not parsed:
            return None
        for k in ("correctness", "completeness", "tone", "professionalism"):
            if k not in parsed or not isinstance(parsed[k], (int, float)):
                return None
        avg = (parsed["correctness"] + parsed["completeness"] +
               parsed["tone"] + parsed["professionalism"]) / 4
        parsed["score_0_1"] = round((avg - 1) / 4, 3)  # map 1-5 -> 0-1
        return parsed
    except Exception:
        return None
