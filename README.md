# AI Suggested-Response System for Customer Support Email

Given an incoming customer-support email, this system **generates a suggested
reply** using a generative LLM grounded in a dataset of past emails and their
replies — and then **measures how good each generated reply actually is, and
why**, with a transparent, validated accuracy metric.

The bulk of the design effort went into the **evaluation system** (Part 3),
because "how do you know a suggested reply is good?" is the hard and
interesting question here — exact-match is meaningless for free-text replies,
and a single opaque quality score isn't trustworthy or debuggable.

```
data/            synthetic dataset + the script that generates it
generator/       Gen-AI reply generator (retrieval-grounded LLM + deterministic fallback)
evaluation/      accuracy system: per-response + aggregate scoring, LLM judge, metric validation
semantic.py      optional sentence-embedding backend (semantic retrieval + relevance)
demo.py          single-email walkthrough: incoming -> retrieve -> reply -> scores
tests/           smoke tests for the core invariants (leave-one-out, discrimination, ...)
run_pipeline.sh  runs all four steps in order
```

> **Repository:** _<https://github.com/Technmad/email-reply-ai>_

---

## Table of contents

1. [Quickstart](#quickstart)
2. [System architecture](#system-architecture)
3. [Part 1 — The dataset](#part-1--the-dataset)
4. [Part 2 — The Gen-AI reply generator](#part-2--the-gen-ai-reply-generator)
5. [Part 3 — The accuracy / evaluation system (the core)](#part-3--the-accuracy--evaluation-system-the-core)
6. [Results snapshot](#results-snapshot)
7. [Design decisions & trade-offs](#design-decisions--trade-offs)
8. [Operational notes (rate limits, robustness)](#operational-notes)
9. [How AI tools were used](#how-ai-tools-were-used)
10. [Limitations & possible extensions](#limitations--possible-extensions)

---

## Quickstart

The pipeline runs **end-to-end with zero setup** — with no API key it uses a
deterministic fallback generator and the four offline heuristic metrics, so a
reviewer can see the whole thing work immediately. Add a free Groq key to get
real Gen-AI replies plus the LLM-as-judge evaluation dimension.

### macOS / Linux

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional but recommended: get real Gen-AI replies + the LLM judge.
# Groq is free (https://console.groq.com/keys). Copy the example env file
# and paste your key in; .env is loaded automatically via python-dotenv.
cp .env.example .env         # then edit .env and add GROQ_API_KEY

./run_pipeline.sh            # dataset -> generate -> evaluate -> validate
```

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env  # then edit .env and add GROQ_API_KEY

# run_pipeline.sh needs a POSIX shell (Git Bash/WSL); on plain PowerShell
# run the four steps directly:
python data\generate_dataset.py
python generator\generate_replies.py
python evaluation\evaluate.py
python evaluation\validate_metric.py
```

Windows notes: use `py`, not `python3` (the latter triggers the Microsoft
Store stub); activate from `.venv\Scripts\`, not `.venv/bin/`; if
`Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser
RemoteSigned` once.

### See one example fast, or run the tests

```bash
python demo.py                 # one email: incoming -> retrieved -> reply -> scores
python demo.py --id EM-002     # pick a specific dataset email
python tests/test_smoke.py     # fast, offline invariant checks (leave-one-out, etc.)
```

### What it produces

| File | Contents |
|---|---|
| `data/dataset.json` | 60 synthetic support emails, each with ground-truth `gold_reply` + `key_points` |
| `generator/replies.json` | one generated reply per email, plus which past emails grounded it |
| `evaluation/scores.json` | per-response scores across every dimension + aggregate stats |
| `evaluation/report.md` | human-readable summary: averages, per-category, worst responses |
| `evaluation/validation_report.md` | evidence that the metric tracks real quality (Part 3.4) |

### Provider selection

`generate_replies.py` picks automatically (override with `--provider`):
`GROQ_API_KEY` set → **Groq**; else `ANTHROPIC_API_KEY` set → **Anthropic
(Claude)**; else → **deterministic fallback**. The same `GROQ_API_KEY` also
powers the LLM judge — one free key, two uses.

---

## System architecture

```
                        INCOMING EMAIL
                              │
                              ▼
        ┌─────────────────────────────────────────────┐
        │  RETRIEVAL  (generator/generate_replies.py)   │
        │                                               │
        │  Embed email; find k most similar PAST        │
        │  emails by cosine similarity.                 │
        │    • semantic backend: all-MiniLM-L6-v2       │
        │      (local, free)  ── falls back to ──▶      │
        │    • lexical backend: TF-IDF (scikit-learn)   │
        │  LEAVE-ONE-OUT: never returns the query's     │
        │  own entry (no gold-reply leakage).           │
        └───────────────────────┬───────────────────────┘
                    k (email → reply) example pairs
                                │
                                ▼
        ┌─────────────────────────────────────────────┐
        │  GENERATION  (LLM, multi-turn few-shot)       │
        │                                               │
        │  [system]  role + guidelines                  │
        │  [user]    example email 1                    │
        │  [asst]    reply we sent 1                    │
        │  [user]    example email 2                    │
        │  [asst]    reply we sent 2                    │
        │  [user]  ← THE ACTUAL INCOMING EMAIL          │
        │                                               │
        │  Groq / Claude  (temp 0.4) ── falls back ──▶  │
        │  deterministic template (no key needed)       │
        └───────────────────────┬───────────────────────┘
                        generated reply
                                │
                                ▼
        ┌───────────────────────────────────────────────────────────┐
        │  EVALUATION  (evaluation/evaluate.py)                       │
        │                                                             │
        │  Coverage 35/25%   Relevance 30/20%   Tone 20/15%           │
        │  (vs key_points)   (semantic cosine    (contextual to       │
        │                     └ TF-IDF fallback)  customer tone)      │
        │  Actionability 15/10%     + LLM-as-judge 30% (optional,     │
        │  (next step + length)       different/larger model)         │
        │                                                             │
        │            └──────────► weighted 0–100 composite            │
        └───────────────────────┬───────────────────────────────────┘
                                │
             ┌──────────────────┴───────────────────┐
             ▼                                       ▼
   per_response + aggregate                metric VALIDATION
   (scores.json, report.md)                (validate_metric.py):
                                           perturbation + spectrum
                                           correlation → validation_report.md
```

(Weights shown as *no-judge / with-judge*. Every "falls back to" path is what
keeps the system runnable with zero setup.)

---

## Part 1 — The dataset

**Where it comes from:** `data/generate_dataset.py` synthesizes 60 customer
emails across 10 support categories — refunds, shipping delays, billing,
account access, product defects, cancellations, technical support, general
inquiries, positive feedback, and feature requests — with a fixed random seed
for reproducibility. Each email gets randomized entities (customer name, order
ID, SKU, dollar amount, date) and one of four customer tones (frustrated /
polite / confused / urgent).

**Every email ships with its ground truth**, which is what makes measurement
possible:

- **`gold_reply`** — a hand-authored ideal reply (the reference answer).
- **`key_points`** — the explicit list of facts/asks a correct reply *must*
  address (e.g. "reference order ORD-87397", "state refund amount $89.00",
  "give refund timeline").

**Why synthetic-by-script rather than a scraped/public corpus — and why that's
honest, not a shortcut:**

- **No copyright or PII risk** in a public repo. Real support inboxes are full
  of personal data; a public challenge repo shouldn't contain it.
- **We own the ground truth.** Measuring reply *correctness* (not just
  fluency) requires both a reference answer and an explicit "must address"
  list per email. That doesn't exist in raw scraped email; here it's authored
  deliberately alongside each email, so the evaluation has something real to
  check against.
- **Controlled but real variance.** A fixed seed makes runs reproducible, but
  entities, tone, and category genuinely vary — so the generator can't win by
  memorizing one canned answer per category, and the evaluator is exercised
  across easy and hard cases.
- **Representativeness (and its honest limits):** the categories, tones, and
  "must-address facts" mirror the real structure of transactional support
  email, which is what the metric needs to be exercised on. It does **not**
  capture the full messiness of real inboxes (typos, multi-issue threads,
  attachments, non-English) — see [Limitations](#limitations--possible-extensions).

---

## Part 2 — The Gen-AI reply generator

`generator/generate_replies.py` takes each incoming email and produces a
suggested reply with a generative LLM (not a classifier).

### Grounding in the dataset: retrieval-augmented few-shot (lightweight RAG)

The generator **learns from past emails** rather than answering from a generic
prompt. For each incoming email it retrieves the *k* most similar prior emails
(cosine over subject + body, default `--shots 2`) and supplies those
`(past email → reply we actually sent)` pairs to the model as **multi-turn
few-shot demonstrations**. The model sees how emails of the same shape were
really handled, which anchors style, structure, and level of detail to the
dataset.

**Retrieval backend (`--retrieval auto|semantic|tfidf`).** By default the
retriever uses **semantic** sentence-embedding similarity (`all-MiniLM-L6-v2`,
local and free) so it finds emails that are *about the same thing* even when
they share few words; if `sentence-transformers` isn't installed it
automatically falls back to lexical **TF-IDF**. Either way the pipeline runs.

**Multi-turn few-shot format.** Retrieved examples are passed as genuine
alternating `user` (past email) / `assistant` (reply we sent) turns, ending
with the real incoming email as the final user turn — not concatenated into one
text blob. This matches how chat models are trained to consume examples, so
they imitate the reply turns more faithfully.

- **Why retrieval few-shot over the alternatives:**
  - *vs. fine-tuning:* with only 60 examples, fine-tuning would overfit, and
    it's far heavier to run/reproduce for a reviewer. Retrieval needs no
    training step.
  - *vs. pure zero-shot:* zero-shot ignores the dataset entirely, which
    doesn't satisfy "ground the generation in your data" and gives up the
    style/format signal the past replies carry.
  - Retrieval-augmented few-shot is the sweet spot: it genuinely uses the
    data, is cheap and reproducible, and is **fully inspectable** — every
    generated reply records its `example_ids` and `retrieval` backend, so you
    can see exactly what it learned from.
- **⚠️ Leave-one-out (no leakage):** retrieval **never returns the query
  email's own entry**, so the model never sees the gold reply it will be
  scored against. Without this, evaluation scores would be meaninglessly
  inflated. Enforced in `build_retriever` and asserted in `tests/`.
- **Ablation toggle:** `--grounding zero-shot` disables retrieval so you can
  measure the lift few-shot grounding provides using the evaluator in Part 3.

```bash
python3 generator/generate_replies.py --grounding fewshot --shots 3    # RAG (default)
python3 generator/generate_replies.py --grounding zero-shot            # ablation
python3 generator/generate_replies.py --retrieval tfidf                # force lexical retrieval
```

### Providers

- **Groq** (default when `GROQ_API_KEY` is set): free, fast LPU inference,
  OpenAI-compatible. Default model `openai/gpt-oss-20b` (`GROQ_MODEL` to
  override). The recommended way to run this repo.
- **Anthropic / Claude** (when `ANTHROPIC_API_KEY` is set and Groq isn't):
  same prompt, model via `--model`. Both LLM providers share one system
  prompt, so switching them is an apples-to-apples comparison.
- **Deterministic fallback** (no key): regex-extracts order/amount/date,
  keyword-matches the category, detects tone, fills a template. It exists
  **only** so the pipeline runs end-to-end with zero setup. It is intentionally
  simple and *not* the real system — and its lower scores are a useful sanity
  check that the evaluator has real discriminating power (Part 3.4).

### Robustness

The generator is defensive so a long run over a flaky free tier still finishes
cleanly (details in [Operational notes](#operational-notes)): automatic
rate-limit backoff, retries on empty/truncated model output, and a per-email
fallback to the template if a live call ultimately fails — one bad email never
crashes the run.

---

## Part 3 — The accuracy / evaluation system (the core)

This is where most of the thinking went. It answers: **for a generated reply,
how good is it, and why?**

### 3.1 What does "accurate" even mean for a suggested reply?

Exact-match against the gold reply is the wrong target — there are many
equally-good ways to word a correct reply, so string equality would punish
good replies and reward nothing useful. For support email, a reply is "good"
when it is **correct and complete** (addresses the specific facts/asks the
customer raised), **appropriate in tone** (empathetic when the customer is
upset), and **actionable** (says what happens next). These are *independent*
axes: a reply can be fluent but miss the actual request, factually complete but
cold, or accurate but with no next step. So a single opaque score can't
capture "how good" — and worse, it can't tell you *why*, which is what you need
to improve a generator.

### 3.2 The metric: independently-motivated dimensions, fixed documented weights

`evaluation/evaluate.py` scores four heuristic dimensions (always on — free,
offline, auditable) and folds in an optional fifth LLM-judge signal, combining
them into a 0–100 overall score with fixed, documented weights.

| Dimension | Weight (no judge) | Weight (with judge) | What it checks | Why it's the right signal |
|---|---|---|---|---|
| **Coverage** | 35% | 25% | Fraction of the email's `key_points` (order #s, amounts, explicit asks) the reply actually addresses | The #1 failure mode in support is a reply that reads well but ignores what was asked. Checked against explicit ground truth, not a proxy. |
| **Relevance** | 30% | 20% | Similarity between the reply and the human `gold_reply` — **semantic** sentence-embedding cosine (`all-MiniLM-L6-v2`) when available, else lexical TF-IDF | Approximates alignment with what a good agent would say. Semantic similarity credits valid *paraphrases* (same meaning, different words) that lexical overlap misses; the TF-IDF fallback keeps it runnable with zero setup. The scores report which backend was used. |
| **Tone** | 20% | 15% | Empathetic/de-escalating language, required specifically when the customer is frustrated/urgent | Being correct but cold to an angry customer is a real failure — graded *contextually* against the customer's tone. |
| **Actionability** | 15% | 10% | Concrete next step present, and reasonable length | A correct reply that never says what happens next still creates a follow-up ticket. |

**Why these weights:** front-loaded on **coverage and relevance** because
factual correctness matters more than politeness for a metric meant to catch
bad AI replies *before* they reach a customer — a warm reply that's wrong is
worse than a plain reply that's right.

**5th dimension — LLM-as-judge (30% when enabled):** if `GROQ_API_KEY` is set,
`evaluation/llm_judge.py` sends each (email, reply) pair to a Groq-hosted model
with a 4-criterion rubric (correctness, completeness, tone, professionalism,
1–5 each) and folds the average in as a fifth signal.

- **Why add it:** the heuristics are fast and debuggable but structurally can't
  catch everything — e.g. a reply that hits the right keywords but is subtly
  wrong, or is complete but reads awkwardly. A holistic model read catches a
  different *class* of failure than keyword/similarity checks.
- **Why it doesn't grade its own homework:** the judge defaults to a
  **different, larger** model (`openai/gpt-oss-120b`) than the generator's
  default (`openai/gpt-oss-20b`), so it isn't rating its own style. If you
  switch the generator to Claude, the judge still runs on Groq — never grading
  its own output either way.
- **Addition, not replacement:** the four heuristics still run and are still
  shown, so you can always see whether a low score came from a specific,
  checkable issue (missing key point, tone mismatch) or a holistic judgment.

**Why not DeepEval / RAGAS:** those frameworks are solid but default to an
OpenAI backend; routing them through Groq means implementing their custom-model
interface — extra dependency weight and surface area with no benefit over a
fully-inspectable rubric prompt here.

### 3.3 Reporting: per-response and overall

- **Per response** (`scores.json`): every sub-score (coverage/relevance/tone/
  actionability/judge) plus the 0–100 overall, the mode/grounding used, and the
  judge's one-sentence reason.
- **Overall** (`report.md`): the aggregate 0–100 average, per-dimension
  averages, a **per-category breakdown** (where is the generator weak?), and
  the **lowest-scoring responses** surfaced for review with the judge's reason.

Auditability is the point: every number is traceable to a cause. "58/100"
alone doesn't tell you what to fix; the breakdown does. (This is literally how
a real bug was caught during development — the fallback generator's category
detector matched `"cancel"` inside `"noise-cancelling"`, which showed up as an
anomalous low score and was traced and fixed.)

### 3.4 Validating the metric — does it measure real quality, or just a number?

A score is only trustworthy if it *moves with real quality*.
`evaluation/validate_metric.py` demonstrates this with two independent,
quantitative checks (writes `evaluation/validation_report.md`):

**Check 1 — Perturbation sanity tests (always runs, fully offline).** We take
each email's gold reply (known-good) and deliberately damage it in targeted
ways, then confirm the score drops *and the right sub-dimension reacts*:

| Variant | Mean overall (/100) | Proves |
|---|---|---|
| gold (ideal) | ~75 | upper baseline |
| truncated (first 8 words) | ~33 | coverage + actionability collapse |
| near-empty ("Thanks.") | ~17 | everything collapses |
| wrong reply (another email's gold) | ~39 | coverage + relevance collapse |

Result: **gold outscored every damaged variant in 180/180 comparisons (100%)**,
and removing empathy language from frustrated/urgent replies lowered the tone
score in **9/9 applicable cases (100%)**. This is the strongest evidence
because it needs no external model and no human labels: the ground truth is
simply "a broken reply must score lower," and the *targeted* dimension reacts
to the *targeted* damage.

**Check 2 — Agreement with the independent LLM judge, across a quality
spectrum (runs when `GROQ_API_KEY` is set).** The heuristics (keyword/
similarity math) and the judge (holistic model read) share no code, so if both
track real quality they should *rank replies the same way*. Correlation only
means something when quality varies, so instead of correlating over the
uniformly-good production set, this check builds a deliberate spectrum: for a
sample of emails it scores four replies each — **gold → real LLM reply →
fallback template → wrong reply** — with both methods, then correlates.

Result: **Pearson r ≈ 0.57, Spearman ρ ≈ 0.51** across the spectrum — a solid
positive agreement between two totally independent methods. It's intentionally
not 1.0: the disagreements are exactly the cases worth a human's eyes, which is
why the system keeps both signals.

> **Honesty note (reported in `validation_report.md`):** over the 60
> *production* replies alone, this correlation is near-zero — **not a defect**.
> Those replies are all good grounded LLM output, so the big good-vs-bad signal
> both methods agree on is absent; what's left is where they *legitimately*
> diverge — the lexical heuristics penalize valid paraphrases and terse-but-
> correct replies (e.g. short positive-feedback acknowledgements) while the
> semantic judge does not. That divergence among already-good replies is
> exactly why both signals are worth keeping, and the spectrum check confirms
> they agree strongly once clearly-poor replies are included.

---

## Results snapshot

A representative full run (Groq `gpt-oss-20b`, few-shot grounding, judge on).
Exact numbers vary slightly per run (generation temperature 0.4) — see the
live `evaluation/report.md` and `evaluation/validation_report.md`.

```
Overall average: 71.2 / 100   (LLM judge enabled, 0 judge failures)

Dimension averages:
  Coverage 0.46   Relevance 0.49   Tone 0.81   Actionability 0.99   LLM-judge 0.93

Metric validation:
  Check 1 (perturbation):  gold > damaged in 180/180 (100%); tone caught 9/9
  Check 2 (spectrum corr): Pearson 0.57, Spearman 0.51 over 40 points
```

Two honest reads of these numbers: (1) the **judge rates the grounded replies
highly (~0.93)** while the **lexical heuristics are stricter (~0.46–0.49)** —
that gap is the lexical-vs-semantic divergence discussed in 3.4, not a bug;
(2) the lowest-scoring category is `positive_feedback` (~55/100) even though
the judge's own comments on those replies are positive — their gold replies are
short and the reply legitimately paraphrases, so the lexical dimensions score
low. That's exactly the kind of insight an auditable, per-dimension metric is
supposed to surface, and it's visible directly in the per-category breakdown.

---

## Design decisions & trade-offs

| Decision | Chosen | Rejected alternative | Why |
|---|---|---|---|
| Dataset source | Synthetic by script, with ground truth | Scraped/public corpus | No PII/copyright; owning `gold_reply` + `key_points` is what enables correctness measurement |
| Grounding | Retrieval few-shot (leave-one-out) | Fine-tuning / zero-shot | Genuinely uses the data, no training step, reproducible, inspectable; avoids leakage |
| Retrieval + relevance backend | Semantic embeddings (`all-MiniLM-L6-v2`, local), **auto-fallback to TF-IDF** | Hosted embedding API / TF-IDF only | Local model is free/offline and credits paraphrases; the fallback preserves the zero-setup guarantee when the dep isn't installed |
| Embedding model | `all-MiniLM-L6-v2` (local) | `roberta-large` BERTScore / OpenAI embeddings | One small model powers both retrieval and relevance; ~90MB vs 1.4GB, no API cost |
| Few-shot format | Multi-turn user/assistant | Single concatenated blob | Matches how chat models consume examples; more faithful imitation |
| Quality metric shape | Multi-dimensional + weighted | Single opaque score | Debuggable and auditable — tells you *why*, not just a number |
| LLM judge | Added as 5th signal, larger model | Judge-only, or none | Catches holistic failures the heuristics can't; different model avoids self-grading |
| Validation | Perturbation + spectrum correlation | Trusting the number | Proves the metric tracks real quality, not noise |

---

## Operational notes

**Rate limits (Groq free tier).** The free tier caps ~8,000 tokens/min, so a
60-email run (plus judge) will hit `429 rate_limit_exceeded`. The system
handles this automatically and never loses a response:

- Both the generator and the judge **own their retry loop** (SDK
  `max_retries=0`), honoring the server's suggested `retry-after` and logging
  each wait. Set `LLM_REQUEST_INTERVAL=2` (seconds) to pace calls and avoid
  most 429s up front.
- The generator also retries **empty or truncated** completions — `gpt-oss`
  reasoning models occasionally spend their token budget on reasoning and
  return no/partial content; a retry gets a clean reply, and only a persistent
  failure falls back to the template.

**Cross-platform.** All file I/O is UTF-8 explicit (LLM output contains
non-ASCII characters that crash the Windows default cp1252 codec otherwise).

---

## How AI tools were used

This solution was built with **Claude (Anthropic)** as a pair-programming and
code-generation tool throughout — architecture, dataset templates, the
generator, the evaluation metric design and its validation, and this README —
per the challenge rules permitting AI tool use. AI-generated code was reviewed,
run, and debugged iteratively; several real bugs surfaced this way (the
category-detection false match, empty/truncated `gpt-oss` completions, and a
Windows encoding crash) were traced and fixed rather than papered over.

Separately, the *system itself* uses generative AI at runtime: Groq/Claude for
reply generation, and a Groq-hosted model as the LLM-as-judge evaluation
signal.

**Stack:** Python 3, `scikit-learn` (TF-IDF/cosine fallback for relevance +
retrieval), `sentence-transformers` (semantic `all-MiniLM-L6-v2` backend), the
`groq` and `anthropic` SDKs, `python-dotenv`.

---

## Limitations & possible extensions

- **Dataset realism:** synthetic email is clean; real inboxes have typos,
  multi-issue threads, attachments, and non-English text. The metric design
  carries over, but the numbers would be lower on messier data.
- **Coverage is still lexical:** the coverage dimension matches `key_points`
  words in the reply, so it can under-credit a paraphrased acknowledgement.
  (Relevance is now semantic; coverage could move to entailment-style matching
  next.)
- **Quantify the grounding lift:** A/B the `--grounding fewshot` vs `zero-shot`
  (and `--retrieval semantic` vs `tfidf`) score distributions per category to
  measure exactly what each choice buys.
- **Stronger validation:** complement the LLM-judge correlation with a small
  human-labeled agreement study.
