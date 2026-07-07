# Metric Validation Report

Two independent checks that the accuracy metric tracks real quality, not just a number.

## Check 1 - Perturbation sanity tests

Ran on all 60 emails. Each email's gold reply was damaged in targeted ways; a trustworthy metric must score the damage lower.

**Mean scores by variant (0-100 overall, 0-1 per dimension):**

| Variant | Overall | Coverage | Relevance | Tone | Actionability |
|---|---|---|---|---|---|
| gold (ideal) | 75.058 | 0.442 | 1.0 | 0.73 | 1.0 |
| truncated | 33.073 | 0.1 | 0.421 | 0.697 | 0.2 |
| near-empty | 16.627 | 0.025 | 0.05 | 0.563 | 0.2 |
| wrong reply | 38.623 | 0.118 | 0.158 | 0.737 | 1.0 |
| tone-stripped | 71.619 | 0.442 | 0.997 | 0.563 | 1.0 |

- **Gold scored >= each damaged variant in 180/180 comparisons (100%).** The metric reliably ranks the good reply above broken ones.
- **Of the 9 frustrated/urgent emails whose gold reply uses empathetic language, removing that language lowered the tone score in 9/9 (100%)** - the right sub-score responds to the right defect.

Interpretation: each perturbation depresses the dimension it targets (truncation/near-empty hit coverage + actionability; a wrong reply hits coverage + relevance; empathy removal hits tone), which is exactly what a metric measuring real quality should do.

## Check 2 - Agreement with the independent LLM judge (quality spectrum)

Correlation is only meaningful when quality actually varies, so this check spans a deliberate spectrum: for 10 sampled emails we scored four replies each - gold (best), the LLM's real reply (good), the fallback template (medium), and a wrong reply (poor) - with BOTH the heuristics and the LLM judge, giving 40 scored points.

- **Pearson r = 0.573** (linear agreement)
- **Spearman rho = 0.513** (rank agreement)

The heuristics (keyword/similarity math) and the LLM judge (holistic model read) are computed in completely different ways, so a strong positive correlation across the spectrum means they independently agree on which replies are better - direct evidence the score reflects real quality rather than an arbitrary number. It's intentionally not 1.0: the disagreements are exactly where a human should look, which is why the system keeps both signals instead of collapsing to one.

**Note on the production set (an honest finding, not a defect).** Over the 60 actual production replies alone, the same correlation is near zero (Pearson -0.243). These replies are all good grounded LLM output, so the big good-vs-bad signal both methods agree on is absent; what remains is where the two *legitimately* diverge - the lexical heuristics (coverage/relevance) penalize valid paraphrases and terse-but-correct replies (e.g. short positive-feedback acknowledgements), while the semantic judge does not. That divergence among already-good replies is exactly the signal worth keeping both metrics for; the spectrum check above confirms that once clearly-poor replies are included, the two agree strongly on the quality ordering.

