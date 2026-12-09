# Natural Language Processing - Evaluation Metrics

How to score machine-generated text: the BLEU family (unigram, n-gram and
cumulative n-gram scores) built from modified precision and the brevity
penalty, set against the wider metric landscape (ROUGE, perplexity) and
validated by the project quiz.

> **Scope note:** the three coding tasks are `#advanced` (optional) and are
> included here anyway; the concept quiz is mandatory.

---

## Learning Objectives

| # | Concept |
|---|---------|
| 1 | What the applications of natural language processing are |
| 2 | What a BLEU score is |
| 3 | What a ROUGE score is |
| 4 | What perplexity is |
| 5 | When to use one evaluation metric over another |

---

## Task-by-Task Reference

### Task 0 — Unigram BLEU score (`0-uni_bleu.py`)

**Challenge:** Score a candidate sentence against several reference
translations using only single-word overlap — without letting a repeated
word inflate the score.

**Approach:** Count candidate words, clip each count to the best count
found in any single reference (modified precision), then multiply by the
brevity penalty `exp(1 - r/c)` when the candidate is shorter than its
closest-length reference.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Clipped n-gram counts | Caps matches at the reference count so repetition can't farm precision |
| Brevity penalty | Punishes candidates shorter than the closest reference instead of rewarding terse output |

> **Key takeaway:** BLEU is a *precision* metric wearing a translation
> costume — the brevity penalty is the only thing that punishes short
> output.

### Task 1 — N-gram BLEU score (`1-ngram_bleu.py`)

**Challenge:** Reward word *order*, not just word presence — "cat the mat
on" should score worse than "cat on the mat".

**Approach:** Same machinery as task 0, applied to sliding windows of
size `n`: build candidate n-gram counts, clip against the best per-reference
count, divide by total candidate n-grams, multiply by the brevity penalty.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Sliding-window n-grams | Turns adjacency into a measurable unit (`tuple(words[i:i+n])`) |
| Single-order precision | The n-gram score measures only the n-th order, no aggregation |

> **Key takeaway:** Higher n means stricter matching — precision drops
> fast with n, which is exactly why task 2 aggregates.

### Task 2 — Cumulative n-gram BLEU score (`2-cumulative_bleu.py`)

**Challenge:** Combine orders 1..n into one score without letting a lucky
high-order match mask missing lower orders (or vice versa).

**Approach:** Compute the modified precision for every order 1..n, take
their geometric mean with even weights, then apply the brevity penalty
once. A single zero precision collapses the whole score to 0 — the
geometric mean's "and" semantics.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Geometric mean of precisions | Even weighting across orders; any zero order zeroes the score |
| `exp(mean(log(p)))` | Numerically direct way to compute the geometric mean |

> **Key takeaway:** Cumulative BLEU is an "all orders must match" score —
> the geometric mean makes it conjunctive, unlike an arithmetic average.

---

## Quiz Summary (validated, 0 errors)

| # | Question | Answer(s) |
|---|----------|-----------|
| 0 | The BLEU score measures: | A model's precision |
| 1 | The ROUGE score measures: | A model's recall |
| 2 | Perplexity measures: | The branching factor of a prediction |
| 3 | The BLEU score was designed for: | Machine Translation |
| 4 | What are the shortcomings of the BLEU score? | It cannot judge grammatical accuracy; it cannot judge meaning; it does not work with languages that lack word boundaries; a higher score is not necessarily indicative of a better translation |

---

## Metric landscape (quiz frame)

- **BLEU** — precision-oriented n-gram overlap with a brevity penalty;
  born for machine translation. Can't judge grammar or meaning.
- **ROUGE** — recall-oriented overlap; born for summarization (did the
  system keep the reference's content?).
- **Perplexity** — how "surprised" a language model is by held-out text;
  interpret it as the effective branching factor of the model's
  predictions. Lower is better; only comparable within the same
  vocabulary.

---

## Resources

- [7 Applications of Deep Learning for Natural Language Processing](https://intranet-dlh.hbtn.io/rltoken/IYDIKPW-OMoU6MusXwtrIw)
- [10 Applications of Artificial Neural Networks in Natural Language Processing](https://intranet-dlh.hbtn.io/rltoken/2DOEX8NaohA50GuwdWtcGQ)
- [A Gentle Introduction to Calculating the BLEU Score for Text in Python](https://intranet-dlh.hbtn.io/rltoken/zsPawhP5ezqZDwFBc6DyYA)
- [Bleu Score](https://intranet-dlh.hbtn.io/rltoken/hPRNbFBuuRwZguNRoUpYlg)
- [Evaluating Text Output in NLP: BLEU at your own risk](https://intranet-dlh.hbtn.io/rltoken/uzRnWxjjoMCG-mxMCC5sCg)
- [ROUGE metric](https://intranet-dlh.hbtn.io/rltoken/t2YO3xg7Vk6KuFMwQDMX5Q)
- [Evaluation and Perplexity](https://intranet-dlh.hbtn.io/rltoken/iWXkSDA5Cyw4bP_Z7VeFNg)
- [Evaluation metrics](https://intranet-dlh.hbtn.io/rltoken/fB5mQNcsuxScDvGo0S9deA)
- [BLEU](https://intranet-dlh.hbtn.io/rltoken/5uK6B8SbX6SHp8t-H8NDFg)
- [ROUGE](https://intranet-dlh.hbtn.io/rltoken/izJTokzam7qDlNjlIpDwJw)
- [Perplexity](https://intranet-dlh.hbtn.io/rltoken/gilvwXepRUooBDxu-3utrA)
- [BLEU: a Method for Automatic Evaluation of Machine Translation (2002)](https://intranet-dlh.hbtn.io/rltoken/lH3nYkepKlqhOFjI1h6Fmg)
- [ROUGE: A Package for Automatic Evaluation of Summaries (2004)](https://intranet-dlh.hbtn.io/rltoken/hIWggM4NJ19XP-wAtik--g)
