# Resources — QA Bot

Ingested 2026-12-09 from the intranet project page (2361). All 18
rltoken links resolved in the authenticated Playwright context; labels
matched destinations. Summaries are own words, no verbatim longer than
one sentence. Status markers: `summary` = page content reviewed;
`gist` = destination verified but page not fetched. Two PDFs are
intranet S3 uploads with signed URLs (expire in 24 h) — the stable
rltoken link is listed for those.

## Read or watch

- **Question Answering (Q&A) Systems with LLMs** (whyLabs learning
  center, archived)
  https://web.archive.org/web/20250618142514/https://whylabs.ai/learning-center/llm-use-cases/question-answering-q-a-systems-with-llms
  Date: 2026-12-09 · status: gist — landscape of modern QA systems and
  where extractive QA fits.

- **Improving Language Understanding by Generative Pre-Training**
  (Radford et al., 2018 — GPT-1)
  https://intranet-dlh.hbtn.io/rltoken/vFBWBmL-idNfApsMEt-RRw
  Date: 2026-12-09 · status: gist — the pre-train-then-fine-tune recipe
  the whole project's model lineage comes from.

- **BERT: Pre-training of Deep Bidirectional Transformers for Language
  Understanding** (Devlin et al., 2018)
  https://arxiv.org/pdf/1810.04805
  Date: 2026-12-09 · status: gist — masked-language-model pretraining;
  the architecture behind the QA model used in tasks 0–4.

- **SQuAD 2.0** (Rajpurkar et al.)
  https://rajpurkar.github.io/SQuAD-explorer/
  Date: 2026-12-09 · status: summary — the reading-comprehension benchmark
  the QA model is fine-tuned on; its unanswerable questions motivate the
  empty-span convention.

- **Know What You Don't Know: Unanswerable Questions for SQuAD**
  (2018) — https://arxiv.org/pdf/1806.03822
  Date: 2026-12-09 · status: gist — how models detect that no answer
  exists in the passage.

- **GLUE Benchmark** — https://gluebenchmark.com/ · Date: 2026-12-09 · status: summary — the multi-task NLU leaderboard that established BERT-era evaluation.
- **GLUE: A Multi-Task Benchmark and Analysis Platform for Natural
  Language Understanding** (2019) — https://openreview.net/challenge?redirect=%2Fpdf%3Fid%3DrJ4km2R5t7
  Date: 2026-12-09 · status: gist — the paper behind the benchmark.

- **Speech-transformer: A no-recurrence sequence-to-sequence model for
  speech recognition** (2018)
  https://houwx.net/files/papers/others/2018_icassp_speech_transformer.pdf
  Date: 2026-12-09 · status: gist — transformer applied outside text.

## More recent papers in NLP

- **Generating Long Sequences with Sparse Transformers** (2019) — https://arxiv.org/pdf/1904.10509 · Date: 2026-12-09 · status: gist — sparse attention patterns for long contexts.
- **Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context** (2019) — https://arxiv.org/pdf/1901.02860 · Date: 2026-12-09 · status: gist — recurrence across segments to extend context.
- **XLNet: Generalized Autoregressive Pretraining for Language Understanding** (2019) — https://arxiv.org/pdf/1906.08237 · Date: 2026-12-09 · status: gist — permutation-language-model pretraining alternative to BERT.
- **Language Models are Unsupervised Multitask Learners (GPT-2, 2019)** — https://intranet-dlh.hbtn.io/rltoken/E6AzWVl0M01VKZGmNbQsDw · Date: 2026-12-09 · status: gist — scale as a path to zero-shot task behavior.
- **Language Models are Few-Shot Learners (GPT-3, 2020)** — https://arxiv.org/pdf/2005.14165 · Date: 2026-12-09 · status: gist — in-context learning via prompting.
- **ALBERT: A Lite BERT for Self-Supervised Learning of Language Representations** (2020) — https://arxiv.org/pdf/1909.11942 · Date: 2026-12-09 · status: gist — parameter-sharing tricks to shrink BERT.
- **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** — https://arxiv.org/pdf/2312.00752 · Date: 2026-12-09 · status: gist — state-space models as a transformer alternative.
- **Titans: Learning to Memorize at Test Time** (2024) — https://arxiv.org/pdf/2501.00663 · Date: 2026-12-09 · status: gist — test-time memory modules on top of sequence models.

## References

- **paperswithcode.com** — https://github.com/paperswithcode · Date: 2026-12-09 · status: summary — the paper/code/leaderboard hub the spec points to for keeping current.
- **SOTA Language Modelling on Penn Treebank** — https://github.com/paperswithcodesota/language-modelling-on-penn-treebank-word · Date: 2026-12-09 · status: gist — example of a tracked state-of-the-art ranking.

## Models used by the tasks

- `bert-uncased-tf2-qa` (tensorflow-hub, `see--/bert-uncased-tf2-qa/1`) —
  extractive QA head; start/end span logits over the input sequence.
- `bert-large-uncased-whole-word-masking-finetuned-squad`
  (transformers `BertTokenizer`) — wordpiece tokenization matching the
  model's vocabulary.
- `universal-sentence-encoder-large/5` (tensorflow-hub) — 512-d sentence
  embeddings for semantic search in tasks 3–4.

## NotebookLM mirror

- **DS-PT 2361 QA Bot**
  https://notebook.google.com/notebook/52a15974-f5dc-46e9-b572-a4fa75112b4b
  (ID `52a15974-f5dc-46e9-b572-a4fa75112b4b`) ↔ intranet project **2361**.
  Created 2026-12-09 with the 18 spec sources above (expiring S3 PDFs
  swapped for their canonical OpenAI CDN copies) plus the project
  `README.md` uploaded as a source (19 sources).
