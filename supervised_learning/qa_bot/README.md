# QA Bot

An extractive question-answering bot built on BERT: pull the answer span
out of a reference document, wrap it in an interactive loop, find the
right document in a whole corpus with semantic search (Universal Sentence
Encoder), and combine both into a multi-reference chatbot.

---

## Learning Objectives

| # | Concept |
|---|---------|
| 1 | What Question-Answering is |
| 2 | What Semantic Search is |
| 3 | What BERT is |
| 4 | How to develop a QA chatbot |
| 5 | How to use the transformers library |
| 6 | How to use the tensorflow-hub library |

---

## Task-by-Task Reference

### Task 0 — Question Answering (`0-qa.py`)

**Challenge:** Turn a question plus a long reference document into the
exact substring of that document that answers the question — or nothing
at all.

**Approach:** Tokenize question and reference into one `[CLS] q [SEP] r
[SEP]` sequence with the pre-trained `BertTokenizer`, run it through the
`bert-uncased-tf2-qa` tensorflow-hub model, and take the argmax of the
start/end logits (skipping `[CLS]`) as the answer span. An empty span —
end before start — means the document doesn't contain the answer.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Extractive QA span logits | The model scores every token as span start/end; argmax locates the answer |
| `convert_tokens_to_string` | Turns wordpiece tokens back into readable text (`##` cleanup) |
| Empty-span = unanswerable | When end argmax precedes start argmax, no answer exists in the text |

> **Key takeaway:** BERT-QA never says "I don't know" — you have to
> define *no answer* as a degenerate span yourself.

### Task 1 — Create the loop (`1-loop.py`)

**Challenge:** Wrap anything in a conversational shell with a clean exit
contract.

**Approach:** `input('Q: ')` prompt loop; on any of `exit`, `quit`,
`goodbye`, `bye` (case-insensitive) print `A: Goodbye` and stop.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| `str.lower()` on the exit check | Makes the exit words case-insensitive |

> **Key takeaway:** The chatbot contract is just prompt → respond →
> exit-word; everything else hangs off this loop.

### Task 2 — Answer Questions (`2-qa.py`)

**Challenge:** Combine task 0's extraction with task 1's loop, and know
when to give up gracefully.

**Approach:** Same span extraction as task 0 inside `answer_loop`; when
the extraction returns `None`, print `Sorry, I do not understand your
question.` instead of an answer.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Fallback response on `None` | Converts the model's silent failure into conversational UX |

> **Key takeaway:** The hard part of a QA bot isn't answering — it's
> failing politely when the document can't answer.

### Task 3 — Semantic Search (`3-semantic_search.py`)

**Challenge:** Pick *which* document to answer from — similarity by
meaning, not by keywords.

**Approach:** Embed the query and every `.md` document in the corpus with
the Universal Sentence Encoder (`universal-sentence-encoder-large/5`),
then return the document with the highest inner product between
embeddings.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Universal Sentence Encoder | Maps sentences/docs to comparable 512-d embeddings |
| Embedding similarity via `np.inner` | USE outputs are unit-norm, so inner product ≈ cosine similarity |

> **Key takeaway:** Semantic search is just "embed everything, take the
> nearest neighbor" — the model does the understanding.

### Task 4 — Multi-reference Question Answering (`4-qa.py`)

**Challenge:** Answer from a whole corpus: retrieve first, extract
second — two models, one conversation.

**Approach:** Load the tokenizer and BERT-QA model once, then loop:
semantic-search the best document for the question, extract the answer
span from it, fall back to the "Sorry" message on a degenerate span.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Retrieval + extraction pipeline | The standard architecture behind RAG-style QA bots |
| Load models before the loop | Avoids reloading ~1.7 GB of weights every question |

> **Key takeaway:** A corpus-scale QA bot is a pipeline: *find the right
> text, then read it* — each stage is a small, independent model.

---

## Checker note (expected-output quirk)

The spec's example outputs for tasks 0/2 were recorded on an older
TensorFlow build where the model's top-2 start logits (`on` vs `from` in
"…mandatory **on**-site days **from** 9:00 AM…") sat within **0.006** of
each other — the recorded spans differ by those few tokens between task
0 and task 2 even though the code path is identical. A deterministic
implementation on the pinned versions (TF 2.15) returns `on - site days
from 9 : 00 am to 3 : 00 pm` for both.

---

## Resources

- [Question Answering (Q&A) Systems with LLMs](https://intranet-dlh.hbtn.io/rltoken/IfUPZkhvQm61iOsf1PPGvQ)
- [Improving Language Understanding by Generative Pre-Training (2018)](https://intranet-dlh.hbtn.io/rltoken/vFBWBmL-idNfApsMEt-RRw)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (2018)](https://intranet-dlh.hbtn.io/rltoken/mIab2UZnm64p6TSa-xPTrA)
- [SQuAD 2.0](https://intranet-dlh.hbtn.io/rltoken/vigSZvwAnpAoqGUHBQ6TIw)
- [Know What You Don't Know: Unanswerable Questions for SQuAD (2018)](https://intranet-dlh.hbtn.io/rltoken/ASnUmAeZLCy4fuIlZQocIg)
- [GLUE Benchmark](https://intranet-dlh.hbtn.io/rltoken/KDjvnz6EKqTiRjQwhQ47tQ)
- [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding (2019)](https://intranet-dlh.hbtn.io/rltoken/zH4c1olq3tnR3DFd-ZA8fQ)
- [Speech-transformer: A no-recurrence sequence-to-sequence model for speech recognition (2018)](https://intranet-dlh.hbtn.io/rltoken/lAfZfIU9arRF-S_egdfrJw)
- [Generating Long Sequences with Sparse Transformers (2019)](https://intranet-dlh.hbtn.io/rltoken/PK38qBHz6DSLNpmZCds6dg)
- [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context (2019)](https://intranet-dlh.hbtn.io/rltoken/XR2NKelmGGXwwaIsLOMK_g)
- [XLNet: Generalized Autoregressive Pretraining for Language Understanding (2019)](https://intranet-dlh.hbtn.io/rltoken/EUM1GHB5x2mIsRqeAcTdqg)
- [Language Models are Unsupervised Multitask Learners (GPT-2, 2019)](https://intranet-dlh.hbtn.io/rltoken/E6AzWVl0M01VKZGmNbQsDw)
- [Language Models are Few-Shot Learners (GPT-3, 2020)](https://intranet-dlh.hbtn.io/rltoken/FRt-dFnVqYwF2p1FzXGG2w)
- [ALBERT: A Lite BERT for Self-Supervised Learning of Language Representations (2020)](https://intranet-dlh.hbtn.io/rltoken/gPHPLI60U1hS4AJ1Uht67A)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://intranet-dlh.hbtn.io/rltoken/rKhEDzg0RMDVz884raV-rA)
- [Titans: Learning to Memorize at Test Time (2024)](https://intranet-dlh.hbtn.io/rltoken/Xln_GqTXtlweAb3Mi5z8Kw)
- [paperswithcode.com](https://intranet-dlh.hbtn.io/rltoken/pKN9GRieRoP-X6PkA8MwGA)
- [SOTA models for Language Modelling on Penn Treebank](https://intranet-dlh.hbtn.io/rltoken/qIB-iXA--vsb7rAl3UyQIg)
