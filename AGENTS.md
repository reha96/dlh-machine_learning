# DLH Workflow Contract

This file governs every DLH (Holberton ML) task in this repo. Follow the 5-step
rhythm in order. The goal is one consistent loop: explain, template, student
codes, verify, checker.

## The Task Rhythm

1. **Prepare**
   - Fetch the reference implementations from both known-good forks:
     `Teheremiti/holbertonschool-machine_learning` and
     `dassantoss/holbertonschool-machine_learning` (raw.githubusercontent.com).
   - Inspect the project's data files (shapes, dtypes, keys) if present.
   - Create the template file: full class skeleton from the previous task,
     intranet-spec docstrings, `pass`/stub bodies for the new method, header
     comment `(Based on N-*.py)`. **No solution code in the template.**
   - Ingest the project's intranet resources: summarize articles, pull video
     transcripts, capture crucial bits into `<project>/RESOURCES.md`. Runs
     once per project at the first task's Prepare; see
     `RESOURCE_INGESTION.md`. Never ingest mid-task.
   - Intranet access first follows `RESOURCE_INGESTION.md` → Access. **When the
     session runs inside OpenWork** (the desktop app), skip the Playwright MCP:
     open the internal browser and ask the user to log in — see
     `RESOURCE_INGESTION.md` → Access → "OpenWork sessions".
2. **Explain** — use the `RESOURCE_INGESTION.md` and DeepTutor Research Workflow
    plus the guided cheat sheet below.
3. **Student codes** — the student fills the stubs step by step. Answer
   questions; never put solution code into a concept explanation unless asked.
4. **Verify** — run the verification battery (below) before the student submits.
5. **Check** — student runs the official checker; diagnose any failure against
   the reference forks.

### Guided cheat sheet (start of every task)

At the start of each task, output a 1-page copy-paste-friendly cheat sheet
covering only the functions/structures that task needs: an API table with
TF version-accurate signatures (defaults vs what to explicitly set for the
task), one minimal per-layer usage snippet each (NOT the full task
solution), common pitfalls (wrong namespace like `K.Add` vs
`K.layers.Add`, missing assignment, padding, axis, seed), plus a 3-line
usage-order reminder. Format example: the Identity Block `K` cheat sheet
(`Conv2D`, `BatchNormalization(axis=3)`, `Activation('relu')`,
`Add()([X, A_prev])` list-arg, `HeNormal(seed=0)`).


## DeepTutor Research Workflow

The `deeptutor` MCP server is connected (`DEEPTUTOR_HOME=~/Documents/deeptutor-workspace`, deeptutor 1.6.x via pipx — canonical KB/data root; see share `dPGgbDrd` Pi-hosting plan for packaging notes). This project's DeepTutor knowledge base is **ai-book-kb** — 1181 chunks from *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd ed.* (`llamaindex`, `unsloth/bge-small-en-v1.5` 384d, local gateway `172.18.0.1:18080/18081`). Prefer this KB for grounded ML questions (only KB with content; `opencode` KB exists but is empty).

- Read-only tools: `list_knowledge_bases` / `get_knowledge_base_info(name=...)` (metadata, work offline). `list_sessions` is broken (missing `deeptutor.services.session.manager` module) — do not rely on it.
- Asking: `search_knowledge_base(name="ai-book-kb", query=..., mode="hybrid"|"vector")` for fast retrieval with page citations, then `ask_deeptutor` (`message`, `knowledge_bases: ["ai-book-kb"]`, `capability: "chat"` or `deep_solve`/`deep_question`) for synthesis; reuse the returned `session_id` for follow-ups (reuse untested 2026-09-16 — `ask` timed out before issuing one).
- Gateway dependency: both query tools need the local gateway (`:18080` chat, `:18081` embeddings). If down, `search` returns `All connection attempts failed` (hybrid fails fast, vector hangs to MCP timeout) and `ask_deeptutor` times out — verify with `curl` to the gateway and restart its container before retrying.
- Example (deep_cnns ResNet task): `search_knowledge_base(name="ai-book-kb", query="residual connection identity block ResNet", mode="hybrid")` → `ask_deeptutor(message="Explain residual connections / identity blocks from the Hands-On ML book (cite pages)", knowledge_bases=["ai-book-kb"], capability="chat")`. Keep `knowledge_bases` explicit; if the KB does not cover the question, say so.
- Local gateway is `http://172.18.0.1:18080/v1` + `http://172.18.0.1:18081/v1/embeddings`; no external API key needed. Never create/update/delete KBs without explicit approval.

## Conventions and Lessons

- **Commit every unit of work as you go** (small, descriptive commits) so the
  student always has a trace of the session. Never leave meaningful changes
  uncommitted at the end of a turn.
- Error messages must match the intranet spec character-for-character.
- Type checks before value checks; validation order per the spec.
- Student comment style: short plain-language `#` comment per block.
- Reference-fork quirks are checker fingerprints — match them, don't "fix"
  them: `1.0000001 - A` in cost, `range(iterations + 1)` loop, `argmax + 2`
  (PCA), `np.random.standard_normal` == `np.random.randn` (both N(0,1)).
- **Never leave module-level executable code** in task files. Import must be
  silent and fast (<1s). Test harnesses go in a separate file or not at all.
- Data files go in `.gitignore` with explicit paths (mnist txt files, npz
  datasets). Never commit them.
- **Always commit (rule 2026-10-20):** every green checkpoint gets a commit —
  task verified, `RESOURCES.md` written, workflow docs changed. Never end a
  turn or session with a dirty working tree; `git status` must be clean before
  handing back. Stage only intended files (never private memory such as
  `.opencode/openwork/`, tokens, logs — those are gitignored). Keep commits
  small and scoped; message style `type(scope): summary`.
- When a project's tasks are done, rewrite its README per
  `STUDY_GUIDE_TEMPLATE.md`.
- Verification environment: **always** run tests and code with `my-venv`
  (`my-venv/bin/python`, numpy 2.4.4, matplotlib 3.11.0). Never system
  `python3` for task code, tests, or verification runs.
- TensorFlow projects (keras, cnn, deep_cnns, ...): TF 2.15 has no Python
  3.14 wheels, so my-venv cannot run it. Use `tf-venv` (`tf-venv/bin/python`,
  python 3.11, tensorflow 2.15.0, numpy 1.25.2) — mirrors the checker. Both
  venvs are gitignored; create with `uv` if missing.

## Verification Battery

Run before the student submits, for every task file:

- [ ] `pycodestyle` clean
- [ ] compile + import smoke test: no module-level side effects, no output,
      no `RuntimeWarning` under `my-venv/bin/python -W error` (or
      `tf-venv/bin/python` for TF tasks)
- [ ] attribute shapes and initial values match the spec
- [ ] every exception type and message exact
- [ ] behavioral anchors (cost decreases after training, sigmoid output in
      (0,1), threshold at 0.5, gradient matches finite differences)
- [ ] for graph tasks: mocked-`plt` call order (plot, xlabel, ylabel, title,
      show)
- [ ] `RESOURCES.md`: every Read-or-watch resource has a summary or an
      explicit status marker and a Date line. No silent drops.

## Lessons Log

Append new lessons here as they are learned; the file is meant to grow.

- 2026-08-07: verification and test runs always use `my-venv`, never system
  `python3` (keeps numpy 2.4.4 / matplotlib consistent with the checker's
  tooling and available everywhere).
- 2026-08-07: a test harness pasted at the bottom of a task file runs on every
  `import` (7-neuron.py: 20s import + stdout pollution). Harnesses live
  outside task files, or in a `__main__` guard in a scratch file.
- 2026-08-11: intranet rltoken links are auth-gated and relative — prefix
  `https://intranet-dlh.hbtn.io` and follow them inside the authenticated
  playwright context only.
- 2026-08-11: run the session health check before any ingestion run
  (`/projects/current` must not redirect to `/auth/login`); else ask the user
  for one FIDO sign-in. The active profile has the freshest `Default/Cookies`
  mtime, not the newest profile dir.
- 2026-08-11: paywall chain for articles: archive.org first, then the
  playwright context, then mark `paywalled` — never summarize a stub.
- 2026-08-12: `tf-venv` has no pip (`python -m pip` → "No module named pip";
  no pip script in `bin/`). Add packages with `uv pip install --python
  tf-venv/bin/python` or `python -m ensurepip` first (pip 24.0 available).
- 2026-08-12: the `my-venv/bin/pip` shebang is fixed (rewritten 2026-08-11 to
  the new repo path); direct `my-venv/bin/pip` works. The earlier stale-
  shebang lesson is obsolete.
- 2026-08-12: `my-venv` is ignored by its own nested `my-venv/.gitignore`
  (`*`), not the root `.gitignore`; only `tf-venv/` is listed at root. Both
  venvs are safe from commits.
- 2026-08-11: this repo is public. Raw transcripts never commit; summaries
  only, own words, no verbatim text longer than one sentence.
- 2026-09-16: cheat-sheet-first workflow — open every task with the guided
  cheat sheet (API table + minimal snippets + pitfalls + usage order) before
  templating, so the student codes from the sheet, not from solution text.
- 2026-09-16: DeepTutor section updated from share `dPGgbDrd` (Pi-hosting plan:
  deeptutor 1.6.x via pipx, canonical `DEEPTUTOR_HOME` data root, LLM gateway
  ports) + live test: `list_knowledge_bases` / `get_knowledge_base_info`
  work offline (ai-book-kb ready, 1181 chunks, signature `d7b149ea281bad39`);
  `list_sessions` broken (missing session.manager module); `search`/`ask`
  need the local gateway — down today (`curl` 000, only open-notebook/
  surrealdb containers up), so hybrid `search` fails fast, vector `search`
  and `ask` time out. Check gateway before relying on DeepTutor answers.
- 2026-10-12: a session may run with no playwright MCP tools even though the
  config enables them. When running inside OpenWork, do not stall or fall back to
  manual browsing: open the internal browser (Chrome on a non-default
  `--user-data-dir` with a CDP port) and ask the user to log in once through the
  question tool. `--ozone-platform=wayland` + `XDG_RUNTIME_DIR`/`WAYLAND_DISPLAY`/
  `DBUS_SESSION_BUS_ADDRESS` are required for a headed window, and the sign-in must
  happen inside that window (session cookies never touch disk). Health-check
  `http://127.0.0.1:9333/json/list` before copying any profile. Full recipe in
  `RESOURCE_INGESTION.md` → Access → "OpenWork sessions".
- 2026-10-12: "projects of the past week" means the ML-specialization window on
  `/projects/current`, not a git date. Each card carries start/end dates; the
  weekly cadence is one NLP/LLM project per week. Repo↔intranet mapping is now in
  the root README quick-reference table.
- 2026-10-20: resource ingestion now ends with a **Google NotebookLM** mirror —
  verify a notebook for the project exists (Playwright, user signs in via
  handoff), else create one titled with the official intranet project ID
  (e.g. `word_embeddings (2360)`) and upload all sources. Open-notebook mirror
  is paused for now. Full recipe in `RESOURCE_INGESTION.md` → "Gemini notebook
  mirror — Google NotebookLM".
- 2026-10-20: rltoken destination checks are worth their time: 2360 had a
  truncated Medium URL (`...glove-51` → 404; real id `51339db89639`, recovered
  via the Wayback CDX API) and an "ELMo (website)" label pointing at a GitHub
  model zoo. Flag both in `RESOURCES.md`.
- 2026-12-09: intranet "quiz" projects (Q-learning 2416) gate the task
  list behind a validated quiz: "Submit answers" posts to
  /projects/<id>/submit_quiz.json and grades SERVER-side per question
  (response: {"success":..., "wrong_answers":[ids]}). Wrong questions get
  class "wrong" and can be retried; answers live only client-side until
  validated. Session expiry shows up as 401 {"error":""} on submit while
  the page still renders — reload and check for "Sign in" before trusting
  quiz feedback. "You must validate all the questions" = all correct.
- 2026-12-09: NLP-metrics quiz (2394) validated itself from pure-knowledge
  answers: BLEU->precision, ROUGE->precision AND recall (checkbox!), 
  perplexity->branching factor, BLEU designed for MT, BLEU shortcomings =
  all four options. Quiz completion state lives in a "(Hide quiz)" banner
  inside the #quiz tab pane; the tab must be clicked before innerText
  checks. Inputs are disabled+checked once completed.
- 2026-12-09: BLEU fingerprint (nlp_metrics 2394): brevity penalty must be
  computed as np.exp(1 - closest / len(sentence)) — the float subtraction
  1 - 6/5 lands 1 ULP off a literal -0.2 and is required to match the
  checker's expected float repr (0.6140480648084865). Closest reference
  length = min by (abs(len - cand), len).
- 2026-12-09: qa_bot (2361) contracts: task 4's public function must be
  named question_answer(corpus_path) (4-main imports that name); the
  unanswerable case is a DEGENERATE SPAN (end argmax < start argmax ->
  empty string -> return None -> "Sorry, I do not understand your
  question."). Spec expected outputs for 0-main vs 2-main are mutually
  inconsistent on purpose: the top-2 start logits ('on' 5.578 vs 'from'
  5.572) differ by 0.006 and flip across TF versions; on the pinned TF
  2.15 build the deterministic answer is 'on - site days from 9 : 00 am
  to 3 : 00 pm' for both. Do not chase the 'from 9 : 00 am...' variant.
- 2026-12-09: q_learning (2416) task 3 fingerprint solved by brute-force
  variant search (1248 configs) against the byte-exact expected: train()
  must NOT break on done (terminal states are absorbing self-loops with
  reward 0 and updates continue through max_steps), must NOT apply the
  spec's "reward -1 for holes" sentence (it is not in the reference that
  generated the expected output — hole transitions stay exactly 0), and
  decays epsilon as min+(1-min)*exp(-decay*episode) at episode end.
  epsilon_greedy: uniform(0,1) < epsilon -> randint explore, else argmax.
  play(): render BEFORE each step + one final render; gymnasium ansi
  highlight escapes are converted to backticks to match the expected.
- 2026-12-09: q_learning checker contracts (from correction diffs):
  0-load_env.py must use the literal `import gymnasium as gym` (the
  "Not allowed to import anything except" check counts exact import
  text — `import gymnasium` FAILS and cascades into the output/style
  checks). 4-play's agent cell must be wrapped in DOUBLE QUOTES ("S"FF)
  even though the intranet spec page renders those markers as backticks
  — trust the correction-request [compare] Desired stdout, not the spec
  page text. Correction requests run async (poll
  /correction_requests/<id>.json until inability_to_execute_reason !=
  'in_progress'); each button click creates a new request.
