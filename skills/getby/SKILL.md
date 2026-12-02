---
name: getby
description: GetBY humanizer for academic writing. Use when the user types /getby (or /GetBy, "GetBY this", "humanize this") with pasted text or a file path (.docx, .txt, .md, .pdf). Rewrites AI-sounding academic prose into natural human academic prose. Rewrites are checked against GetBY's detector-style grader, which uses perplexity, burstiness, a trained classifier and stylometric tells, until the score drops. Outputs a Word copy with every change highlighted plus a clean copy. Sister commands are /grade (AI-probability highlights) and /spellcheck (error highlights).
---

# /getby: humanize academic writing

Engine: `$HOME/.claude/skills/getby/engine` (Python, already installed). Call it as
`python "$HOME/.claude/skills/getby/engine/getby.py" ...`. Read
`$HOME/.claude/skills/getby/references/rewrite_playbook.md` before rewriting; it is the rulebook.
On Windows PowerShell, set `$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'` in the same call to keep output clean.
(`$HOME` expands in both PowerShell and bash; on Windows it is `C:\Users\<you>`.)
Model loading takes 20-60 s on first use, so pass a timeout of at least 300000 ms.

## Input
- **File path** given: use it directly (.docx keeps its formatting; .pdf/.txt/.md produce a new .docx).
- **Pasted text**: write it verbatim with the Write tool to
  `$HOME/Documents/GetBY/.work/pasted-<yyyymmdd-hhmmss>.txt` and pass `--text-file <that> --name "<short title>"`.
  Pick a short title from the text's topic. Outputs then go to `$HOME/Documents/GetBY/`.
- Optional words after the command: `light` (minimal edits: only sentences flagged >= 60%), `strong` (rewrite every
  prose paragraph), `voice <path to the user's own writing sample>` (match their stats; see playbook). Default is
  `standard`: rewrite every paragraph that has a flagged sentence, and touch the rest only for burstiness.

## Steps
1. `python getby.py prepare "<file>"` (or `prepare --text-file ... --name ...`). The JSON gives `workdir`,
   `before` score, `voice_stats`, `targets`, and `paragraphs` (id, text, max_ai, flagged sentences + `why`).
   Paragraphs with `locked: true` contain footnotes/fields/links/equations. Leave them unchanged.
   `non_prose_ids` (headings, references, captions) must never be rewritten.
2. Rewrite. Follow the playbook. For each paragraph you change, write the whole new paragraph text.
   Fix the specific `why` reasons first, then rhythm (burstiness), then vocabulary. Keep every fact, number,
   citation and quotation. Keep paragraph boundaries 1:1 (never merge or split paragraphs across ids).
   Save `{"<id>": "<new paragraph>", ...}` with the Write tool to `<workdir>\rewrite.json`.
3. `python getby.py check "<workdir>" "<workdir>\rewrite.json"`. Look at `after`, `still_flagged`,
   `low_meaning_paragraphs`, `length_ratio` and `sentence_len_cv`.
   - If `after` > 35 or sentences are still flagged >= 60%: revise only those sentences/paragraphs (update
     rewrite.json) and check again. Do at most 3 revision rounds total.
   - If a paragraph appears in `low_meaning_paragraphs` (MiniLM cosine < 0.80; faithful paraphrases median 0.90):
     restore the lost content in that paragraph. Usually a claim or a qualifier got dropped.
   - Keep `length_ratio` within 0.85-1.15.
4. `python getby.py finalize "<workdir>" "<workdir>\rewrite.json"`. This writes:
   - `<name> - GetBY (changes).docx`: original with deletions in red strikethrough and new text highlighted green,
     plus a before/after summary page.
   - `<name> - GetBY (clean).docx`: the finished version, ready to submit.
5. Report to the user, briefly:
   - before -> after AI probability, flagged sentences, meaning cosine, length ratio, benchmark-style composite;
   - both file paths (full absolute paths);
   - a few of the biggest kinds of changes (e.g., "cut 14 transition openers, broke up uniform sentence rhythm").
   Then add one plain line: GetBY reproduces detector methods but is not the detectors themselves, so results on any
   specific tool (Turnitin, GPTZero, etc.) can differ. Suggest a quick `/grade` on the clean copy if they edit it further.

## Rules
- Never add errors, slang, homoglyphs, invisible characters or random synonyms to dodge detection. They are caught
  and they lower the grade. Quality human prose is the goal.
- Never invent facts, sources, data or quotes. Don't remove citations.
- Don't over-rewrite: the benchmark penalizes meaning drift (cosine < 0.85) and length changes beyond 0.6x-1.4x.
- If the engine errors, show the error line and fix the cause. If a model download is needed it happens automatically
  (needs internet the first time).
