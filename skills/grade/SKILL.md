---
name: grade
description: GetBY Grade - AI-detector-style scoring of writing. Use when the user types /grade (or /Grade, "grade this for AI", "how AI does this sound", "would this get flagged") with pasted text or a file path. Gives an overall AI probability and per-detector-family scores: a trained classifier like Pangram/Originality/Turnitin, perplexity/burstiness like GPTZero/ZeroGPT/Binoculars, and stylometric tells. Writes a Word report with high-AI-probability sentences highlighted and margin comments explaining why.
---

# /grade: AI-probability report

Engine: `$HOME/.claude/skills/getby/engine/grade.py` (shared with /getby and /spellcheck).

## Input
- File path (.docx, .pdf, .txt, .md): `python "$HOME/.claude/skills/getby/engine/grade.py" "<path>"`
  (the report is saved next to the file).
- Pasted text: Write it verbatim to `$HOME/Documents/GetBY/.work/pasted-<yyyymmdd-hhmmss>.txt`, then run
  `grade.py --text-file "<that file>" --name "<short title>"` (report goes to `$HOME/Documents/GetBY/`).
- Add `--json-only` if the user only wants the number (no Word report). Add `--no-lm` only if torch is broken.
On Windows PowerShell, prefix `$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1';`. Use a timeout >= 300000 ms.
(`$HOME` expands in both PowerShell and bash.)

## What to tell the user
From the JSON output:
1. **AI probability N%** and the verdict (Human-written / Likely human / Mixed / Likely AI).
2. A small table of the detector-family scores (classifier, perplexity, stylometric).
3. The top 3-5 flagged sentences (shortened) with their % and the `why` reasons in plain words.
4. The report path (full absolute path). In it, red = 80%+, yellow = 60-80%, turquoise = 45-60%, and comments
   explain each flag.
5. If the score is above about 35%, offer `/getby` on the same file.
Keep it short. One line of caveat: it emulates the methods detectors use (perplexity, burstiness, trained
classifiers, style markers), not any vendor's exact model, so a specific tool can score differently.

## How the score works (for questions)
- Classifier: TF-IDF word + character n-gram logistic regression trained on ~49k labeled human/AI documents
  (gohumanize open-humanizer, HAP-E, artnitolog, HC3, GPT-wiki-intro, MAGE, AI-text detection pile).
- Perplexity family: GPT-2 perplexity, sentence-level perplexity spread (burstiness), GLTR top-k token ranks,
  Binoculars observer/performer ratio (gpt2 / distilgpt2).
- Stylometric: sentence-length variation, AI-signature vocabulary (Kobak 2025, Liang 2024, Wikipedia AI-signs),
  transition openers, templates ("not only...but also", trailing -ing clauses), contractions, punctuation, diversity.
- Overall = gradient-boosted model over classifier + stylometric features, stacked (logistic regression) with the
  perplexity model, then blended 65/35 with the share of sentences flagged in a
  3-sentence context window (GPTZero-style). Held-out accuracy is in `engine/models/eval.json`; full method in METHODOLOGY.md.
