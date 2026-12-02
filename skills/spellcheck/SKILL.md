---
name: spellcheck
description: GetBY SpellCheck - finds spelling, grammar and mechanics errors in pasted text or a document and writes a Word copy with every error highlighted and a margin comment holding the suggested fix. Use when the user types /spellcheck (or /SpellCheck, "spell check this", "check this for errors") with text or a file path (.docx, .pdf, .txt, .md). Also "/spellcheck add <word>" to add a word to the personal dictionary.
---

# /spellcheck: error highlights

Engine: `$HOME/.claude/skills/getby/engine/spellcheck.py` (shared with /getby and /grade).

## Run
- File: `python "$HOME/.claude/skills/getby/engine/spellcheck.py" "<path>"` (report saved next to the file
  as `<name> - GetBY SpellCheck.docx`).
- Pasted text: Write it verbatim to `$HOME/Documents/GetBY/.work/pasted-<yyyymmdd-hhmmss>.txt`, then
  `spellcheck.py --text-file "<that file>" --name "<short title>"` (saved in `$HOME/Documents/GetBY/`).
- `/spellcheck add <word> [...]` -> `spellcheck.py --add-word <word> ...` (names, jargon, acronyms to stop flagging).

## What it checks
Spelling (dictionary + word-frequency whitelist, so real academic/technical words aren't flagged; capitalized
mid-sentence words are treated as names), a/an, could/should of, then/than, its/it's, their/there, your/you're,
affect/effect, lose/loose, fewer/less, repeated words, lowercase sentence starts, lowercase "i", spacing and
doubled punctuation, unbalanced parentheses/quotes, and 48+ word sentences (style note). The reference list is skipped.

## After running: add your own pass
The script is rule-based. Read the original text yourself as well, and add anything it missed: agreement errors,
wrong word, tense shifts, comma splices, dangling modifiers. Report:
1. Counts (spelling / grammar / style) and the report path (full absolute path). Pink = spelling, turquoise =
   grammar/mechanics, yellow = style; comments hold the fixes.
2. A short list of the real errors with fixes. Note obvious false positives (names, jargon) and offer
   `/spellcheck add <word>`.
3. Any extra errors you found that the tool missed, labeled "also found".
Don't edit the user's file unless they ask. If they ask for fixes applied, write a corrected copy
`<name> - corrected.docx` next to the original.
