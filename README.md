# GetBY: academic humanizer, AI grader and spell checker for Claude Code

GetBY adds three slash commands to [Claude Code](https://claude.com/claude-code). They share one local Python
engine:

| Command | What it does | Output |
|---|---|---|
| `/grade <file or pasted text>` | Scores text the way AI detectors do: a trained classifier, perplexity and burstiness, and stylometric tells | `<name> - GetBY Grade.docx`: overall AI %, a score for each detector family, a signal table, and sentences highlighted red, yellow or turquoise with margin comments explaining why |
| `/getby <file or pasted text>` | Rewrites AI-sounding academic prose into natural academic prose, then re-grades it until the score drops, while checking meaning and length | `<name> - GetBY (changes).docx` (deletions in red strikethrough, new text in green, a before/after page) and `<name> - GetBY (clean).docx` |
| `/spellcheck <file or pasted text>` | Spelling, grammar and mechanics check | `<name> - GetBY SpellCheck.docx`: pink = spelling, turquoise = grammar, yellow = style; the fix is in a comment |

Options:
- `/getby light|strong <file>`
- `/getby <file> voice <sample of your writing>`
- `/grade <file> json`
- `/spellcheck add <word>` (adds a word to your personal dictionary)

Inputs can be .docx (formatting is kept), .pdf, .txt, .md or pasted text. Results from pasted text go to
`~/Documents/GetBY`.

**How it works, the data it was built from, and how accurate it is: see [METHODOLOGY.md](METHODOLOGY.md).**

## Accuracy at a glance (held-out test data)

| Model | AUROC | AUROC on academic text | AI caught at 1% false-positive rate |
|---|---|---|---|
| Trained classifier (9,129 docs) | 0.971 | 0.984 | 75% |
| Stylometric (9,129 docs) | 0.967 | 0.986 | 72% |
| Ensemble without LM (9,129 docs) | 0.986 | 0.993 | 84% |
| **Final stack with GPT-2 perplexity, used by `/grade`** (467-doc LM subset) | **0.994** | **0.998** | **93%** |

On the same 467-document subset, the ensemble without the LM scores 0.990 AUROC and catches 83%.

On held-out academic and formal documents, the full `/grade` pipeline gives 93% of AI documents a score of 60% or
more. It does the same for 7% of human documents, mostly government press releases.

`/getby` demo: a ChatGPT academic essay went from 100% to 4% AI. Meaning similarity stayed at 0.87 and length at
0.94x.

## Install

Requirements:
- **Claude Code**
- **Python 3.10+**
- About 1 GB of disk for the GPT-2 and MiniLM models, which download automatically on first use
- No GPU needed

```bash
git clone https://github.com/aibrewer/getby.git
cd getby
pip install -r requirements.txt
python install.py          # copies skills/getby, skills/grade, skills/spellcheck into ~/.claude/skills
python ~/.claude/skills/getby/engine/selftest.py
```

If you don't have git, download the ZIP from GitHub, unzip it, and run the same `pip` and `python install.py`
commands inside the folder.

Restart Claude Code, then type `/grade path/to/essay.docx`.

`torch` and `transformers` are optional. Without them, `/grade` falls back to the no-LM ensemble (AUROC 0.986),
and the meaning check in `/getby` is skipped. With them, `/grade` uses the full model.

## Repository layout

```
skills/getby/       SKILL.md (/getby), references/rewrite_playbook.md
  engine/           common, features, lm, scorer, grade, spellcheck, getby, docxout, selftest
  engine/data/      lexicon.json, misspellings.json, reference_ranges.json
  engine/models/    detector.joblib (trained ensemble), sentence.joblib (sentence-window model),
                    eval.json (held-out metrics)
skills/grade/       SKILL.md (/grade)
skills/spellcheck/  SKILL.md (/spellcheck)
build/              scripts that rebuild everything from the raw data sets (see METHODOLOGY.md section 9)
METHODOLOGY.md      full method, data, evaluation and limitations
```

## Limits and responsible use

- **It is not a commercial detector.** GetBY reproduces the *methods* detectors publish. It is not Turnitin's,
  GPTZero's or anyone else's model, so a specific tool can score the same text differently.
- **It makes the writing better instead of hiding it.** `/getby` never adds typos, homoglyphs or invisible
  characters: detectors catch those and they lower grades. The rewrite keeps every fact, number and citation, and
  checks that meaning held.
- **Follow your rules.** Check your institution's or publisher's AI-use policy. GetBY is built for making your own
  drafts read like you, and for human writing that detectors flag by mistake (non-native writers are flagged at
  high rates; Liang et al. 2023).

## Credits and licences

Code: MIT (see [LICENSE](LICENSE)).

Derived data files:
- `misspellings.json` comes from Wikipedia's *Lists of common misspellings* (CC BY-SA 4.0).
- `lexicon.json` includes word lists from Kobak et al. 2025 (*Science Advances*, CC BY), Liang et al. 2024, and
  Wikipedia's *Signs of AI writing* (CC BY-SA 4.0).

The model was trained on these data sets:
- gohumanize open-humanizer (CC BY 4.0)
- HC3
- GPT-wiki-intro
- HAP-E
- MAGE
- artnitolog llm-generated-texts
- AI-text detection pile

See METHODOLOGY.md for full citations. Raw data is not redistributed.
