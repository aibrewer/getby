# GetBY methodology

This document explains how GetBY works and how it was measured: what data it was built from, how the
detector-style grader works, how the rewrite loop works, and where it falls short. Every number here comes
from `skills/getby/engine/models/eval.json`, `skills/getby/engine/data/reference_ranges.json`, or the build
scripts in `build/`. You can reproduce all of them.

Contents
1. Goal and design principles
2. Data
3. Corpus construction
4. Grader (`/grade`)
   - 4.1 Family A: trained classifier
   - 4.2 Family B: perplexity, burstiness, GLTR, Binoculars
   - 4.3 Family C: stylometric tells
   - 4.4 Combining the families
   - 4.5 Sentence-level highlighting
   - 4.6 Reference ranges ("what is driving the score")
5. Evaluation
6. Humanizer (`/getby`)
7. Spell checker (`/spellcheck`)
8. Limitations and known biases
9. Reproducing the build
10. References

---

## 1. Goal and design principles

Commercial AI detectors (Turnitin, GPTZero, Originality.ai, Copyleaks, Pangram, ZeroGPT) are closed, but their
methods are published or well documented. They fall into three families:

| Family | What it measures | Tools that use it |
|---|---|---|
| A. Supervised classifier | Which word and character patterns separate labeled human text from AI text | Pangram, Originality.ai, Copyleaks, Turnitin |
| B. Language-model statistics | How predictable the text is to an LM (perplexity), how much that varies across sentences (burstiness), token-rank profiles | GPTZero (original), ZeroGPT, GLTR, DetectGPT, Binoculars |
| C. Stylometry | Sentence-length variation, signature vocabulary, transition openers, rhetorical templates, punctuation | Part of most commercial tools; academic studies of LLM style |

GetBY rebuilds each family with open models and open data, then combines them. The humanizer uses that grader as
its feedback signal. It follows three principles:

1. **Rewrite, don't disguise.** GetBY never inserts typos, homoglyphs, zero-width characters or random synonyms.
   Detectors that train on adversarial examples catch these (GPTZero's paraphraser shield, Pangram's hard-negative
   mining). They also make the writing worse.
2. **Preserve meaning, measurably.** Every rewritten paragraph is checked against the original with a sentence
   embedding. Length is held within 0.85-1.15x.
3. **Ground the targets in data.** The rewrite targets (sentence-length variation, transition rate and so on) come
   from measured human-vs-AI differences in academic text, not from folklore.

## 2. Data

| # | Data set | Used for | Licence / notes |
|---|---|---|---|
| 1 | **gohumanize/gohumanize-open-humanizer-dataset** | 2,883 AI-rewrite to human-original pairs (Project Gutenberg and US federal prose). The primary benchmark data. | CC-BY-4.0 |
| 2 | **Hello-SimpleAI/HC3** | Human vs ChatGPT answers (ELI5, open QA, finance, medicine, CS wiki) | CC-BY-SA |
| 3 | **aadityaubhat/GPT-wiki-intro** | Wikipedia intros vs GPT-generated intros | CC-BY-SA |
| 4 | **browndw/human-ai-parallel-corpus (HAP-E)** | Parallel human text vs GPT-4o, GPT-4o-mini and Llama-3-70B-Instruct continuations; academic, news, blog, fiction, spoken, TV | see dataset card |
| 5 | **yaful/MAGE (DeepfakeTextDetect)** | 10 domains x 27 generators; test split | Apache-2.0 |
| 6 | **artnitolog/llm-generated-texts** | Essays, news and stories: human vs GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B, Command R+, YandexGPT, GigaChat | see dataset card |
| 7 | **artem9k/ai-text-detection-pile** | One shard (1,500 sampled documents) of AI text | see dataset card |
| 8 | **andythetechnerd03/AI-human-text** | Downloaded and inspected, then **excluded**: the essays are lower-cased and unpunctuated, which would teach the model that missing punctuation means "human" | — |
| 9 | **berenslab/llm-excess-vocab** (Kobak et al. 2025) | 900 "excess" words whose frequency jumped in PubMed abstracts after ChatGPT; the style words feed the signature-word lexicon | CC-BY |
| 10 | **Wikipedia: Lists of common misspellings (for machines)** | 4,308 misspelling-to-correction pairs for `/spellcheck` | CC-BY-SA |
| 11 | **Wikipedia: Signs of AI writing** | Curated "words to watch" and structural tells | CC-BY-SA |

Two more sets were tried and not used: `NicolaiSivesind/human-vs-machine` (gated, HTTP 401) and
`dmitva/human_ai_generated_text` (3.9 GB, over the 400 MB download cap).

Raw data is **not** redistributed in this repository. `build/fetch_data.py` downloads it. The repository ships
only derived artifacts: the trained model, the mined lexicon, the feature ranges, and the misspelling table.

Methodology sources:
- **aihumanizerbenchmark.com methodology v1.3.** Seven detectors; composite = 42 x bypass + 32 x meaning +
  16 x readability + 10 x consistency, with penalties for length changes outside 0.6-1.4x and for meaning drift.
  GetBY's check step reports an estimate of this composite.
- **GPTZero.** Perplexity plus burstiness; sentence-level classification in context.
- **Pangram Labs technical report** (Emi & Spero, arXiv 2402.14873). Supervised classifier, hard-negative mining,
  a 1% false-positive operating point.
- **Binoculars** (Hans et al., arXiv 2401.12070), **DetectGPT** (Mitchell et al., 2301.11305), **GLTR**
  (Gehrmann et al., 1906.04043), **Ghostbuster** (Verma et al., 2305.15047).
- **Liang et al. 2023** (2304.02819). GPT detectors are biased against non-native English writers: low
  perplexity produces false positives.
- **Liang et al. 2024** (2403.07183, 2404.01268). Words and adjectives that LLMs favour in papers and peer reviews.
- **Kobak et al. 2025** (*Science Advances*). Excess vocabulary in post-LLM biomedical abstracts.
- **Monroe, Colaresi & Quinn 2008.** Log-odds ratio with an informative Dirichlet prior, used to mine marker n-grams.

## 3. Corpus construction (`build/build_corpus.py`)

- Each source is mapped to `label` (0 human, 1 AI), `source`, `domain` (academic, formal, sci, encyclopedic, news,
  qa, creative, ...) and `split`.
- **Normalization.** `normalize()` canonicalizes curly and straight quotes, dashes and tokenized punctuation
  ("word ," becomes "word,"). This matters because HC3's human answers are pre-tokenized, with spaces before
  punctuation, and its ChatGPT answers are not. Without normalization, a classifier learns "space before a comma
  means human". The same function runs at training and at scoring time.
- **Filters.** Dropped: documents under 40 words, documents with almost no capital letters (under 0.4% of
  characters), and documents with fewer than two sentence-ending marks (artifact-heavy sources). Documents are
  capped at 450 words so long texts don't dominate.
- **Result:** 48,699 documents. 26,858 AI and 21,841 human. HAP-E 18,893, artnitolog 8,821, HC3 6,030,
  gohumanize 5,700, MAGE 4,988, GPT-wiki-intro 2,933, detection pile 1,334.
- **Split.** Each source's own test split, plus a random 18% of the training rows, is held out: 9,129 test
  documents. The remaining 39,570 are used for training.

## 4. Grader (`/grade`)

### 4.1 Family A: trained classifier
- **Features.** Hashed word 1-2-grams (2^20 dimensions) plus hashed character 4-grams within word boundaries
  (2^19 dimensions, computed on the first 1,500 characters). Both go through a sublinear TF-IDF transform. Hashing
  keeps memory flat; the model was trained on an 8 GB laptop.
- **Model.** Logistic regression trained by SGD (`log_loss`, alpha = 2e-6).
- **Stacking.** Out-of-fold decision values (4-fold) are kept so that the stacker never sees in-sample scores.

### 4.2 Family B: perplexity, burstiness, GLTR, Binoculars (`engine/lm.py`)
- **Observer model:** GPT-2 (124M). **Performer model:** DistilGPT-2. Both run on CPU.
- **Per-token statistics:** negative log-likelihood, rank of the true token under the observer, and the
  observer/performer cross-entropy.
- **Document features**, averaged over 220-word chunks, up to 12 chunks:
  - perplexity and mean and standard deviation of the NLL;
  - share of tokens in the observer's top-10, top-100 and top-1000 (GLTR);
  - the Binoculars score: log-perplexity divided by cross-perplexity;
  - sentence-level perplexity spread and minimum (burstiness).
- **Model.** A shallow, heavily regularized gradient-boosted classifier (depth 3, at least 40 samples per leaf)
  over these features plus sentence-length CV and standard deviation.
- **Coverage.** CPU cost limited LM features to a stratified subsample of 2,500 documents (training plus 467 test
  documents). The extraction job was stopped for memory pressure at that point.

### 4.3 Family C: stylometric tells (`engine/features.py`)
About 45 features per document:
- **Rhythm:** sentence-length mean, standard deviation, CV, and the share of short and long sentences.
- **Lexicon:**
  - AI-marker and human-marker n-gram density, from the mined lexicon below;
  - **signature words** per 100 words: the Kobak style words, the Liang 2024 words and the Wikipedia "words to
    watch", minus a stop list of ordinary academic words such as *study*, *data* and *results*.
- **Openers:** share of sentences that start with a transition (*Additionally*, *Furthermore*, *Moreover*,
  *Overall*, ...) and of sentences that start with "This".
- **Templates** (regular expressions):
  - "not only ... but also" and "not just ... but";
  - "it is important/crucial to/that";
  - "this highlights/underscores ...";
  - trailing participle clauses (", highlighting ...", ", ensuring ...");
  - "plays a crucial role", "serves as a", "a testament to", "landscape/realm/tapestry";
  - X, Y, and Z triads;
  - "By leveraging ...", "In conclusion, ...";
  - stacked hedges ("may potentially").
- **Register:** contractions, first and second person, em dashes, semicolons, colons, parentheses, questions,
  digits.
- **Diversity and frequency:** moving-average type-token ratio (MATTR), word length, wordfreq Zipf mean,
  standard deviation, and rare/common shares, and repeated first words.
- **Model:** a gradient-boosted classifier over these features.

**Lexicon mining** (`build/mine_lexicon.py`): unigram-to-trigram *document frequencies* in formal-register
documents (academic, encyclopedic, news, QA, spoken, blog) are scored with the Monroe et al. log-odds ratio with an
informative Dirichlet prior (alpha = 0.01 x pooled count). N-grams found in fewer than 25 documents are skipped.
N-grams with |z| > 6 and |log-odds| > 0.5 are kept, up to 1,500 AI markers and 1,500 human markers, and merged with the published lists (434 Kobak style words, 27
Liang words, 79 Wikipedia words).

### 4.4 Combining the families
1. **No-LM ensemble (`hgb0`):** a gradient-boosted model over the classifier's out-of-fold logit plus all the
   stylometric features.
2. **Final score (`hgbF`):** a logistic-regression stack over two inputs, the out-of-fold logit of the no-LM
   ensemble and the out-of-fold logit of the perplexity model.

A full gradient-boosted meta-model over every feature was tried first. On the small LM-featured training set it
overfit: a human-revised paragraph jumped from 2% to 46%. The two-input logistic stack replaced it. If torch is
missing, GetBY falls back to `hgb0`.

### 4.5 Sentence-level highlighting
Highlighting works like GPTZero: each sentence is scored in context.
- A separate SGD logistic model is trained on random 3-sentence windows from training documents. Each sentence is
  scored on the window (previous, current, next).
- Sentence score: `z = 0.75 x logit(window) + 0.35 x logit(document) + 0.45 x min(#strong triggers, 4)`
  - minus 0.4 when no trigger fires;
  - plus a perplexity term, `clip(0.6 x (ln 45 - ln ppl), -1, 1)`, for sentences of 6 words or more.
  - Fragments under 5 words are capped at 0.5.
- Highlight levels: **red** at 80% or more, **yellow** at 60-80%, **turquoise** at 45-60%. A sentence counts as
  "flagged" at 60% or more.
- **Overall reported score** = 0.65 x document probability + 0.35 x the word-weighted share of flagged sentences.
  This mirrors how tools report "x% of this document is likely AI".
- **Verdicts:** Likely AI (75% or more), Mixed (45-75%), Likely human (20-45%), Human (under 20%).
- **Margin comments** list the concrete triggers (for example "opens with a transition word", "AI-signature words:
  pivotal, foster", "very predictable wording (GPT-2 perplexity 12)").

### 4.6 Reference ranges ("what is driving the score")
`build/ranges.py` computes human vs AI medians for every feature on the 14,039 academic, formal and encyclopedic
documents (6,447 human, 7,592 AI). It falls back to means when both medians are 0. The grade report compares the
user's text with both sides.

Measured on that academic subset (median [IQR]; mean where marked):

| Signal | Human | AI |
|---|---|---|
| Sentence-length CV | 0.39 [0.32-0.47] | 0.30 [0.25-0.36] |
| Mean sentence length (words) | 24.9 [20.9-30.0] | 22.8 [19.7-25.7] |
| Sentences opening with a transition | 4.8% [0-13%] | 14.3% [0-24%] |
| AI-signature words per 100 words | 0.68 [0.23-1.19] | 3.31 [1.33-5.43] |
| Semicolons per 100 words (mean) | 0.64 | 0.15 |
| First person per 100 words (mean) | 0.71 | 0.50 |
| Trailing ", -ing" clauses per sentence (mean) | 0.009 | 0.057 |
| "X, Y, and Z" triads per sentence (mean) | 0.050 | 0.099 |
| Contractions per 100 words (mean) | 0.05 | 0.02 |
| GPT-2 perplexity | 28.5 [22.9-35.9] | 18.5 [11.7-27.6] |

Contractions are rare in both groups. An earlier version of the contraction regex miscounted possessives and
suggested that AI used more of them; after the fix, the difference is negligible. Em dashes were **not** more
common in the AI academic text in this corpus (mean 0.02 vs 0.04 per 100 words for human), even though they are a
popular "tell".

## 5. Evaluation (`build/train.py`, `build/eval_pipeline.py`)

All numbers are measured on held-out documents the models never saw. "Academic" means the academic, formal and
sci domains. "TPR at 1% FPR" is the share of AI documents caught when the threshold is set so that only 1% of human
documents are flagged; that is the operating point Pangram and Turnitin report.

| Model | Test documents | AUROC | AUROC (academic) | TPR at 1% FPR |
|---|---|---|---|---|
| A. Trained classifier | 9,129 | 0.971 | 0.984 | 75% |
| C. Stylometric | 9,129 | 0.967 | 0.986 | 72% |
| No-LM ensemble (A + C) | 9,129 | 0.986 | 0.993 | 84% |
| B. Perplexity / GLTR / Binoculars | 467 (LM subset) | 0.886 | 0.844 | 50% |
| No-LM ensemble, same LM subset | 467 | 0.990 | 0.998 | 83% |
| **Final stack (what `/grade` uses)** | **467 (LM subset)** | **0.994** | **0.998** | **93%** |
| Sentence-window model (one middle window per document) | ~9,100 | 0.909 | — | 47% |

**How to read this honestly:**
- The final stack can only be evaluated on test documents that have LM features (467: 237 AI, 230 human). On that
  same subset the no-LM ensemble scores 0.990. So the LM stack adds about +0.004 AUROC and +10 points of TPR at
  1% FPR. Because the subset is small, those gains have wide confidence intervals.
- Per-source AUROC for the final stack: HAP-E 1.000, HC3 1.000, artnitolog 0.992, gohumanize 0.987,
  GPT-wiki-intro 0.957, MAGE 0.918. MAGE, with 27 generators including older and smaller models, is the hardest.
- **End-to-end check** (`eval_pipeline.py`, full `/grade` pipeline on held-out academic and formal documents):
  93% of AI documents score 60% or more. 7% of human documents also do, mostly US-government press releases,
  whose committee-written prose reads machine-like to every family.
- **Real-world spot check:** a 38-page human-written economics paper graded 0%, with 0 of 492 sentences flagged.

## 6. Humanizer (`/getby`)

`/getby` is a loop between the engine, which measures, and Claude, which rewrites:

1. **`getby.py prepare <file>`**
   - Reads .docx, .pdf, .txt or .md and grades the text.
   - Marks paragraphs that must not change:
     - **locked:** paragraphs containing footnotes, fields, hyperlinks, drawings or equations;
     - **non-prose:** headings, captions, references, tables.
   - Returns, for each paragraph, the flagged sentences and *why* they were flagged; the author's own voice
     statistics; and the data-based targets from section 4.6.
2. **Rewrite**, by Claude, following `skills/getby/references/rewrite_playbook.md`. The rules, in order:
   - **Token predictability:** replace stock phrasing with the specific claim already in the text; prefer exact
     verbs ("drives", "sets") over formulas ("plays a crucial role in").
   - **Rhythm:**
     - sentence-length CV of 0.42 or more;
     - pair a short sentence with a long one in each paragraph;
     - never three similar-length sentences in a row;
     - varied sentence openings.
   - **Style tells:**
     - transition openers in 8% of sentences or fewer;
     - signature words at 1.2 per 100 words or fewer;
     - no trailing participle clauses;
     - at most one triad per paragraph;
     - "significant" only in the statistical sense.
   - **Hard constraints:**
     - keep every number, citation, quotation, defined variable and hedge;
     - paragraph boundaries stay 1:1;
     - no added contractions in academic prose;
     - never use typos, homoglyphs or invisible characters.
3. **`getby.py check <workdir> rewrite.json`** re-grades the merged text and reports:
   - **meaning similarity** per paragraph: MiniLM (all-MiniLM-L6-v2) cosine. It was calibrated on the
     gohumanize paraphrase pairs, where faithful paraphrases have a median of 0.90 and a 10th percentile of 0.78.
     Below 0.80, a paragraph's lost content must be restored; below 0.72 counts as meaning drift.
   - **length ratio:** must stay within 0.85-1.15x.
   - **readability:** a Flesch-Kincaid grade proxy; academic target 9-17.
   - **sentences still flagged.**
   - **a benchmark composite estimate:**
     `42 x bypass + 32 x meaning + 16 x readability + 10 x 0.5 (consistency) - penalties`.
     Bypass is GetBY's own 1 - P(AI). Meaning is mapped from cosine as `clip((cos - 0.65) / 0.27, 0, 1)`.
   - Up to three revision rounds, touching only what is still flagged.
4. **`getby.py finalize`** writes two Word files:
   - `(changes).docx`: phrase-level diff, with deletions in red strikethrough and insertions highlighted green,
     plus a before/after summary page;
   - `(clean).docx`.
   - For .docx input, paragraphs are rewritten **in place**, so styles, fonts, tables and references are kept.

**Demo** (a typical ChatGPT academic essay, 280 words): 100% to 4% AI, 0 of 18 sentences flagged, meaning cosine
0.87, length 0.94x, composite estimate 87.

## 7. Spell checker (`/spellcheck`)

Rule-based, so it never rewrites anything on its own. Claude adds a judgment pass on top.
- **Spelling:**
  - pyspellchecker dictionary, the Wikipedia misspelling list (4,308 entries) and a personal dictionary;
  - a word missing from the dictionary is accepted when its wordfreq Zipf frequency is 3.3 or more (real
    technical vocabulary);
  - a rare word is flagged when a much more common dictionary word is one edit away;
  - URLs, citations, camelCase and variable_names, and capitalized mid-sentence words (names) are skipped.
- **Grammar:**
  - common confusions: could of, then/than after comparatives, its/it's, their/there (including "there +
    plural noun"), your/you're, affect/effect, lose/loose, fewer/less;
  - each/every agreement, "between you and I", "the reason is because", lowercase "i", repeated words.
- **Mechanics:** spacing errors, space before punctuation, missing space after punctuation (abbreviation-aware),
  lowercase sentence starts, unbalanced parentheses and quotes.
- **Style note:** sentences of 48 words or more.
- The reference list is skipped.
- **Measured:** all planted errors caught in two test files (22 and 7 errors); no false spelling or grammar flags
  on the 38-page paper above.

## 8. Limitations and known biases

- **Not the vendors' models.** GetBY reproduces detector *methods*. Turnitin, GPTZero and others use larger,
  private models and private data, so their scores can differ, in either direction.
- **Small LMs.** GPT-2 and DistilGPT-2 are far weaker than the LMs commercial tools use for perplexity. Family B
  is the weakest component (AUROC 0.886) and was trained on only 2,500 documents.
- **Evaluation subset.** The headline 0.994 and 93% figures come from 467 test documents (section 5).
- **Domain.** The corpus is mostly formal, academic and encyclopedic English. Creative writing, code, other
  languages and very short texts (under about 150 words) are less reliable.
- **False positives on formulaic human prose.** Committee-written press releases, boilerplate and non-native
  writing can score high. Liang et al. 2023 found that detectors flag TOEFL essays at very high rates. Treat any
  single score as evidence, not proof.
- **Generators move on.** The training data covers models up to GPT-4o, Claude 3 Opus and Llama 3. Newer models
  may write differently.
- **Ethics.** GetBY is meant for making your own drafts read like you: drafts written with AI assistance you are
  allowed to use, or human writing a detector flags by mistake. Follow your institution's or publisher's AI-use
  policy. Removing detector signals does not change who wrote the ideas.

## 9. Reproducing the build

```bash
pip install -r requirements.txt pandas pyarrow
python build/fetch_data.py                 # ~1 GB into ./data (override with GETBY_DATA)
python build/build_corpus.py               # -> build/corpus.parquet
python build/mine_lexicon.py               # -> engine/data/lexicon.json
python build/extract_features.py style     # -> build/feat_style.parquet
python build/extract_features.py lm 2500   # -> build/feat_lm.parquet (CPU-heavy, resumable)
python build/train.py                      # -> engine/models/detector.joblib + eval.json
python build/ranges.py                     # -> engine/data/reference_ranges.json
python build/eval_pipeline.py              # end-to-end check through /grade
```

The build scripts write into the installed engine (`~/.claude/skills/getby/engine`, or `GETBY_ENGINE`). `train.py`
writes a single `detector.joblib`. The published copy moves the sentence-window model (`lrS`) into
`sentence.joblib` and compresses both files with xz so that each stays under 10 MB; `scorer.py` loads either
layout. The model was trained with scikit-learn 1.9.1. A different major version may refuse to load the pickled `detector.joblib`;
if so, re-run `train.py`.

## 10. References

- Bao, G. et al. (2024). Fast-DetectGPT. *ICLR*.
- Emi, B. & Spero, M. (2024). Technical report on the Pangram AI-generated text classifier. arXiv:2402.14873.
- Gehrmann, S., Strobelt, H. & Rush, A. (2019). GLTR: Statistical detection and visualization of generated text. arXiv:1906.04043.
- Guo, B. et al. (2023). How close is ChatGPT to human experts? (HC3). arXiv:2301.07597.
- Hans, A. et al. (2024). Spotting LLMs with Binoculars: zero-shot detection of machine-generated text. arXiv:2401.12070.
- Kobak, D. et al. (2025). Delving into LLM-assisted writing in biomedical publications through excess vocabulary. *Science Advances*.
- Li, Y. et al. (2024). MAGE: Machine-generated text detection in the wild. *ACL*.
- Liang, W. et al. (2023). GPT detectors are biased against non-native English writers. arXiv:2304.02819.
- Liang, W. et al. (2024). Monitoring AI-modified content at scale (peer reviews). arXiv:2403.07183.
- Liang, W. et al. (2024). Mapping the increasing use of LLMs in scientific papers. arXiv:2404.01268.
- Mitchell, E. et al. (2023). DetectGPT. arXiv:2301.11305.
- Monroe, B., Colaresi, M. & Quinn, K. (2008). Fightin' words: lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis* 16(4).
- Reinhart, A. et al. (2024). Do LLMs write like humans? Variation in grammatical and rhetorical styles (HAP-E). arXiv:2410.16107.
- Verma, V. et al. (2023). Ghostbuster: detecting text ghostwritten by large language models. arXiv:2305.15047.
- Wikipedia contributors. "Wikipedia:Signs of AI writing"; "Wikipedia:Lists of common misspellings/For machines".
- aihumanizerbenchmark.com, Methodology v1.3.
