# GetBY rewrite playbook

Evidence base: log-odds mining over ~49k labeled documents from 7 corpora, mostly formal/academic registers
(gohumanize open-humanizer, HAP-E academic, artnitolog essays, HC3, GPT-wiki-intro, MAGE, AI-text detection pile). Also Kobak et al. 2025 (excess vocabulary in PubMed), Liang et al. 2024 (LLM adjectives
in papers/reviews), Liang et al. 2023 (perplexity bias), Wikipedia "Signs of AI writing", GPTZero/Pangram/Binoculars/
GLTR/DetectGPT/Ghostbuster method papers, and the aihumanizerbenchmark.com v1.3 scoring.

Detectors read three things. Fix all three, in this order.

## 1. Token predictability (perplexity, GLTR, Binoculars): most detector weight
AI text picks the most probable next word again and again. Human academic prose makes more specific, less
predictable choices.
- Swap generic abstractions for the concrete thing already in the source: "various factors" -> name the factors;
  "significant impact" -> say what changed and by how much (only numbers the text already has).
- Prefer exact verbs to stock ones: "plays a crucial role in" -> "drives", "sets", "decides", "accounts for".
- Rewrite stock metaphors as plain statements (landscape, realm, tapestry, journey, beacon, cornerstone, testament).
- Do NOT add typos, slang, odd synonyms (thesaurus-swaps), homoglyphs, zero-width characters or broken grammar.
  Modern detectors (GPTZero Paraphraser Shield, Pangram hard-negative training) catch these. They also hurt the
  grade and the readability score.

## 2. Rhythm (burstiness): GPTZero's second axis
Measured on 14,039 academic/formal/encyclopedic documents (6,447 human, 7,592 AI; median [IQR], mean where the
median is 0 for both):

| signal | human academic | AI academic | GetBY target |
|---|---|---|---|
| sentence-length CV | 0.39 [0.32-0.47] | 0.30 [0.25-0.36] | >= 0.42 |
| mean sentence length | 25 words, wide spread [21-30] | 23 words, narrow [20-26] | keep the author's, widen the spread |
| sentences opening with a transition | 5% [0-13%] | 14% [0-24%] | <= 8% |
| AI-signature words / 100 words | 0.7 [0.2-1.2] | 3.3 [1.3-5.4] | <= 1.2 |
| semicolons / 100 words (mean) | 0.64 | 0.15 | use 1-2 where they fit |
| first person / 100 words (mean) | 0.71 | 0.50 | keep any the author has |
| trailing ", -ing" clause / sentence (mean) | 0.01 | 0.06 | 0 |
| X, Y, and Z triads / sentence | 0.00 [0-0.08] | 0.07 [0-0.16] | <= 1 per paragraph |
| contractions / 100 words (mean) | 0.05 | 0.02 | rare in both; don't add them to academic prose |
| GPT-2 perplexity | 28.5 [23-36] | 18.5 [12-28] | higher via precise, specific wording |

AI sentences cluster at 21-26 words with even structure. Human academic writing mixes long, clause-heavy
sentences with short, blunt ones.
- In each paragraph, put at least one short sentence (5-12 words) next to a long one (30-45 words, using a
  semicolon, a parenthetical, or a "which/because" clause). Never three similar-length sentences in a row.
- Vary the openings. Start sentences with the subject, a dependent clause, a prepositional phrase, a number or a
  quotation. No two adjacent sentences should open the same way.
- Merge two thin sentences into one with a semicolon or "because"; split an overloaded one.
- Paragraphs should vary in length too. Not every paragraph needs a topic sentence plus a summary sentence.

## 3. Style tells (stylometric/lexical): what humans and classifiers notice
| AI habit (mined z-score high) | Human alternative |
|---|---|
| Additionally, / Furthermore, / Moreover, (sentence-initial) | drop it; or "Also," "And", "Beyond that," "On top of this," (rarely) |
| In conclusion, / In summary, / Overall, / Ultimately, | just state the conclusion; or "So," "Taken together," "The upshot:" |
| It is important/crucial/worth noting that X | X. (state it) |
| This highlights/underscores/demonstrates the importance of X | "That matters because..." or cut; fold the point into the prior sentence |
| , highlighting/underscoring/ensuring/fostering/reflecting ... (trailing -ing clause) | cut, or make it its own sentence with a real subject |
| not only X but also Y / not just X, but Y | "X, and also Y" / "X. It also Y." / "both X and Y" (sparingly) |
| plays a crucial/pivotal/vital/key role in | drives, shapes, accounts for, is central to, matters for |
| serves as / stands as / acts as a | is |
| a testament to, a cornerstone of, a beacon of | shows, is basic to, is an example of |
| delve into, explore, navigate the complexities | examine, look at, work through, deal with |
| landscape, realm, tapestry, journey, interplay | field, area, mix, process, relationship (or name it) |
| crucial, pivotal, vital, essential, paramount | key, central, necessary, main (or delete the intensifier) |
| significant(ly) (non-statistical) | large, real, marked, clear; keep "significant" ONLY for statistical significance |
| enhance, foster, bolster, leverage, harness, utilize | improve, build, strengthen, use |
| robust, comprehensive, multifaceted, nuanced, intricate | strong, thorough, complex, detailed (or say how) |
| individuals | people, students, veterans (the actual group) |
| various, diverse, a myriad of, a plethora of | many, several, a range of (or list them) |
| ensure | make sure, guarantee, so that |
| potential(ly), may potentially | could, might (one hedge, not two) |
| commendable, meticulous, innovative, notable, noteworthy | careful, new, worth noting (or cut) |
| showcase, underscore, highlight (verb) | show, point to, make clear |
| X, Y, and Z (rule-of-three triads everywhere) | use pairs, fours, or a single strong item; keep real lists |
| em dash (more than 1 per ~300 words) | comma, colon, parentheses, or a new sentence |
| Uniform "claim -> elaboration -> significance" paragraphs | lead with evidence sometimes; end on a fact, not a moral |

Human-side markers (mined z-score strongly human) to use where they fit naturally: because, so, then, but,
although, since, actually (rarely), concrete numbers and names, plain verbs (get, make, show, find, do, say),
first-person where the genre allows ("I argue", "we find"), "this is", "the same", spelled-out reasoning.

## Academic register rules (do not break)
- Keep every claim, number, statistic, date, name, quotation and citation exactly as written. Keep (Author, Year)
  and [n] citations attached to the claim they support.
- Keep technical terms and defined variables. Don't "simplify" a term of art.
- Keep statistical language exact ("statistically significant", "p < .05", "95% CI").
- Keep the author's hedges where evidence is uncertain. Remove only reflexive, stacked hedges.
- Contractions: don't add them to academic papers. They are rare in both human and AI academic text (about 0.05
  vs 0.02 per 100 words), so adding them buys nothing and breaks register. Keep any the author already has. A
  reflection or discussion post may use a few.
- First person: keep it if the source uses it. Add "I/we" only where the assignment allows it.
- Length: stay within 0.85-1.15x the original (benchmark penalizes <0.6x or >1.4x).
- Meaning: each paragraph's MiniLM cosine to the original should stay >= 0.80. Faithful paraphrases score a median
  of 0.90; below 0.72 counts as meaning drift and is penalized.

## Matching the user's voice (if a sample of their own writing is available)
Grade the sample with --json-only and copy its sentence_len_mean, sentence_len_cv, contractions, first-person rate
and transition-opener rate. Mirror their habitual connectors and paragraph length.

## Ethics line
GetBY is for making the user's own drafts read like the user: drafts they wrote with AI help, or human writing that
detectors flag by mistake (non-native writers get flagged at high rates; Liang et al. 2023 found a 61% false-positive
rate on TOEFL essays). When the user's course or publisher has an AI-use policy, remind them once to follow it. Don't lecture.
