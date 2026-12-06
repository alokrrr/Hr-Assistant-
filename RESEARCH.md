# Research note: HR policy assistant

## 1. Chunking

| Option | How it works | Good for | Problem for this handbook |
| --- | --- | --- | --- |
| By Markdown section heading | Keep each numbered policy section together, then split its prose into sentences and tables into rows. | Preserves section citations, exceptions, and table headers. | Very long sections may still need smaller units; an incorrectly formatted heading can be missed. |
| Fixed-size with overlap | Split text every N words/characters and repeat part of each chunk in the next. | Simple and can keep chunks under a model's input limit. | Can separate a policy from its exception, split a table row, or return overlapping duplicate text. |
| Sentence/paragraph chunks | Split at sentence or paragraph boundaries. | Concise evidence snippets and less unrelated text per result. | Alone, it can lose context such as a table's column headings or a section's scope. |

Microsoft's [chunking guidance](https://learn.microsoft.com/en-us/azure/search/vector-search-how-to-chunk-documents) describes fixed-size chunks with overlap and structure-aware splitting. I chose section-aware splitting, with sentences and table rows as retrieval units, and retain each unit's section title and number. Table rows are joined to their column labels before retrieval.

## 2. Retrieval

| Option | How it works | Good for | Problem for this handbook |
| --- | --- | --- | --- |
| Keyword / BM25 | Scores matching terms using term frequency, rarity, and document length. | Exact policy terms, grades, section numbers, and amounts. | A paraphrase or acronym may use different words; common terms can match the wrong policy. |
| Vector search | Embeds questions and passages, then ranks nearby vectors by semantic similarity. | Paraphrases and semantically related wording. | Requires an embedding model; similarity alone can miss exact grade/number details or rank a related but unsupported policy. |
| Hybrid | Combines lexical and vector scores. | Can combine exact identifiers with paraphrase handling. | More dependencies, tuning, and failure modes; still needs an evidence/refusal rule. |

The implementation uses a small, dependency-free BM25-style lexical ranker, with heading emphasis and explicit aliases for terms such as RAM/memory and WFH/work from home. This favors exact numbers and section terminology while handling a few likely paraphrases. Sentence Transformers' [semantic-search overview](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) describes embedding-based retrieval and its strength with synonyms; Okapi BM25's [ranking overview](https://en.wikipedia.org/wiki/Okapi_BM25) describes term-frequency and inverse-document-frequency ranking.

## 3. Stopping made-up answers

The assistant returns a short excerpt from the highest-ranked handbook evidence instead of asking a model to generate facts. It returns "Please ask HR" if there is not enough lexical support, when the question is empty, or when it explicitly asks for an old/superseded policy. Appendix A sections are excluded from retrieval. Table answers retain their header labels, and multi-part answers can include evidence from more than one current section; the returned citation is the section for the first answer part.

This is a conservative baseline, not a proof that every question is covered. Ambiguous leave and insurance questions are now referred to HR rather than answered with one potentially unrelated policy. A wrong refusal is less harmful than an unsupported policy answer, but both should be measured.

## 4. Test set and accuracy

The 35-question set is in [`tests/test_research_set.py`](./tests/test_research_set.py). It has 27 fact questions (including paraphrases and grade-table lookups), five uncovered, superseded, or personal-balance questions, two broad table questions, and one two-part leave question. Expected amounts are extracted from the generated handbook during the test, so the checks follow the student's generated values rather than hard-coding one student's numbers.

The 35-question research-set results below are separate from the broader robustness tests. The final local suite contains 8 supplied sample cases, 35 research cases, and 13 robustness cases. It reported **56 passed, 0 failed, and 0 skipped**, with no pytest warnings.

The robustness tests generated a second handbook in a temporary directory using a different test email. All 8 generated sample questions returned their expected evidence and section (including the expected HR fallback); 5 of the 8 questions had different expected policy values from the submission handbook. The submission handbook and `sample_qa.json` remained unchanged. Additional tests cover combined conditions, ambiguous questions, alternate wording, unsupported and outdated requests, personal balances, missing/malformed handbooks, and table retrieval.

| Measure | Result |
| --- | --- |
| Questions in my test set | 35 |
| Right fact | 30 / 30 covered questions |
| Right section | 30 / 30 covered questions |
| Not covered: said "ask HR" | 5 / 5 |
| Covered, but said "ask HR" by mistake | 0 / 30 |

**Known limitations:** lexical matching and a small alias list can miss unfamiliar paraphrases. Queries containing multiple possible topics can still be ambiguous; the assistant may return more than one short evidence sentence. Only one alternate email-generated handbook was checked, and all test handbooks share the same structure, so these results do not predict hidden-test accuracy.

**What I would try next:** evaluate more paraphrases and multiple-condition questions across several generated handbooks, measure false answers and false refusals separately, and compare the current ranker with a hybrid retriever while preserving exact table/section evidence.
