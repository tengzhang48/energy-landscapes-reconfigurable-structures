# Codebook and coded records of the twenty studies

These files stand behind Figure S9 and Supplementary Note 3 of the review. They record, for each study, what the paper
gave us, what the agents did, how the work was checked, who took the decisions, and what the comparison supports.

| File | Content |
|---|---|
| `CODEBOOK.md` | the rules given to the agents that coded the case pages |
| `coding/` | the records as the coders wrote them, one file per study (`origami.json` is the inflatable origami, which is not in Table 1) |
| `adjudications.py` | the rulings of the lead agent, each with its reason and the words of the record on which it rests |
| `coded_records.json` | the records after these rulings; Figure S9 is drawn from this file |
| `count_records.py` | recomputes the counts printed in Supplementary Note 3 from `coded_records.json` |

```bash
python records/count_records.py
```

**How to read the evidence.** Each code cites a file, a line and a quotation. `lead_content.py` and `build_page.py` are
the sources of the case pages in [../case_studies](../case_studies/), so the quoted words can be found on the page, unless the page was
revised later. `examples/...` points to the folder in this repository; line numbers may have moved. `evidence/...`,
`external/...`, `records/...` and `the working copy` point to the dated working notes of the
authors. These notes are not part of this repository; the quotation gives the words that were used. The field `manuscript_section` holds the
section numbers of an earlier draft of the review.

**Changed in the code after the records were written.** The record of the clamped strip (`coding/wan.json`) describes a
Python route that followed the rules of MATLAB's solver. For this repository that solver was written again from the
published method (22 December 2026); `examples/buckled_beam/README.md` gives the results of the released code.

**What was changed for publication.** People are named by their role. Where the evidence was a message of the researcher, its
wording is withheld and only the source line is given. No code, count or date was changed.

The records do not support a success rate, a ranking of the papers, a comparison of the speed of agents and
researchers, or a best number of agents.
