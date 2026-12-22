# Codebook for the evidence matrix of the agents' work (v64 analysis figure), 30 November 2026

> This is the codebook as the coders and the lead agent used it, with the rules that were added later. Its file and
> version names are those of the authors' working copy: v64 to v69 are drafts of the review, `analysis_figure/coding/`
> is [coding/](coding/) here, `adjudication_v65.py` to `adjudication_v69.py` are merged in
> [adjudications.py](adjudications.py), and `make_analysis_figure.py`, `coding_check.txt` and the review folders it
> names are not part of this repository. The figure and the note have other numbers in the published review:
> Figure S9 and Supplementary Note 3.

Purpose. A descriptive figure of the review "Mapping and Navigating Energy Landscapes of Reconfigurable Structures with
AI Agents" summarizes, for each published study whose model we rebuilt, what information we started from, what the
agents did, who took the decisions that changed the work, how the work was checked, and what the comparison supports.
It must not rank the published papers, give a success rate, an agent-versus-human speed, or an optimal number of agents.
Every code must be traceable to our own records; where the records are silent, the code is `not recorded`.

Row unit: one published study of Table 1 of the manuscript (twenty studies, on eighteen case pages; two pages hold two
studies each). The inflatable origami page (Melancon et al. 2021) is a twenty-first study that is not in Table 1; it is
coded the same way and marked `in_table1: false`.

## Sources, in order of preference

1. The case page text: `<case folder>/lead_content.py` (the jumper: `build_page.py`; the capsule: `lead_content.py` in
   `capsule_lead_2026-11-25`). Scenes, the DECISIONS list (when, decision, whose, scene) and the section "What is open".
2. The evidence folder of the case: `evidence/PAPER.md` (what the paper states), `DECISIONS.md`, `TIMELINE.md`,
   `NUMBERS.md`, `MISTAKES.md`, `OPEN.md`, `PRIMARY_CHECK_2026-11-27.md`; and `REVIEW_RESPONSE_*.md` in the case folder.
3. The example's own folder (code, records, check files), found through the paths named in the evidence files; most
   are under `examples/<name>/` or
   `external/`. Read only.

Read files only. Do not run code, do not edit or create any file except your own output files named below, and do not
start helper agents.

## Fields (one JSON object per study)

Each coded field has `code` and `evidence`. `evidence` is a list of one to three strings of the form
`"<path relative to the case folder or absolute>:<line number> — <verbatim quote of at most 25 words>"`.
Quote exactly; if a quote must be shortened, use "..." inside it.

```
{
  "study": "<as in Table 1, e.g. Ilssar and Kochmann (2026)>",
  "key": "<short key given in your brief>",
  "in_table1": true,
  "case_folder": "<folder name>",
  "manuscript_section": "<4, 5, 6, 7 or a list>",

  "start": {
    "equations":   {"code": "stated | partly | not stated | not recorded", "note": "", "evidence": []},
    "parameters":  {"code": "stated | partly | not stated | not recorded", "note": "", "evidence": []},
    "authors_code_or_data": {"code": "code used | data used | code and data used | none | not recorded",
                             "note": "what, and how it was used", "evidence": []},
    "inputs_we_chose": {"code": "none | some", "list": ["each input the model needed that the material we examined did
                         not specify, and that the builder, the lead or the researcher chose or estimated"], "evidence": []}
  },

  "task": {
    "question_set_by": {"code": "researcher | lead agent | builder | shared | not recorded",
                        "question": "<the scientific question or requested comparison, one sentence>", "evidence": []}
  },

  "agent_work": {
    "continuation":   {"code": "yes | no | not recorded", "note": "", "evidence": []},
    "saddle_search":  {"code": "yes | no | not recorded", "note": "methods named in the records", "evidence": []},
    "dynamics":       {"code": "yes | no | not recorded", "note": "", "evidence": []},
    "release_check":  {"code": "yes | partly | no | not recorded",
                       "note": "downhill releases from a computed transition state on both sides, reaching the two minima", "evidence": []},
    "failed_attempt": {"code": "yes | no | not recorded", "note": "an attempt that did not work and is recorded as such", "evidence": []}
  },

  "verification": {
    "example_review":  {"code": "yes | no | not recorded",
                        "note": "a second agent reviewed the example itself (model, code, results) before or while the manuscript used it; name the reviewer and model",
                        "own_code": "yes | no | not recorded  (did that reviewer compute the main quantity with its own code?)",
                        "evidence": []},
    "rerun":           {"code": "yes | no | not recorded",
                        "note": "another agent or the lead reran the builder's existing code or tests and compared outputs", "evidence": []},
    "source_check":    {"code": "yes | no | not recorded",
                        "note": "someone other than the builder checked the model inputs or the compared values against the paper itself (a reviewer reading the paper; the primary check of the page against the paper counts only for the values it re-read from the paper)", "evidence": []},
    "independent_calculation": {"code": "yes | partly | no | not recorded",
                        "note": "a separate implementation or a separate method computed the main compared or added quantity again (not a rerun of the same code); say which quantity", "evidence": []},
    "convergence_or_sensitivity": {"code": "yes | partly | no | not recorded",
                        "note": "mesh or discretization refinement, or sensitivity to a chosen input, on the quantity reported", "evidence": []},
    "scripted_comparisons": {"code": "yes | partly | no | not recorded",
                        "note": "the example's code checks its compared values against stated tolerances and sources (name the file and the count of checks if recorded)", "evidence": []},
    "text_reviews": {"code": "<letters of the page reviews from the library index: A, C, P, S, N>", "note": ""}
  },

  "decisions": [
    {"when": "", "decision": "", "whose_raw": "<the 'whose' text of the page's DECISIONS list>",
     "actors": ["researcher | lead agent | builder | reviewer | co-author | other"]}
  ],
  "consequential_interventions": [
    {"who": "researcher | lead agent | builder | reviewer | co-author", "changed": "interpretation | input | calculation | comparison | acceptance | scope",
     "what": "<one sentence>", "evidence": []}
  ],

  "outcome": {
    "agreement_selected": {"code": "yes | partly | no", "what": "<which quantities agree, with tolerance>", "evidence": []},
    "unresolved_difference": {"code": "yes | no", "what": "<which quantity, and how large>", "evidence": []},
    "added_quantity": {"code": "yes | no", "what": "<transition states, barriers, folds or routes that we computed and the paper does not report>", "evidence": []},
    "central_result_rebuilt": {"code": "yes | partly | no | not recorded", "what": "<the paper's central result in its own terms, and whether we rebuilt it>", "evidence": []}
  },
  "coder_notes": "<anything ambiguous, and every place where you chose between two codes>"
}
```

## Rules

- Code what the records show. A plausible activity that no record mentions is `not recorded`, not `no`.
- `actors` for decisions: "researcher" is the author who directed the work; "lead agent" is the agent leading the work at that time (GPT
  6.2 Astra on 19 November, otherwise the Claude lead session, called the lead, Claude or the Claude lead on the
  pages); "builder" is the agent that wrote the example; "reviewer" is any agent reviewing an example, a page or the
  manuscript (GPT 6.1 Sol, GPT 6.2 Astra as reviewer, Gemini, a Claude Opus reviewer); "co-author" is one of the other
  authors of the review. A shared decision lists every actor named. Copy every row of the page's DECISIONS list;
  for a page with two studies, assign each row to the study it concerns (rows that concern both go to both).
- `consequential_interventions`: at most three per study, the ones that changed an interpretation, an input, a
  calculation, a comparison, an acceptance decision or the scope, with who made them.
- Do not judge the published paper. "not stated" describes what the material we examined gives for our model, not a
  fault of the paper.
- Times are UTC as in the records.

## Output

Write one file per study: `analysis_figure/coding/<key>.json` (UTF-8, valid JSON, no comments), and end your reply with
a list of the files written and, for each study, the two codes you are least sure about.

## Rules applied by the lead for v65 (30 November 2026)

The coders coded by the instructions above, for v64. After ChatGPT's follow-up review of v64 and GPT
6.2 Sol's review of v65, the lead applied the rules below to all twenty studies, with every change and every new code
and its reason in `adjudication_v65.py` (applied by `make_analysis_figure.py`, listed in `coding_check.txt`). Where a
rule below differs from the instructions above, the rule below holds for the figure, the counts and Supplementary Note
12 of v65; the coders' files in `coding/` are kept as written.

- Rows: A row codes the reconstructions on the case page of its study. A code holds for the row when it holds for at
  least one of them, and Supplementary Note 2 names the reconstruction where it holds for one only.
- `example_review` (shown as "reviewer started for the example"): yes when an agent other than the builder was started
  to review the example itself (its model, code or results), as a subagent of the lead or as a separate GPT or Gemini
  run. The circle is filled where that reviewer computed, with code that it wrote, at least one of the quantities
  named for the study under the separate calculation, either with its own implementation of the model or with its own
  scripts on the example's model (REVIEW_IMPL). Checks made by an existing session (the lead checking its own builder,
  or the lead session of another day checking that day's work) are not counted here; where the records show them, they
  appear as reruns or separate calculations.
- `independent_calculation` (coverage rule): For each study the principal compared quantity is our value of the main
  quantity that we compare with a published value, and the principal added quantity is the main transition state,
  barrier or route that we added. Each is recorded as recomputed by a separate implementation or a separate method in
  full, at sampled points only, or not (COVERAGE). yes when both were recomputed in full; partly when at least one was
  recomputed in full or at sampled points; no when neither (for a study without an added quantity, the compared
  quantity alone).
- `inputs_we_chose`, shown as a yes/no code "inputs estimated by us": yes when the model needed at least one input
  that the material we examined did not specify, or specified in two different ways, and that we estimated or chose.
  An input is a physical or geometric parameter, a boundary or loading condition, or a detail of the protocol of a
  compared calculation. Solver and discretization settings, criteria for reading or classifying results, protocols of
  demonstrations that we added, assumptions of the paper's own model and changes of the model are not counted
  (NOT_INPUTS, MODEL_CHANGES).
- `model_differs` (new, coded by the lead for all twenty studies): yes when our model differs deliberately in kind
  from the model behind the published values with which we compare (its dimension, constitutive law or structural
  theory, idealized supports, loads or parts), or when the published values come from a method that is not a
  mechanical model, such as a superposition of measured curves. Differences of input are counted under estimated
  inputs.
- `agreement_selected`: yes where every comparison made against a tolerance stated before or with it passes; partly
  where some fail, or where the comparisons were reported as differences without tolerances; no where none agrees. A
  difference reported without a tolerance is recorded under unresolved difference.
- `unresolved_difference` (shown as "unresolved difference from a published value"): yes when a difference between our
  model and a published value (a printed number, a figure, the authors' data or a measurement) remains unexplained,
  including differences reported without a verdict. Our own internal checks are not counted.
- `central_result_rebuilt`: The central result is the result that the paper presents as its main finding, in the
  paper's terms. yes where our model reproduces it; partly where it reproduces part of it, or reproduces it in a
  reduced model; no where it was not attempted or not reproduced. A supporting result alone does not count.
- `decisions`: An entry of a decision table counts for each actor whom the case page names as taking, proposing,
  recommending, approving or confirming that decision, or a named part of it; the attribution and the decision text
  are both read. An actor named only as the source of an earlier instruction, question, remark, finding or rule is
  recorded as having prompted the entry. An approval counts for the decisions that the approved proposal listed. Where
  an entry gives the lead's reading of a message of the researcher, the record of the message decides: if the message
  asked for the action or decided its substance, the researcher counts; otherwise the message prompted it. The same
  message is treated in the same way on every page. An entry that one page lists for two studies is one entry.
  This replaces "A shared decision lists every actor named" above and the rule of v64 that counted a row for the
  researcher whenever its text named the researcher; each entry also records who prompted it (`prompted_by`).


## Rules changed for v66 (30 Nov 2026, after ChatGPT's review of v65)

The matrix is now Supplementary Figure S15 in the sources (Figure S7 in the page). Two rules changed; both are applied in
`adjudication_v66.py`, and the coders' records stay as written.

- `equations` (R1 of the review): stated when the material that we examined states the equations of the published
  model behind the compared values (its energy or governing equations, constitutive law, and boundary, contact and
  loading conditions), or, where the published values come from a method that is not a mechanical model, the rule of
  that method; partly only when a named equation or condition of that model is not stated. That our reconstruction uses
  another formulation, or computes a quantity that the paper does not, is recorded in the model column. Under this rule
  the probed hemisphere, the swimmer and the rod assembly change from partly to stated (`EQUATIONS`, with the lines of
  the records); the lattice (hyperelastic law not named) and the offset-beam jumper (pusher shape and contact law not
  stated) stay partly. Result: 18 stated, 2 partly.
- `model_differs` (R2): where the compared values come from more than one published model, a difference in kind from
  any of them counts. The friction strip changes to yes, because its post-slip forces, slip strains and tip positions
  are compared with the paper's simulated chain of spheres, which is extensible and has contact along its length. The
  other nine rows coded no were checked for a second comparator of another kind and none was found. Result: 10 of 20.

## Rule applied again for v67 (30 Nov 2026, after ChatGPT's review of v66)

- `equations`, swimmer: the cell is read against the comparison that the row makes. The compared values are the
  paper's energy curves of its Fig. 2C, which come from processing the measured fixture force; the material that we
  examined does not state that processing (the integration over the travel and the dimensional stroke; swimmer
  evidence PAPER.md:43 and :150). The paper's Cosserat rod equations describe the frame's geometry, which we did not
  compare. The cell is therefore partly, the coder's code (`EQUATIONS_NOTES`); v66 had coded it stated from the rod
  model, a different source calculation. Result: 17 stated, 3 partly. The model column of the swimmer stays yes, its
  reason now naming the same comparator.

## Rules applied for v69 (3 December 2026, after the three reviews of v68)

The three reviews of v68 (GPT 6.2 Astra on the text and on the figures and tables, Gemini 4 Neon; the lead's checks in
`manuscript_v68_2026-12-02/reviews_v68_2026-12-03/*/CHECK_BY_LEAD.md`) found four codes applied unevenly. The lead wrote
the rules below, which were applied to all twenty studies in `adjudication_v69.py` (`QUESTION`, `PAPER_CHOSEN`,
`AGREEMENT`, `REVIEW_WRITTEN`, `UNRESOLVED`, each change with the old and new code, the reason and the quotations of the
case records; codes kept under the rules are in the `*_NOTES` tables). They replace the wording of v65 for
`agreement_selected`, `unresolved_difference` and the first sentence of `example_review`; the rest of v65's reviewer rule
(the filled circle, checks by an existing session) stands. The coders' records in `coding/` are kept as written. The
rules, verbatim:

- `question_set_by`: The question of a reconstruction is what it was to compute and compare (its task, for example
  "reproduce the paper's Fig. 3, then compute the transition states and barriers between A and B"). Code who stated that
  question in the records: "researcher" if the researcher (or a co-author) stated it; "lead agent" if the lead or
  coordinating agent stated it, including when the researcher only asked for the programme or for more papers of a
  kind, chose the paper or the builder model, approved, or gave a general go; "builder" if a builder fixed it; "shared"
  only when the researcher and an agent each stated a part of the question itself (for example, the researcher added the
  landscape part to the agent's reproduction task).
- New field: paper_chosen_by (researcher / lead agent / shared / not recorded) from the same records: who proposed or
  chose the published paper. Applied as: researcher where the researcher or a co-author supplied, uploaded or named the
  paper; shared where the researcher picked it from papers that the lead agent proposed; lead agent where the lead or
  coordinating agent proposed or took it and the researcher at most approved, as an approval counts in the rule above.
- `agreement_selected`: "yes" when at least one comparison with a published value was made against a tolerance stated
  before or with it, and every such comparison passes under the tolerance in the final record; "partly" when at least
  one such comparison fails, or when no comparison had a stated tolerance (all were reported as differences); "no" when
  no comparison agrees. A comparison that the record reclassified as not like for like counts as a difference, and the
  reclassification is reported in the reason. A tolerance set after the values were seen counts as stated, with its
  disclosure reported in the reason. Differences reported without a tolerance do not change this code; they belong to
  unresolved_difference.
- `example_review`: "yes" when a separate reviewer agent was started on the example and its findings reached the record;
  add a subfield or note "written" (yes/no) for whether it wrote a final review.
- `unresolved_difference`: "yes" when a difference between our model and a published value (printed number, figure, the
  authors' data or a measurement) remains unexplained, its cause not established, including differences reported without
  a verdict; "no" when every such difference has an established cause or none exists. Differences between two of our own
  calculations (internal cross-checks) are not counted.
- Figure: section rules only where the first section number changes (the row of Wan et al., "5, 6", lies in Section 5);
  the caption states both denominators of the decision bars (270 distinct entries; 14 belong to two studies of one page
  and are drawn in both rows, 284 marks).

Results. Question: lead agent 15, shared 4, researcher 1 (v68: 10, 9, 1); the straw, the strip of Wan et al., the probed
hemisphere, the curved rod and the friction strip change from shared to lead agent. Paper: lead agent 12, researcher 7,
shared 1. Agreement: yes 9, partly 11 (v68: 5, 15); the strip of Wan et al. (17-degree comparisons reclassified as not
like for like on 12 Nov), the cylinder (checks against the authors' data, two widened after a failing run), the creased
ring (one toleranced comparison, set after the values were seen) and the swimmer change from partly to yes. Reviewer:
13 yes, of which 12 wrote a final review; the reviewer of the multi-compatible trusses wrote none. Unresolved: yes 19,
no 1 (v68: 18, 2); the curved rod changes to yes (its difference from the measured snaps is attributed by the paper to
imperfections, not established); the dimpled shells stay yes for the difference from the paper's computed line, whose
cause (dimple shapes scaled from 207 µm) is attributed but not established, and the offset from the measurements, and
no longer for the internal cross-check.
