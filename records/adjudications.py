"""Rulings of the lead agent on the coded records of the twenty studies.

The coders' records in coding/ are kept as they were written. Every change of a code, every new code and the attribution of every
decision entry that names more than one party are set here, each with its reason and the words of the record on which
it rests; the result is coded_records.json. The rules are in RULES. Codes that were questioned and kept are listed in
the *_NOTES tables with the reason. Evidence is given as 'path:line — quotation' (see README.md) or as (field, index),
which takes the coder's quotation of that field. "v64" to "v69" name drafts of the review.
"""

RULES = {
    'rows': 'A row codes the reconstructions on the case page of its study. A code holds for the row when it holds for at '
            'least one of them, and Supplementary Note 2 names the reconstruction where it holds for one only.',
    'question': 'The question of a reconstruction is what it was to compute and compare (its task, for example "reproduce '
                'the paper\'s Fig. 3, then compute the transition states and barriers between A and B"). Code who stated '
                'that question in the records: "researcher" if the researcher (or a co-author) stated it; "lead agent" if '
                'the lead or coordinating agent stated it, including when the researcher only asked for the programme or '
                'for more papers of a kind, chose the paper or the builder model, approved, or gave a general go; "builder" '
                'if a builder fixed it; "shared" only when the researcher and an agent each stated a part of the question '
                'itself (for example, the researcher added the landscape part to the agent\'s reproduction task). (v69)',
    'paper_chosen_by': 'paper_chosen_by (researcher / lead agent / shared / not recorded) from the same records: who '
                       'proposed or chose the published paper. (v69)',
    'reviewer': '"yes" when a separate reviewer agent was started on the example and its findings reached the record; add '
                'a subfield or note "written" (yes/no) for whether it wrote a final review. (v69) '
                'Kept from v65 where it does not conflict: the reviewer is an agent other than the builder, started to '
                'review the example itself (its model, code or results), as a subagent of the lead or as a separate GPT '
                'or Gemini run. The circle is filled where that '
                'reviewer computed, with code that it wrote, at least one of the quantities named for the study under the '
                'separate calculation, either with its own implementation of the model or with its own scripts on the '
                'example\'s model (REVIEW_IMPL). Checks made by an existing session (the lead checking its own builder, or '
                'the lead session of another day checking that day\'s work) are not counted here; where the records show '
                'them, they appear as reruns or separate calculations.',
    'separate_calculation': 'For each study the principal compared quantity is our value of the main quantity that we '
                            'compare with a published value, and the principal added quantity is the main transition '
                            'state, barrier or route that we added. Each is recorded as recomputed by a separate '
                            'implementation or a separate method in full, at sampled points only, or not (COVERAGE). yes '
                            'when both were recomputed in full; partly when at least one was recomputed in full or at '
                            'sampled points; no when neither (for a study without an added quantity, the compared quantity '
                            'alone).',
    'estimated_inputs': 'yes when the model needed at least one input that the material we examined did not specify, or '
                        'specified in two different ways, and that we estimated or chose. An input is a physical or '
                        'geometric parameter, a boundary or loading condition, or a detail of the protocol of a compared '
                        'calculation. Solver and discretization settings, criteria for reading or classifying results, '
                        'protocols of demonstrations that we added, assumptions of the paper\'s own model and changes of '
                        'the model are not counted (NOT_INPUTS, MODEL_CHANGES).',
    'equations': 'stated when the material that we examined states the equations of the published model behind the '
                 'compared values (its energy or governing equations, constitutive law, and boundary, contact and loading '
                 'conditions), or, where the published values come from a method that is not a mechanical model, the rule '
                 'of that method; partly when a named equation or condition of that model is not stated. That our '
                 'reconstruction uses another formulation, or computes a quantity that the paper does not, is recorded in '
                 'the model column and is not a missing equation (v66).',
    'model_differs': 'yes when our model differs deliberately in kind from the model behind the published values with '
                     'which we compare (its dimension, constitutive law or structural theory, idealized supports, loads or '
                     'parts), or when the published values come from a method that is not a mechanical model, such as a '
                     'superposition of measured curves. Where the compared values come from more than one published model, '
                     'a difference in kind from any of them counts (v66). Differences of input are counted under estimated '
                     'inputs.',
    'agreement': '"yes" when at least one comparison with a published value was made against a tolerance stated before or '
                 'with it, and every such comparison passes under the tolerance in the final record; "partly" when at '
                 'least one such comparison fails, or when no comparison had a stated tolerance (all were reported as '
                 'differences); "no" when no comparison agrees. A comparison that the record reclassified as not like for '
                 'like counts as a difference, and the reclassification is reported in the reason. A tolerance set after '
                 'the values were seen counts as stated, with its disclosure reported in the reason. Differences reported '
                 'without a tolerance do not change this code; they belong to unresolved_difference. (v69; replaces the '
                 'wording of v65)',
    'unresolved_difference': '"yes" when a difference between our model and a published value (printed number, figure, '
                             'the authors\' data or a measurement) remains unexplained, its cause not established, '
                             'including differences reported without a verdict; "no" when every such difference has an '
                             'established cause or none exists. Differences between two of our own calculations (internal '
                             'cross-checks) are not counted. (v69; replaces the wording of v65)',
    'central_result': 'The central result is the result that the paper presents as its main finding, in the paper\'s '
                      'terms. yes where our model reproduces it; partly where it reproduces part of it, or reproduces it '
                      'in a reduced model; no where it was not attempted or not reproduced. A supporting result alone does '
                      'not count.',
    'decisions': 'An entry of a decision table counts for each actor whom the case page names as taking, proposing, '
                 'recommending, approving or confirming that decision, or a named part of it; the attribution and the '
                 'decision text are both read. An actor named only as the source of an earlier instruction, question, '
                 'remark, finding or rule is recorded as having prompted the entry. An approval counts for the decisions '
                 'that the approved proposal listed. Where an entry gives the lead\'s reading of a message of the '
                 'researcher, the record of the message decides: if the message asked for the action or decided its '
                 'substance, the researcher counts; otherwise the message prompted it. The same message is treated in the '
                 'same way on every page. An entry that one page lists for two studies is one entry.',
}

ROW_SCOPE = {   # rows of Table 1 with more than one reconstruction
    'cylinder': 'the cylinder; the shallow cap under a probe (Section 5 in v68, Figure S4) has no case page and is not coded',
    'wan': 'the clamped strip and the two-bar truss; the review and the separate calculation concern the strip',
    'jumper': 'the single thick cap and the two-cap actuator; the added landscape concerns the single cap',
}

# ------------------------------------------------------------------ reviewer agent started for the example
# (code, own_code, reason, evidence); studies not listed keep the coder's code
REVIEW = {
    'straw': ('no', 'no', 'No reviewer was started for the straw; the lead checked the example itself (reruns of the tests '
              'and scripts, the energy and both thresholds derived by hand), which the rerun and separate-calculation '
              'columns record.', [('verification.example_review', 0), ('verification.example_review', 1)]),
}
REVIEW_NOTES = {   # borderline studies whose code stays, with the reason under the rule
    'rod': 'the Claude session checked GPT\'s work on 19 Nov by rerunning the example\'s checks and asked for a review, '
           'which was not made; no reviewer was started for the example',
    'assembly': 'the Claude session looked at the assembly figure on 19 Nov and asked for a review, which was not made; '
                'the records show no rerun',
    'offset': 'the Claude session reran the example on 19 Nov and asked for a review, which was not made',
    'swimmer': 'the Claude session reran the example on 19 and 20 Nov and asked for a review by another model, which was not made',
    'lattice': 'the second builder read the first builder\'s code while finishing the work; no reviewer was started',
    'dimpled': 'only the builder ran the computations; the reviews of 23 and 24 Nov concerned the manuscript',
    'cylinder': 'GPT 6.1 Sol was started twice to review the port (code and tests) and computed no energies: yes, without its own code',
}
REVIEW_IMPL = {   # for a filled circle: how the reviewer computed, and what
    'capsule': ('own model', 'critical volumes and barriers, by shooting on the paper\'s shape equations'),
    'probed_hemisphere': ('own model', 'buckling pressure, with its own shell model; saddle and probe work on the example\'s model'),
    'wan': ('own model', 'energies and the index-one state of the strip, with its own energy, Newton and continuation'),
    'three_bit': ('own model', 'final states, summed barriers and transition states, with its own transcription of the paper\'s equations'),
    'chain': ('own model', 'front speed, stationary states and barriers, with a second beam model and its own integration'),
    'friction': ('own model', 'slip threshold and indices, with its own shooting code'),
    'creep': ('own model', 'snap times, energy criterion, barrier and fold, with its own code in the paper\'s variables'),
    'jumper': ('own scripts on the example\'s model', 'indices, connections and barrier exponent of the single cap'),
    'truss': ('own scripts on the example\'s model', 'saddles and the first barrier, the latter with a five-node plate'),
    'ring': ('own scripts on the example\'s model', 'indices at sampled states and the two barriers at 79.66°'),
    'ribbon': ('own scripts on the example\'s model', 'transition states, barriers and fold exponents'),
    'magnetic': ('own scripts on the example\'s model', 'reference energy and forces, the zero-field transition state and one fold'),
}

# ------------------------------------------------------------------ separate calculation: coverage of both quantities
# key: (principal compared quantity, level, principal added quantity or None, level); level 'full', 'sampled' or 'no'
COVERAGE = {
    'straw': ('thresholds and counts of stationary points', 'full', 'barrier values', 'no'),
    'capsule': ('critical volumes and edge curvature', 'full', 'barriers at the critical volumes', 'full'),
    'probed_hemisphere': ('buckling pressure', 'full', 'transition state and barrier', 'full'),
    'wan': ('energies of the strip', 'full', 'the index-one state and its energy', 'full'),
    'cylinder': ('our barrier, computed by the authors\' Fortran and by the port', 'full',
                 'the exact index of the transition state and the saddles near it (computed by the port only; the authors\' '
                 'stored value is the lowest eigenvalue)', 'no'),
    'lattice': ('force limit, work and stiffness', 'no', 'transition state and barrier', 'full'),
    'jumper': ('pressure-volume curves and released energies', 'no', 'indices and barrier exponent of the single cap', 'full'),
    'truss': ('barriers against the paper\'s sources', 'full', 'transition states of the six connections', 'full'),
    'rod': ('thresholds of the second instability', 'full', 'transition state and barriers', 'full'),
    'assembly': ('snap displacements', 'no', None, None),
    'ring': ('energies of the families and the ends of the range', 'no', 'indices and barriers along the transition-state family', 'sampled'),
    'offset': ('forces and strokes of the pushes', 'no', 'wells, transition states and barriers of the unloaded strip', 'full'),
    'ribbon': ('fold angles', 'full', 'transition states and barriers', 'full'),
    'three_bit': ('final states, summed barriers and stiffness bounds', 'full', 'nine transition states', 'full'),
    'magnetic': ('switching angles against the authors\' logs', 'no', 'windows and barriers under field (one fold and the zero-field barriers)', 'sampled'),
    'chain': ('front speed', 'full', 'stationary states and barriers of the chain', 'full'),
    'swimmer': ('work along the test fixture', 'no', 'barriers of the arm (two methods, one energy)', 'full'),
    'friction': ('slip threshold at four compressions', 'full', 'transition state and its index', 'full'),
    'creep': ('snap times and the energy criterion', 'full', 'barrier and fold of the drawn case', 'full'),
    'dimpled': ('knockdown', 'no', 'barrier (a second method of the builder)', 'full'),
}

# ------------------------------------------------------------------ inputs: entries of the coders' lists that are not estimated inputs
MODEL_CHANGES = {   # indices into start.inputs_we_chose.list: changes of the model, moved to the model column
    'lattice': [0],           # plane strain for the 3D block
    'assembly': [1, 2],       # independent ideal rods between parallel frames; perfect rods with ideal clamps
    'swimmer': [2, 3, 4, 7],  # rigid clamped roots; pin at the tip; strain-free strips; fluid models of our own
}
NOT_INPUTS = {   # indices into the same list: entries that are not inputs under the rule, with the kind
    'straw': {0: 'a solver setting (the actuator step)'},
    'cylinder': {1: 'an operating choice (the depth used to reach the dimpled state)', 2: 'a discretization setting (the mesh)'},
    'lattice': {5: 'a reading convention of the compared quantities'},
    'truss': {4: 'a reading of the measured traces'},
    'rod': {0: 'the condition of a barrier that we added', 1: 'an assumption of the paper\'s own model (constant natural curvature)',
            3: 'a screen for our added six-rod unit'},
    'assembly': {3: 'a method of estimating frequencies'},
    'ring': {2: 'a discretization setting (the mesh)', 3: 'a numerical device (ghost rows)', 6: 'a reading convention (units of the comparison)'},
    'offset': {3: 'an assumption shared with the paper\'s elastica'},
    'ribbon': {2: 'a criterion for reading the results (arrival)'},
    'three_bit': {1: 'a definition for reading the results (the barrier)', 2: 'a reading convention (the normalization)'},
    'swimmer': {5: 'a choice of units'},
    'friction': {2: 'the protocol of a demonstration that we added'},
    'creep': {0: 'a criterion for classifying the results (an immediate snap); the case records state every input of the model'},
    'dimpled': {1: 'a reading choice (the profile cut)', 2: 'a criterion for reading the results (the window of the maximum)'},
}

# ------------------------------------------------------------------ equations of the published model (v66, R1)
# (code, reason, evidence) for the codes changed under RULES['equations']; the other partly codes stay, with the
# equation or condition of the published model that is not stated (EQUATIONS_NOTES)
EQUATIONS = {
    'probed_hemisphere': ('stated', 'The paper states its published finite element model: an incompressible neo-Hookean '
                          'shell with its modulus and Poisson\'s ratio, S4R elements with the mesh, a quarter shell with '
                          'symmetry conditions, clamped at the equator, a rigid indenter with hard frictionless contact, '
                          'and the loading by a live pressure followed by the imposed indentation; the record names no '
                          'equation or condition of that model as missing. The coder\'s partly rested on the absence of a '
                          'shell energy for our axisymmetric model, which the model column records.',
                          [('start.equations', 0),
                           'evidence/PAPER.md:42 — The shell is clamped at its equator.',
                           'evidence/PAPER.md:46 — one–half of the hemispherical shell (hence, a quarter of the shell), with symmetric boundary conditions',
                           'evidence/PAPER.md:46 — rigid indenter discretized by R3D4 rigid elements',
                           'evidence/PAPER.md:46 — A hard and frictionless contact',
                           'evidence/PAPER.md:47 — the shell was loaded by a uniform live pressure applied on its outer surface']),
    'assembly': ('stated', 'The published assembly curve comes from a stated rule, the superposition of the measured '
                 'responses of the single rods, which the authors checked against a measured three-rod assembly; the '
                 'paper has no mechanical model of the assembly, which the model column records, and the coder\'s partly '
                 'rested on that absence and on our use of the companion paper\'s rod theory.',
                 [('start.equations', 1),
                  'evidence/PAPER.md:176 — displacement curve was estimated by superposing the experimentally measured responses of the individual constituent',
                  'evidence/PAPER.md:178 — unloading curves of this assembly showed close agreement with the corresponding superposed curves (Figure S10)']),
}
EQUATIONS_NOTES = {
    'lattice': 'kept partly: the paper does not name the hyperelastic law of its three-dimensional finite element model',
    'offset': 'kept partly: the paper does not state the shape of its rigid pusher or the contact law of its finite element '
              'model; the elastica equations of its supplement, printed as images, are not counted as missing',
    'swimmer': 'kept partly (v67): the compared values are the paper\'s energy curves of its Fig. 2C, which come from '
               'processing the measured fixture force, and the material that we examined does not state that processing '
               '(the integration over the travel and the dimensional stroke; evidence/PAPER.md:43 and '
               'PAPER.md:150); the paper\'s Cosserat rod equations describe the geometry of the frame, which we did '
               'not compare. v66 coded stated from the rod model, a different source calculation (ChatGPT\'s review of v66)',
}

# ------------------------------------------------------------------ model differs from the published one
# (code, what, evidence); evidence None takes the coder's quotations of start.equations
MODEL = {
    'straw': ('no', 'the paper\'s frustum model, which governs the compared thresholds and energies; the actuation work is '
              'compared with a quasi-static run, where the paper\'s forward model is damped', None),
    'capsule': ('no', 'the paper\'s axisymmetric energy and shape equations', None),
    'probed_hemisphere': ('yes', 'an axisymmetric Hookean shell with an imposed displacement of the pole, where the paper\'s '
                          'simulations use a three-dimensional incompressible neo-Hookean shell and a rigid indenter',
                          [('start.equations', 0), ('start.equations', 1), ('start.inputs_we_chose', 1)]),
    'wan': ('no', 'the authors\' energy, mesh and element', None),
    'cylinder': ('no', 'the authors\' lattice-spring energy and code, ported', None),
    'lattice': ('yes', 'a two-dimensional plane-strain model, where the paper\'s model is three-dimensional',
                [('start.equations', 1), ('start.inputs_we_chose', 0)]),
    'jumper': ('no', 'the paper\'s axisymmetric finite elements with its Gent law; its unstated clamped base and cavity '
               'closure are inputs that we chose', None),
    'truss': ('yes', 'the paper\'s pin-jointed truss, written by our builder from the paper\'s equations and the authors\' '
              'design files, with a moving plate of four joints where the paper\'s configuration has a fifth point, a '
              'deviation of our setup', ['evidence/PAPER.md:197 — four joints, triangulated with four edges and one diagonal (node 0-2) ... the paper\'s CFG has a fifth point P']),
    'rod': ('no', 'the paper\'s Kirchhoff rod theory; the full rod without the paper\'s small pre-twist admits modes that the '
            'paper\'s half rod excludes, a numerical choice stated in the setup', [('start.equations', 0), 'evidence/PAPER.md:238 — perfect geometry, no pre-twist']),
    'assembly': ('yes', 'independent ideal rods between parallel frames, summed without contact, where the published curve '
                 'superposes measured curves of single rods and the paper gives no mechanical model',
                 [('start.equations', 1), ('start.equations', 2), ('start.inputs_we_chose', 1)]),
    'ring': ('yes', 'a discrete shell of finite width (the researcher\'s choice), where the paper uses a discrete Kirchhoff rod',
             [('start.equations', 0), ('start.equations', 1)]),
    'offset': ('yes', 'a planar inextensible elastica pushed by a frictionless point tip, where the paper\'s computed forces '
               'come from two-dimensional beam finite elements with a rigid pusher',
               ['evidence/PAPER.md:174 — Our own model choices (not the paper\'s): a planar inextensible elastica ... instead of a 2D Abaqus beam ... instead of the paper\'s rigid body of unstated shape']),
    'ribbon': ('no', 'the paper\'s anisotropic discrete elastic rod', None),
    'three_bit': ('no', 'the paper\'s rigid-panel model, transcribed from its Eqs. 1-13', None),
    'magnetic': ('yes', 'a width-reduced version of the authors\' lattice model, built from their deposited files',
                 ['lead_content.py:216 — Our width-reduced model, built from the authors\' files, ends each stage in the shapes of the paper\'s Fig. 2 and Fig. S3']),
    'chain': ('no', 'the paper\'s chain equation with its unit potential, read from its Fig. 3A (an input)', None),
    'swimmer': ('yes', 'the compared energies come from the paper\'s processing of measured fixture forces, not from a '
                'mechanical model, and our arm is an idealized model of two strips joined by a pin at the tip on rigid '
                'clamped roots, where the paper\'s rod model of its twelve-beam frame gives the geometry only (v67: the '
                'comparator named)', [('start.equations', 0), ('start.equations', 1), ('start.inputs_we_chose', 2)]),
    'friction': ('yes', 'the paper\'s planar inextensible elastica with Coulomb friction for the exact slip threshold; the '
                 'post-slip forces, the slip strains and the tip positions that we compare, read from its Figs. 2, 3a and '
                 '4c, come from the paper\'s simulated chain of spheres, which is extensible, with excluded volume and a '
                 'Lennard-Jones contact at every sphere, and which we did not rebuild (v66; v65 coded no, from the elastica '
                 'comparison alone)',
                 ['evidence/PAPER.md:41 — was discretized into a chain of N spheres with a bond length, b0.',
                  'evidence/PAPER.md:181 — the pinned/slipped/partially slipped grid of Fig. 2 (simulation, read)',
                  'evidence/PAPER.md:182 — forces of Fig. 3a (simulation, read); the slip strain and tip position of Fig. 4c (simulation, read).',
                  'evidence/PAPER.md:199 — the paper\'s simulation chain is extensible,',
                  'evidence/PAPER.md:200 — with excluded volume, a Lennard-Jones contact at every sphere and random initial noise, and was not rebuilt']),
    'creep': ('no', 'the paper\'s standard linear solid, rewritten with an internal variable, which the reviewer checked '
              'against the paper\'s Eqs. 3 and 5', None),
    'dimpled': ('yes', 'an axisymmetric Hookean shell energy on the meridian, reused from the probed hemisphere, where the '
                'paper uses neo-Hookean solid finite elements and a reduced shell theory', [('start.equations', 1)]),
}

# ------------------------------------------------------------------ outcome codes changed under the written rules
# v69, under RULES['unresolved_difference']: (old code, new code, reason, evidence); the make script checks the old code
UNRESOLVED = {
    'rod': ('no', 'yes',
            'Our rod model, like the paper\'s theory, snaps later and at higher force than the measured rods (measured '
            'snaps at a shortening of about 0.65, 0.63 and 0.50 of the length against 0.752, 0.654 and 0.588; buckling '
            'load 0.048 N measured against 0.078 N), a difference from measurements that the records report without a '
            'verdict. The '
            'paper attributes it to geometric imperfections; our model has none, and no record tests the attribution or '
            'relates our model to the measured snap, so its cause is not established. The coder\'s no rested on the '
            'agreement with the paper\'s theory alone.',
            ['lead_content.py:147 — The single rods agree with the paper\'s theory and, like it, snap later and at higher force than the measured rods, which the paper attributes to geometric imperfections.',
             'evidence/NUMBERS.md:22 — Leanza attributes the lower measured buckling load to "geometric imperfections" (p. 4).',
             'evidence/OPEN.md:73 — No imperfection was modelled. Leanza\'s own experiments snap earlier than its theory (NUMBERS N1), in the same direction as',
             'evidence/OPEN.md:53 — relates it to the experimental snap near Δ/L ≈ 0.65 (pixel reading), ... which is earlier than the paper\'s and our threshold of 0.752.']),
}
# the text of the open difference for a code changed to yes, where the coder's text described none (printed in the table)
UNRESOLVED_WHAT = {
    'rod': 'The measured rods snap at a shortening of about 0.65, 0.63 and 0.50 of their length, where our rod model and the '
           'paper\'s theory give 0.752, 0.654 and 0.588, and their measured buckling load is 0.048 N against 0.078 N in '
           'theory (0.0788 N in our model). The paper attributes the difference to geometric imperfections, which our '
           'model does not contain; the attribution was not tested.',
}
# codes kept under the v69 rule: reason, or (reason, evidence)
UNRESOLVED_NOTES = {
    'dimpled': ('kept yes (v69 rule, decided from the records): the failed internal cross-check of the barrier is not '
                'counted. The difference from Lee\'s computed line for the 585 µm mold (−2.2 % at a depth of 0.2 '
                'thickness to +8.4 % at 2.5) is reported without a verdict, as not like for like: our model scales the '
                'three dimple shapes printed at 207 µm to all depths and leaves out their widening. The builder\'s record '
                'finds differences of 0 to 1 % at 0.90, the depth where the scaled shape is exact, which supports this '
                'attribution; but no calculation with the paper\'s widened shapes was made (the paper prints none), and '
                'the case records list the departure among the open items. Its cause is attributed, not established. '
                'The model also lies on average 0.015 to 0.037 above the measurements, reported without a verdict and '
                'attributed to intrinsic defects that the model does not contain. (v67 had kept yes, partly for the '
                'internal cross-check.)',
                ['evidence/NUMBERS.md:59 — Ours vs Lee\'s FEM line (not like for like) | none | 585 ... to +8.4 % (2.5); exact shape only at',
                 'records/AGENT_O_RECORD.md:277 — Ours vs Lee\'s FEM lines (reported, not like for like): -2 % at ... 585 um; our fixed-shape approximation is exact only at ... where the differences are 0-1 %.',
                 'evidence/OPEN.md:91 — Measurements: the model uses the ... it departs from Lee\'s own FEM ... and the 6.6 % thickness variation are not modelled. The model lies on average 0.015 to 0.037 above the',
                 'lead_content.py:103 — The cross-check of the barrier by integration along the branch misses its tolerance near the fold, and the cause is not established.']),
    'straw': ('kept no (v69 rule): no comparison falls outside its tolerance. The values read from the paper\'s Fig. 4(e) '
              'are set beside the model without a reading accuracy, at differences of 0.5 % or less in force and 0.025 cm '
              'or less in position; the record does not treat them as a discrepancy, and no other difference from a '
              'published value is recorded.',
              ['evidence/NUMBERS.md:27 — snap positions, Fig. 4(e) | 0.415/0.818/1.225 and 0.894/0.500/0.108 cm against about 0.42/0.81/1.20 and 0.88/0.50/0.11 | none set | "not checked"',
               'evidence/NUMBERS.md:28 — peak forces, Fig. 4(e) | 13.66/13.93/14.21 N against about 13.7/14.0/14.2 | none set | "not checked"']),
}
CENTRAL = {
    'creep': ('partly', 'the paper\'s main finding covers the truss and a viscoelastic arch, and our example rebuilt the truss only',
              ['evidence/PAPER.md:43 — a viscoelastic arch by the method of lines (Section 4, pp. 24-32; not in our example)']),
}

# ------------------------------------------------------------------ wording in the coders' texts that the tables print
TEXT_FIXES = [
    ('magnetic', 'outcome.unresolved_difference.what', 'at 0.02 that switch moves from 16.7 to 63.0 degrees',
     'at 0.02 the corresponding quasi-static fold moves from 16.7 to 63.0 degrees',
     'the event at 0.02 is the quasi-static fold, as Section 6 and Table 2 say'),
    ('three_bit', 'consequential_interventions.2.what',
     'The lead took the contact penalty to its stiff limit in a second working copy: the second-transition barriers rise 9.8 and 13.1 times and their sums 9.3 and 9.8 times, so in the rebuilt model the printed barriers belong to the paper\'s penalty rather than to hard contact.',
     'The lead raised the contact penalty factor to 10⁵ and 10⁶ in a second working copy: at 10⁶ the second-transition barriers rise 9.8 and 13.1 times and their sums 9.3 and 9.8 times, so in our transcription the summed barriers depend on the penalty and the comparison with the printed values holds at the paper\'s penalty only.',
     'the runs went to a penalty factor of 10⁶, the largest tested, as the case page records (scene 5); the sentence describes our transcription, not the authors\' computation'),
    ('three_bit', 'decisions.12.decision', 'The contact penalty is taken to its stiff limit, in a second working copy',
     'The contact penalty factor is raised to 10⁵ and 10⁶, in a second working copy',
     'the decision table of the page was corrected after the coding'),
    ('straw', 'consequential_interventions.2.what', 'the two-unknown examples (the straw segment and the truss)',
     'the examples with two degrees of freedom (the straw segment and the truss)',
     'the case page now says two generalized coordinates, or two degrees of freedom'),
    # v69: the table of open differences no longer leads with the internal cross-check, which rule 4 does not count
    ('dimpled', 'outcome.unresolved_difference.what',
     'No comparison with the paper failed. Unresolved in our own work: near the fold the barrier integrated along the branch differs from the direct barrier by up to 3.4 % against a 1 % tolerance, cause not established. Reported without a verdict: ',
     'No comparison with a stated tolerance failed. Reported without a verdict, with a cause attributed but not established: ',
     'v69, rule 4: the failed internal cross-check of the barrier is not a difference from a published value (UNRESOLVED_NOTES)'),
    ('dimpled', 'outcome.unresolved_difference.what', 'where it scales the 207 µm dimple shapes.',
     'where it scales the 207 µm dimple shapes; and it lies on average 0.015 to 0.037 above the measured knockdown, which has intrinsic defects that the model does not contain.',
     'v69, rule 4: the offset from the measurements is reported without a verdict (UNRESOLVED_NOTES)'),
]

# ------------------------------------------------------------------ coders' quotations of page text revised after the coding
EVIDENCE_FIXES = [
    ('straw', 'consequential_interventions.2', 1,
     'lead_content.py:139 — The truss and the straw segment each have two generalized coordinates, or two degrees of freedom.',
     'the critical-review fixes of 30 Nov replaced "have two unknowns each" on the page'),
    ('magnetic', 'outcome.added_quantity', 0,
     'lead_content.py:220 — What we add, in the reduced model, is the following of each equilibrium to its fold, the transition states and the barriers near the folds',
     'the critical-review fixes of 30 Nov added "in the reduced model" to this sentence of the page'),
    # v66: the narration edits of the editorial plan (case_studies/shared/case_editorial_review_fixes_2026-11-30.py)
    ('jumper', 'consequential_interventions.0', 0,
     'build_page.py:188 — the researcher asked Fable to check the paper again. The preceding checks had compared calculations that used the same stated geometry.',
     "the editorial edits of 30 Nov (C3) reworded this decision of scene 6; the researcher's message is unchanged"),
    ('assembly', 'outcome.unresolved_difference', 0,
     'lead_content.py:132 — The assembly is not reproduced. Our model snaps at displacements 37 to 63 mm larger than those of the published curve,',
     'the editorial edits of 30 Nov (C6) name the difference as one of displacement, where the page said "later"'),
    ('assembly', 'outcome.central_result_rebuilt', 1,
     'lead_content.py:132 — The assembly is not reproduced. Our model snaps at displacements 37 to 63 mm larger than those of the published curve,',
     'the editorial edits of 30 Nov (C6) name the difference as one of displacement, where the page said "later"'),
    ('ribbon', 'consequential_interventions.0', 1,
     'lead_content.py:106 — Using the midpoint’s zero crossing to define the event gives exponents of 0.610 in our runs and 0.611 from our readings of the paper’s Fig. 8A',
     'the editorial edits of 30 Nov (C10) reworded this sentence; the numbers are unchanged'),
    ('swimmer', 'consequential_interventions.2', 1,
     'lead_content.py:141 — The page states the Reynolds number and that the flow test cannot test the effect of stroke timing; on GPT’s objection the cause of the cancellation is left open.',
     'the editorial edits of 30 Nov (C9) replaced "decides nothing" by what the flow test cannot test'),
]

# ------------------------------------------------------------------ decision entries that name more than one party
# key 'study#index' (index into that study's decisions; for an entry shared by two studies the first study's index)
# value: (part of the page's attribution or decision text, as a check; actors; prompted by; reason[, evidence])
R, L, B, V, C, O = 'researcher', 'lead agent', 'builder', 'reviewer', 'co-author', 'other'
I602 = 'A message of the researcher decided that the examples suffice, the substance of closing the work; GPT proposed the closing; the same message counts in the same way on all four pages'
DECISIONS = {
    'straw#7': ('The researcher (the question)', [R, L], [], 'both named, each for a part'),
    'capsule#0': ('The researcher; the lead (effort)', [R, L], [], 'both named'),
    'capsule#1': ('The researcher; the lead (questions)', [R, L], [], 'both named'),
    'capsule#7': ('The researcher (to pass on)', [R, L], [], 'both named, each for a part'),
    'capsule#10': ('ok, please continue', [L], [R], 'the lead\'s reading of a message that did not ask for this action'),
    'capsule#12': ('The researcher (to build)', [R, L], [], 'both named, each for a part'),
    'capsule#13': ('reading the researcher', [L], [R], 'the lead\'s reading of "the new paper", which did not ask for this action',
                   ['evidence/DECISIONS.md:134 — [message of the researcher, wording not published]']),
    'probed_hemisphere#3': ('reversed in part by the lead', [B, L], [], 'both named as deciding'),
    'probed_hemisphere#11': ('earlier choice', [L], [R], 'the page gives the decision to the lead, on its reading of an earlier choice of the researcher',
                             ["lead_content.py:125 — To send all twelve findings back to the same builder, and to resume it after its second limit, were the lead's, the second on its reading of the researcher's choice"]),
    'probed_hemisphere#16': ('who accepted the plan is not recorded', [L], [], 'the lead proposed; acceptance not recorded'),
    'wan#4': ('please restart', [R, L], [], "The researcher's message asked for the restart; the lead set how (one thread each), a named part",
              ['evidence/DECISIONS.md:33 — [message of the researcher, wording not published]']),
    'cylinder#9': ('The researcher (the question)', [R, B], [], 'both named, each for a part'),
    'cylinder#12': ('It is ok', [B], [R], 'the agent\'s reading of a message that did not ask for this action'),
    'cylinder#14': ('after a question of the researcher', [L], [R], "a question of the researcher prompted the lead's decision"),
    'cylinder#15': ('a co-author', [L], [C, O], 'a co-author\'s concern and an agent\'s question prompted the lead\'s decision'),
    'lattice#2': ('The researcher confirmed', [R, L], [], 'The researcher confirmed the decision'),
    'lattice#7': ('The lead (proposal)', [B, L], [], 'the lead proposed, the builder adopted'),
    'lattice#8': ('The researcher; the lead', [R, L], [], 'both named'),
    'lattice#10': ('general approval', [L, R], [], "The researcher's reply approved the remaining simulations that the lead had listed, among them this one",
                   ['evidence/DECISIONS.md:128 — [message of the researcher, wording not published]']),
    'lattice#14': ('The researcher (the commit)', [R, L], [], 'both named, each for a part'),
    'jumper#11': ('GPT and Opus', [L, V], [], 'both named'),
    'truss#1': ('proposed by the lead and approved by the researcher', [L, R], [], 'the decision text names the lead as proposing and the researcher as approving'),
    'truss#6': ('answer for another builder', [L], [R], 'an earlier answer of the researcher about another builder'),
    'rod#7': ('judged the examples enough', [L, R], [], I602, ['evidence/DECISIONS.md:85 — [message of the researcher, wording not published]']),
    'rod#11': ('after GPT', [L], [V], 'a review finding prompted the lead\'s decision'),
    'rod#12': ('after findings', [L], [V], 'review findings prompted the lead\'s decision'),
    'assembly#8': ('after Gemini', [L], [V], 'a review finding prompted the lead\'s decision'),
    'ring#10': ('go', [L], [R], 'the lead read an earlier approval of the researcher, given for another commit, as covering this one',
                ['evidence/DECISIONS.md:100 — [message of the researcher, wording not published]']),
    'ring#11': ('recommendation', [L, V], [], 'Gemini recommended the decision'),
    'ring#12': ('a co-author', [R], [C], "The researcher decided after a co-author's comments"),
    'ring#13': ('no answer of the researcher', [L], [], 'the lead; the researcher did not answer'),
    'ring#14': ('agent A', [L], [O], 'an agent\'s question prompted the lead\'s decision'),
    'offset#6': ('also reports the catch', [B], [], 'GPT is named as reporting the same catch, not as deciding'),
    'offset#7': ('agreeing with the researcher', [L, R], [], I602, ['evidence/DECISIONS.md:18 — [message of the researcher, wording not published]']),
    'offset#9': ('the advice', [L, V], [], 'the reviewer advised, GPT changed'),
    'offset#10': ('The researcher (the request)', [R, L], [], 'both named, each for a part'),
    'offset#12': ('after findings', [L], [V], 'review findings prompted the lead\'s decision'),
    'offset#13': ('not confirmed by the researcher', [L], [], 'the lead; not confirmed by the researcher'),
    'ribbon#1': ('The researcher (the request)', [R, L], [], 'both named, each for a part'),
    'ribbon#3': ('as the task instructed', [B], [L], 'the builder followed the task set by the lead'),
    'ribbon#8': ('as read by the lead', [R, L], [], "The researcher's message asked for the restart; the lead's reading set how, a named part",
                 ['evidence/DECISIONS.md:80 — [message of the researcher, wording not published]']),
    'three_bit#0': ('The researcher (the request)', [R, L], [], 'both named, each for a part'),
    'three_bit#2': ('please restart', [R, L], [], "The researcher's message asked for the restart; the lead set how, a named part",
                    ['evidence/DECISIONS.md:16 — [message of the researcher, wording not published]']),
    'three_bit#5': ('the reviewer', [L, V], [], 'the lead adopted the reviewer\'s formulation'),
    'three_bit#8': ('remark', [L], [R], 'the lead\'s reading of a remark that did not ask for this action',
                    ['evidence/DECISIONS.md:18 — [message of the researcher, wording not published]']),
    'three_bit#10': ('two messages on 10 %', [L], [R], "the lead applied the researcher's earlier rule on the allowance to this case"),
    'three_bit#11': ('The researcher’s rule', [L], [R], 'an earlier general rule of the researcher'),
    'three_bit#12': ('general approval', [L, R], [], "The researcher's reply approved the remaining simulations that the lead had listed, among them varying the contact stiffness",
                     ['lead_content.py:92 — On 21 November the lead proposed, among other remaining simulations, to vary the contact stiffness, the open caveat of the study.',
                      'lead_content.py:93 — [message of the researcher, wording not published]']),
    'three_bit#14': ('after findings', [L], [O, V], 'findings of agents prompted the lead\'s decision'),
    'magnetic#0': ('asked for more papers', [L], [R], 'The researcher asked for more papers; the coordinator chose this one'),
    'magnetic#1': ('the builder (0.01)', [B, L], [], 'both named, each for a part'),
    'magnetic#4': ('The researcher (the limit)', [R, L, B], [], 'all three named, each for a part'),
    'magnetic#9': ('The researcher (the GPU time)', [R, L], [], 'both named, each for a part'),
    'magnetic#10': ('The researcher (the request)', [R, L], [], 'both named, each for a part'),
    'chain#0': ('approval of the lead', [R, L], [], 'the lead proposed, the researcher approved'),
    'chain#11': ('proposal', [L, V], [], 'Gemini proposed the decision'),
    'chain#12': ('finding', [L], [V], 'a review finding prompted the lead\'s decision'),
    'swimmer#0': ('The researcher (the question)', [R, L], [], 'both named, each for a part'),
    'swimmer#1': ('six messages', [R], [], 'The researcher'),
    'swimmer#2': ('pushing back', [L], [R], "GPT decided against the researcher's invitation"),
    'swimmer#10': ('The researcher (enough for a review)', [R, L], [], I602),
    'swimmer#13': ('objection', [L, V], [], 'both named, each for a part'),
    'swimmer#14': ('after findings', [L], [V], 'review findings prompted the lead\'s decision'),
    'friction#1': ('on the lead', [R], [L, V], "The researcher decided, answering the lead's question after Gemini's note",
                   ['evidence/DECISIONS.md:35 — [message of the researcher, wording not published]']),
    'friction#2': ('under the researcher', [L], [R], 'the lead chose under an earlier criterion of the researcher (a demonstration)'),
    'friction#9': ('The researcher (the rule)', [R, L], [], 'both named, each for a part'),
    'friction#10': ('The researcher agreed', [L, V, R], [], 'GPT recommended, the lead decided, the researcher agreed'),
    'friction#11': ('after GPT', [L], [V], 'a review finding prompted the lead\'s decision'),
    'creep#0': ('on the lead', [R], [L, V], "The researcher decided, answering the lead's question after Gemini's note",
                ['evidence/DECISIONS.md:25 — [message of the researcher, wording not published]']),
    'creep#10': ('The researcher (the rule)', [R, L], [], 'both named, each for a part'),
    'creep#11': ('proposal', [L, V], [], 'Gemini proposed, GPT corrected the proposal'),
    'creep#12': ('after findings', [L], [V], 'review findings prompted the lead\'s decision'),
    'creep#13': ('remark on style', [L], [R], "a remark of the researcher prompted the lead's decision"),
    'dimpled#1': ('The researcher (the galleries)', [R, O, L, V], [], "The researcher (the galleries), the gallery agent (the proposal) and the lead on Gemini's recommendation"),
    'dimpled#2': ('The lead (proposal)', [L], [], 'the lead proposed'),
    'dimpled#3': ('general approval', [R], [], "The researcher's general approval was this decision"),
    'dimpled#7': ('under the lead', [B], [L], 'the builder followed a rule set earlier by the lead'),
    'dimpled#8': ('under the lead', [B], [L], 'the builder followed a rule set earlier by the lead'),
    'dimpled#10': ('request to commit', [R, L], [], "The researcher's message asked for the commit; the lead checked first",
                   ['evidence/DECISIONS.md:23 — [message of the researcher, wording not published]']),
    'dimpled#11': ('after findings', [L], [V], 'review findings prompted the lead\'s decision'),
    'dimpled#12': ('The researcher (the shorter version)', [R, L], [V], 'both named, each for a part; a finding of GPT prompted the restored check'),
}


# ================================================================== v69 (3 Dec 2026): four codes re-adjudicated
# The lead's rules, verbatim as given in the brief of 3 Dec 2026 (the definitions are also in RULES above, and in the
# codebook's section for v69 and Supplementary Note 12).
RULES_V69_AS_GIVEN = [
    '1. question_set_by. The question of a reconstruction is what it was to compute and compare (its task, for example '
    '"reproduce the paper\'s Fig. 3, then compute the transition states and barriers between A and B"). Code who stated '
    'that question in the records: "researcher" if the researcher (or a co-author) stated it; "lead agent" if the lead or '
    'coordinating agent stated it, including when the researcher only asked for the programme or for more papers of a '
    'kind, chose the paper or the builder model, approved, or gave a general go; "builder" if a builder fixed it; '
    '"shared" only when the researcher and an agent each stated a part of the question itself (for example, the researcher '
    'added the landscape part to the agent\'s reproduction task). Add a new field paper_chosen_by (researcher / lead agent '
    '/ shared / not recorded) from the same records: who proposed or chose the published paper. Re-read all twenty studies '
    'under this rule; the reviews found, for example, that straw and Wan (joint record: "The choice of these two papers '
    'and the tasks were the lead\'s") and friction ("Which papers, and which questions, were the lead\'s choice") are coded '
    'shared while three-bit, chain and creep with similar records are coded lead agent.',
    '2. agreement_selected. "yes" when at least one comparison with a published value was made against a tolerance stated '
    'before or with it, and every such comparison passes under the tolerance in the final record; "partly" when at least '
    'one such comparison fails, or when no comparison had a stated tolerance (all were reported as differences); "no" when '
    'no comparison agrees. A comparison that the record reclassified as not like for like counts as a difference, and the '
    'reclassification is reported in the reason. A tolerance set after the values were seen counts as stated, with its '
    'disclosure reported in the reason. Differences reported without a tolerance do not change this code; they belong to '
    'unresolved_difference. The reviews found, for example, the swimmer coded partly although its toleranced comparisons '
    'pass, and the friction strip coded yes with untoleranced differences.',
    '3. example_review. "yes" when a separate reviewer agent was started on the example and its findings reached the '
    'record; add a subfield or note "written" (yes/no) for whether it wrote a final review. The truss\'s reviewer audited '
    'the files but never wrote a review (case record: "Gemini\'s review of the truss was never written"); the cylinder\'s '
    'reviewer had no write access and computed none of the quantities.',
    '4. unresolved_difference. "yes" when a difference between our model and a published value (printed number, figure, '
    'the authors\' data or a measurement) remains unexplained, its cause not established, including differences reported '
    'without a verdict; "no" when every such difference has an established cause or none exists. Differences between two '
    'of our own calculations (internal cross-checks) are not counted. The dimpled shell is coded yes mainly for a failed '
    'internal cross-check and a difference from the paper\'s FEM line; decide from the records whether that FEM-line '
    'difference has an established cause.',
    'Also: the matrix draws section rules wherever the section label changes, so the label "5, 6" (Wan) creates rules '
    'inside Section 5 (make_analysis_figure.py near line 392). Draw rules only where the first section number changes. '
    'And make the caption state both denominators of the decision bars (270 distinct entries; 14 entries belong to two '
    'studies of one page and are drawn in both rows, 284 marks).',
]

# How the rule for the paper was applied (a reading of RULES['paper_chosen_by'], used for all twenty studies): researcher
# where the researcher or a co-author supplied, uploaded or named the paper; shared where the researcher picked the paper
# from several that the lead agent had proposed; lead agent where the lead or coordinating agent proposed or took the
# paper and the researcher at most approved the proposal or the lead's selection, as an approval counts for the lead agent
# in the rule for the question; not recorded where the records do not say.
PAPER_CHOSEN_READING = ('researcher: supplied, uploaded or named by the researcher or a co-author; shared: picked by the '
                        'researcher from papers that the lead agent proposed; lead agent: proposed or taken by the lead or '
                        'coordinating agent, the researcher at most approving; not recorded: the records do not say')

# ------------------------------------------------------------------ who stated the question (rule 1)
# key: (old code, new code, reason, evidence); the make script checks the old code against the coder's
QUESTION = {
    'straw': ('shared', 'lead agent',
              'The researcher asked for the programme (to reproduce representative work from the point of view of the '
              'landscape, to test methods of surveying a landscape, and to select papers from the folder) and then for '
              'more papers without a landscape calculation; the choice of the straw and of the strip and their tasks were '
              'the lead\'s. A request for the programme does not state the question of a reconstruction.',
              ['lead_content.py:44 — the researcher asked for the programme and for more papers without a landscape calculation. The choice of these two papers and the tasks were the lead’s.',
               'evidence/TIMELINE.md:62 — [message of the researcher, wording not published]',
               'evidence/TIMELINE.md:64 — [message of the researcher, wording not published]',
               'evidence/TIMELINE.md:68 — Who: lead (Fable 5.2). PLAN §3 table "Group A: papers with a landscape calculation": A1 straws, A2 beam, A3 creased']),
    'wan': ('shared', 'lead agent',
            'As for the straw (one record for both): the papers and the tasks were the lead\'s, after the researcher\'s '
            'request for the programme. The researcher\'s two messages of 11 Nov (16:43 and 16:50) had the builder run '
            'the group\'s MATLAB code, which the lead\'s task had named and told it to read as text where MATLAB was not '
            'found; they changed how the comparison was made, not what was to be computed and compared.',
            ['lead_content.py:44 — the researcher asked for the programme and for more papers without a landscape calculation. The choice of these two papers and the tasks were the lead’s.',
             'evidence/TIMELINE.md:64 — [message of the researcher, wording not published]',
             'evidence/TIMELINE.md:77 — Beam task (S1 L3466, 14:08:39): "The authors\' public code: ... Clone it ... and read it',
             'lead_content.py:104 — That the group’s MATLAB code is used, and run on this machine.']),
    'probed_hemisphere': ('shared', 'lead agent',
                          'The researcher chose the paper from the three that the lead proposed and chose the builder model, '
                          'and gave the lead the role of instructing and monitoring; the question (the transition state of '
                          'the pressurized shell, its barrier and what the probe reads) stood in the lead\'s plan of 11 Nov '
                          'and in its brief, with no word of the researcher on scope. His request of 19 Nov to run the '
                          'group\'s search methods, made for five examples, concerned the method for a quantity already in '
                          'the task.',
                          ['lead_content.py:45 — the researcher chose the paper and the model that builds it, and gave the lead the role of instructing and monitoring.',
                           'evidence/TIMELINE.md:60 — R/planning/REPRODUCTION_PLAN_2026-11-11.md L65, row B5: ... transition state of the pressurized imperfect shell and its barrier against pressure; whether the probe passes through',
                           'evidence/DECISIONS.md:29 — Decided by the lead (BRIEF; no word of the researcher on scope or budget that day).',
                           'lead_content.py:157 — The search for the transition state with the group’s own methods was also his request.']),
    'rod': ('shared', 'lead agent',
            'The researcher gave the four papers to GPT, then the lead, asked for all three examples, chose the builder '
            'model and restated the focus of the review on the landscape (message, after message on "our paper focus"). No '
            'message of the researcher names the rods, and the task, with its minima, folds, released states and barrier, '
            'is GPT\'s design. A general go with the builder model and the focus of the programme does not state the '
            'question; the same message is read in the same way for the rod assembly and the offset-beam jumper, which '
            'the coders coded lead agent.',
            ['evidence/TIMELINE.md:114 — [message of the researcher, wording not published]',
             'evidence/TIMELINE.md:105 — [message of the researcher, wording not published]',
             'lead_content.py:40 — [message of the researcher, wording not published]',
             'evidence/TIMELINE.md:144 — [message of the researcher, wording not published]']),
    'friction': ('shared', 'lead agent',
                 'The researcher\'s statement of September that static friction is a constraint became the lesson of the '
                 'section; his "yes" of 13 Nov agreed to the lead\'s question whether to add an example, and his bar of a '
                 'demonstration was general; none of these names the strip. The papers and the questions were the lead\'s, '
                 'as for the creeping truss of the same example, which the coders coded lead agent.',
                 ['lead_content.py:36 — the researcher set the lesson in September, set the bar of a demonstration on 12 November, and agreed to an example on 13 November. Which papers, and which questions, were the lead’s choice, made from the abstracts.',
                  'evidence/DECISIONS.md:10 — allowance, D9), none of which names the strip. The lead (Fable 5.2 on 13 Nov) chose the two papers and wrote the',
                  'lead_content.py:35 — The choice of these two papers is mine.']),
}
QUESTION_NOTES = {   # codes kept under rule 1, with the reason
    'capsule': 'kept shared: the researcher asked to reproduce the paper and added the landscape part; the stages, the method, '
               'the checks and the six questions were the lead\'s (the rule\'s example)',
    'jumper': 'kept shared: the coordinator set the first question (the snap and its landscape); after reopening the case '
              'the researcher moved the test to the paper\'s main figure and its prototypes, narrowed it to the first '
              'millilitres and asked for an analytical solution of the small-volume stage',
    'ring': 'kept shared: the researcher asked to reproduce the paper and then compute the landscape with the shell model; '
            'the lead\'s brief named the equilibria against the crease angle, the range of coexistence, the transition '
            'states and the barriers',
    'swimmer': 'kept shared: the researcher\'s messages about this paper asked for function, a prediction of the swimming and '
               'a link of the barrier to swimming performance; GPT designed the two-part task and the builder fixed the '
               'statement tested',
    'cylinder': 'kept researcher: the task was the researcher\'s port of the shared code; the comparison with the paper\'s '
                'barrier arose in the port agent\'s report and the researcher\'s questions, and no reproduction of the '
                'paper\'s own numbers was set as a task',
    'assembly': 'kept lead agent: the same message of the researcher as for the rod; the prediction of the assembly from its '
                'rods, and not a fit, was GPT\'s',
    'offset': 'kept lead agent: GPT set the question before any calculation, before the researcher\'s message on the focus',
    'lattice': 'kept lead agent: the researcher chose the builder model; the paper and the task were the lead\'s',
    'truss': 'kept lead agent: the researcher chose the builder model and approved the paper; the task was the lead\'s',
    'ribbon': 'kept lead agent: the researcher asked for the programme and for papers of a kind',
    'three_bit': 'kept lead agent: the researcher asked for more papers without a landscape calculation',
    'magnetic': 'kept lead agent: the paper and its question were the coordinator\'s choice',
    'chain': 'kept lead agent: the researcher approved the three papers that the lead proposed',
    'creep': 'kept lead agent: the papers and the example were the lead\'s choice',
    'dimpled': 'kept lead agent: the lead proposed the calculation under a general approval of the researcher',
}

# ------------------------------------------------------------------ who proposed or chose the paper (new code, rule 1)
# key: (code, reason, evidence), for all twenty studies
PAPER_CHOSEN = {
    'straw': ('lead agent', 'chosen by the lead from the review\'s folder, on the researcher\'s request for the programme',
              ['lead_content.py:44 — the researcher asked for the programme and for more papers without a landscape calculation. The choice of these two papers and the tasks were the lead’s.']),
    'capsule': ('researcher', 'uploaded by the researcher with the request to reproduce it; the case came from a co-author',
                ['lead_content.py:24 — [message of the researcher, wording not published]',
                 'lead_content.py:13 — [message of the researcher, wording not published]']),
    'probed_hemisphere': ('shared', 'proposed by the lead, first of three, and picked by the researcher',
                          ['lead_content.py:38 — the researcher asked which further papers could be reproduced, and the lead listed six whose PDFs were at hand and',
                           'lead_content.py:39 — proposed three, this one first.',
                           'lead_content.py:40 — [message of the researcher, wording not published]']),
    'wan': ('lead agent', 'chosen by the lead from the review\'s folder (one record with the straw)',
            ['lead_content.py:44 — the researcher asked for the programme and for more papers without a landscape calculation. The choice of these two papers and the tasks were the lead’s.']),
    'cylinder': ('researcher', 'the researcher\'s request to port the code of the group\'s own paper, which a co-author shared',
                 ['lead_content.py:32 — [message of the researcher, wording not published]']),
    'lattice': ('lead agent', 'taken by the lead from its own batch; the researcher asked afterwards which paper it was',
                ['evidence/DECISIONS.md:24 — Decided by the lead: "I took the next paper from the first batch I proposed this morning."',
                 'lead_content.py:53 — the researcher chose the model. The paper, the task, the budget, the ban on helper agents and the timeout were the lead’s']),
    'jumper': ('lead agent', 'proposed by the coordinating session as one of three, approved by the researcher',
               ['build_page.py:67 — On 12 November a coordinating Claude session proposed this paper as one of three application examples for our review',
                'build_page.py:69 — the researcher approved.']),
    'truss': ('lead agent', 'proposed by the lead, approved by the researcher\'s answer',
              ['lead_content.py:32 — named this one, the third of the batch it had proposed in the morning, and asked whether to start it.',
               'lead_content.py:39 — The lead proposed the paper and the researcher approved it with his answer; the task and its limits were the lead’s.']),
    'rod': ('researcher', 'downloaded by the researcher and given to GPT',
            ['lead_content.py:22 — the researcher downloaded both papers on the night of 19 November and gave them, with two others, to GPT, which led the']),
    'assembly': ('researcher', 'downloaded by the researcher and given to GPT (one record with the rod)',
                 ['lead_content.py:22 — the researcher downloaded both papers on the night of 19 November and gave them, with two others, to GPT, which led the']),
    'ring': ('researcher', 'named by the researcher, who asked to add the study',
             ['lead_content.py:35 — [message of the researcher, wording not published]',
              'lead_content.py:45 — To add the study, to reproduce it and then compute the landscape, and to use the shell model.']),
    'offset': ('researcher', 'downloaded by the researcher and given to GPT, which put it first',
               ['lead_content.py:20 — the researcher downloaded this paper with three others on the night of 19 November and gave them to GPT']),
    'ribbon': ('lead agent', 'chosen by the lead, on the researcher\'s request for papers of a kind',
               ['lead_content.py:48 — The choice of this paper, its place in that group and the questions of the example were the lead’s.']),
    'three_bit': ('lead agent', 'chosen by the lead, on the researcher\'s request for papers of a kind',
                  ['lead_content.py:34 — the researcher asked for more papers without a landscape calculation. Which papers, and the description of this one, were the lead’s.']),
    'magnetic': ('lead agent', 'chosen by the coordinator; the researcher saw it after the builder had started',
                 ['lead_content.py:45 — The paper and its question were the coordinator’s choice. The researcher saw the new group after the builder had started.']),
    'chain': ('lead agent', 'proposed by the lead as one of three, approved by the researcher',
              ['lead_content.py:45 — the researcher approved the three papers that the lead proposed.',
               'lead_content.py:40 — [message of the researcher, wording not published]']),
    'swimmer': ('researcher', 'downloaded by the researcher and given to GPT',
                ['lead_content.py:31 — the researcher had downloaded four papers and asked GPT to read them.']),
    'friction': ('lead agent', 'chosen by the lead from the abstracts, after the researcher agreed to an example',
                 ['lead_content.py:35 — The choice of these two papers is mine. Both are cited in that section of the outline; I downloaded them from arXiv and have read only the abstracts so far.']),
    'creep': ('lead agent', 'chosen by the lead from the abstracts (one example with the friction strip)',
              ['lead_content.py:45 — Which papers, and one example with two parts, were the lead’s choice.',
               'lead_content.py:43 — the choice of the two papers, both cited in that section of the outline, was its own and that it had read only']),
    'dimpled': ('lead agent', 'proposed for a calculation by the lead under a general approval; the researcher never named it',
                ['lead_content.py:25 — the researcher never named this paper in a message.',
                 'lead_content.py:33 — To compute the knockdown and the barrier of Lee’s shells was the lead’s proposal.']),
}

# ------------------------------------------------------------------ agreement in selected quantities (rule 2)
# key: (old code, new code, reason, evidence)
AGREEMENT = {
    'wan': ('partly', 'yes',
            'Every comparison with a published value made against a stated tolerance passes in the final record: the strip '
            'at 1 % and at 5 degrees within the rounding of the printed values, the symmetric barrier within 0.0001 mJ, and '
            'the two-bar truss within 0.0005 and 0.001. Reclassification: the five comparisons of the 17-degree case failed '
            'against rounding until 12 Nov, when the lead\'s rule printed them as differences "not like for like" (the paper '
            'does not state the pivot or the sense of the turn); under the rule they count as differences, recorded under '
            'unresolved difference.',
            ['evidence/NUMBERS.md:67 — none: "not like for like" since 12 Nov (before: FAIL against 0.00005)',
             'evidence/DECISIONS.md:47 — Changed: beam 17° five comparisons printed as differences without PASS or FAIL; exit status set by 22 checks',
             'evidence/NUMBERS.md:69 — 27 checks: 22 within, 5 outside (17°); since 12 Nov 22 checks + 5 differences',
             ('outcome.agreement_selected', 2)]),
    'cylinder': ('partly', 'yes',
                 'The comparisons with the authors\' data, the stored outputs of the shared code, were made against stated '
                 'tolerances, and all 13 pass in the final record. Disclosure: after a run in which only 12 of 14 checks '
                 'passed, the checks of the transition state and of the end state were changed to accept a member of a '
                 'group of neighbouring states and to name it, a tolerance set after the values were seen, which counts as '
                 'stated. The comparison of the barrier with the paper\'s Fig. 3c has no tolerance; it is a difference, '
                 'recorded under unresolved difference.',
                 [('outcome.agreement_selected', 0),
                  'lead_content.py:100 — The first run passed all 14 checks and the second only 12.',
                  'lead_content.py:102 — The agent changed the checks to accept a member of such a group and to name the one that was found.',
                  'evidence/NUMBERS.md:29 — Number of checks: 14 at aab9c03 and d657d6f (1 Nov 02:14-02:16); 13 at 9497b8c (23:23), where the separate path-end',
                  ('outcome.unresolved_difference', 1)]),
    'ring': ('partly', 'yes',
             'One comparison with a published value has a stated tolerance, the closure angle against the minimum of the '
             'paper\'s Fig. 3F (131.06 against 131.3 degrees, tolerance 0.5), and it passes. Disclosure: it replaced a '
             'difference line after the review, when the values had been seen, which counts as stated. All other '
             'comparisons with the paper are reported as differences between two models, the paper\'s rod and our shell, '
             'without PASS or FAIL; they are recorded under unresolved difference.',
             ['evidence/NUMBERS.md:78 — closure angle 131.06 deg (geometry) | check line 131.06 vs 131.3, tol 0.5',
              'evidence/MISTAKES.md:17 — the "difference" line removed; new check 131.06 against 131.3, tol 0.5',
              'evidence/NUMBERS.md:7 — between two models (rod against shell), reported without PASS or FAIL in the example (README L118-120).',
              'evidence/NUMBERS.md:124 — run.py: 42 PASS lines and 74 difference lines at review (RV L238-240); 46 lines, 0 failed after corrections']),
    'swimmer': ('partly', 'yes',
                'The comparisons with published values made against a stated tolerance, the counts of minima on the '
                'paper\'s Fig. 2C (2, 2 and 1, tolerance 0), pass. The end work along the fixture against Fig. 2C (11 to '
                '25 % low) and the tip travel against Fig. 2H are listed in the final checks as not like for like, without '
                'a tolerance; they are differences, recorded under unresolved difference.',
                ['evidence/NUMBERS.md:62 — Projected minima (check against Fig. 2C) | 2 = 2 PASS | 2 = 2 PASS | 1 = 1 PASS | FC L16, L20, L24 (tolerance 0)',
                 'evidence/NUMBERS.md:53 — Difference to Fig. 2C end, mJ (%) | −2.17 (−11.3 %) | −2.98 (−24.6 %) | −1.98 (−11.4 %) | FC L8-L10 ("not like for like")',
                 'evidence/NUMBERS.md:43 — −18.5 % and −19 % against Fig. 2H; "not like for like"',
                 'evidence/TIMELINE.md:345 — FC (05:27:39): 30 PASS lines, 0 FAIL; comparisons "not like for like" listed separately.']),
}
AGREEMENT_NOTES = {   # codes kept under rule 2, with the basis (reclassifications and disclosures included)
    'straw': 'kept yes: every toleranced comparison passes; the tolerance of the nine positions of Fig. 3 was possibly set '
             'after the comparison, as the record discloses, and that of the second threshold has no recorded reason',
    'capsule': 'kept partly: the critical volume at stiffness 0.001 misses its tolerance by 5.5e-6 and the rim curvature '
               'by up to 2.74 % against 0.21 %',
    'probed_hemisphere': 'kept partly: no comparison with the paper had a stated tolerance; all are reported as differences '
                         '(like_for_like = false)',
    'lattice': 'kept partly: the comparisons with the paper are reported as differences; at 5 mm the force limit and the '
               'work lie 15 and 16 % below, outside the brief\'s allowance of 10 % for guessed inputs',
    'jumper': 'kept partly: the rebuilt two-cap model is judged against the researcher\'s bar of about 20 %, which the '
              'released energy of design B (16 to 27 % high) does not meet; the single-cap values are reported as differences',
    'truss': 'kept partly: the first valley of the three-plate path is 23 % low, beyond the 20 % guideline against which GPT '
             'judged it; disclosure: the 20 % of the barrier checks was set by GPT after the values were seen, where the '
             'task allowed about 10 %, under which the first two-plate barrier (13 % low) would fail',
    'rod': 'kept yes: GPT\'s separate calculation agrees with the paper\'s four thresholds to their printed precision, the one '
           'comparison with a stated criterion; the builder\'s model differs by up to 0.0009 of the length, reported without '
           'a tolerance, a difference',
    'assembly': 'kept partly: no comparison had a stated tolerance; only the order of the snaps agrees',
    'offset': 'kept partly: no comparison with the paper had a stated tolerance; all are printed as differences not like for like',
    'ribbon': 'kept partly: two fold angles and the arrival exponent fail their tolerances',
    'three_bit': 'kept partly: the bounds of the stiffness ratio fail their tolerance; reclassification: the two summed '
                 'barriers failed against rounding on 11 Nov and have been reported as differences without PASS or FAIL '
                 'since 12 Nov',
    'magnetic': 'kept yes: every toleranced comparison passes; the check of the left-magnetized ribbon\'s first switch is '
                'recorded as not decided, since that switch could not be compared, and is counted under unresolved difference',
    'chain': 'kept partly: the front speed fails (12.2 % low against a tolerance of 9.72 %)',
    'friction': 'kept yes: the eight like-for-like comparisons pass; the comparisons with the paper\'s simulated chain are '
                'printed as differences and are counted under unresolved difference',
    'creep': 'kept partly: two markers of Fig. 9b fail; disclosure: two tolerance terms were set after a first comparison',
    'dimpled': 'kept yes: 121 of 121 comparisons pass tolerances written before comparing; the comparison with the paper\'s '
               'computed line for the measured shells is reported as not like for like, a difference',
}

# ------------------------------------------------------------------ the reviewer: did it write a final review (rule 3)
# key: (written, reason, evidence), for every study whose code is yes; the codes themselves are unchanged under rule 3
REVIEW_WRITTEN = {
    'capsule': ('yes', 'GPT 6.1 Sol wrote a review with seven findings, which the lead let stand',
                ['lead_content.py:90 — The reversal is present in the same path, with a change of 0.009527 |p_cb| between 0.48 and 0.15.',
                 'lead_content.py:102 — The lead read the cited lines, recomputed the reading of Fig. 5 from the builder’s own stored curve, and let all seven findings stand.']),
    'probed_hemisphere': ('yes', 'GPT 6.2 Sol wrote a review with twelve findings, sent back to the builder; Gemini 4 Neon wrote a re-check',
                          ['lead_content.py:105 — Figure 7 has a wrong force calibration',
                           'lead_content.py:125 — To send all twelve findings back to the same builder']),
    'wan': ('yes', 'the Opus reviewer wrote a review; the builder agreed with its eleven findings',
            ['lead_content.py:113 — Does not hold as written. Four claims.',
             'lead_content.py:118 — I agree with all eleven findings and dispute none.']),
    'cylinder': ('yes', 'GPT 6.1 Sol wrote two reviews without write access and computed none of the quantities (half-filled circle)',
                 ['lead_content.py:84 — One divergent implementation does not establish that the authors\' algorithm fails.',
                  'lead_content.py:103 — second review listed four findings, one of them blocking, and all were fixed before the push at 23:23.']),
    'jumper': ('yes', 'reviewer G wrote a review, including the load error of the clamped caps and its verdict on the actuators',
               ['build_page.py:84 — The reviewer also found a load error in the',
                'build_page.py:88 — The reviewer\'s verdict on the actuator part was: “Nothing should stay as a result.”']),
    'truss': ('no', 'Gemini 4 Neon audited the example, and its findings reached the record through GPT\'s reading of its audit '
                    'files, but it wrote no final review and was stopped on 25 Nov',
              ['lead_content.py:123 — Gemini\'s review of the truss was never written.',
               'lead_content.py:123 — Its findings reached the example through GPT\'s reading of its audit files.',
               'lead_content.py:126 — Gemini is stopped on 25 November without a written review of this case.']),
    'ring': ('yes', 'the Opus reviewer listed thirteen findings, which the lead turned into ten corrections',
             ['lead_content.py:91 — It listed thirteen findings,',
              'lead_content.py:98 — The lead turned the findings into ten corrections, and the builder checked each before changing anything.']),
    'ribbon': ('yes', 'the Opus reviewer wrote a review that found five statements that did not hold',
               ['lead_content.py:95 — Every nu = 1e3 "first minimum" is the last sample of the run, taken 11 s after z(1/2) = 0']),
    'three_bit': ('yes', 'reviewer C wrote a review',
                  ['lead_content.py:59 — Holds. The energy is a faithful transcription of Eqs. 1-13.']),
    'magnetic': ('yes', 'the Opus reviewer wrote a review',
                 ['lead_content.py:124 — compare two different quantities, so their PASS/FAIL means nothing']),
    'chain': ('yes', 'reviewer F wrote a review',
              ['lead_content.py:85 — At gamma = 0.005 the energy available at the valley (1.51 mJ) is above the barrier, and the front still stops.']),
    'friction': ('yes', 'reviewer I wrote one review for the strip and the creeping truss',
                 ['lead_content.py:58 — Limits a reader needs and does not get: the friction landscape ends just past the frictionless minimum']),
    'creep': ('yes', 'reviewer I wrote one review for the strip and the creeping truss',
              ['lead_content.py:81 — A reader is led to think the landscape view gives a better delay theory than the paper; it is the paper\'s equation.']),
}

# Codes left undecided by the records under the v69 rules (old code kept): none. The borderline readings are given in
# QUESTION_NOTES (cylinder), AGREEMENT_NOTES (rod) and UNRESOLVED_NOTES (dimpled, straw).
UNDECIDED = {}
