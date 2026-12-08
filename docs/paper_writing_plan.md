# Paper Writing Plan: Robust CF Explanations — Perturbation + Model Multiplicity

## Decisions from alignment

- Scope: broader write-up, two co-equal contributions: (1) input-perturbation
  robustness (README's existing paper), (2) CF-specific model/predictive
  multiplicity. Significance tests, matcher equivalence (TOST), and pool
  convergence are methodology/results-strengthening validation, not separate
  contributions.
- Model multiplicity: NOT yet run at full scale (`results/<method>/multiplicity/`
  folders are empty; only smoke-tested 2 seeds/2 epochs per repo memory). Plan
  includes a full Findings subsection with placeholder tables/figures — user
  will run `scripts/run_multiplicity.py` + `scripts/significance_tests.py`
  (`model_vs_input_instability`) later to fill in numbers.
- Venue: conference/journal paper — tight page budget. Push exhaustive tables,
  full CD diagrams, full matcher-equivalence CSV, and extended per-dataset
  figures to an Appendix; main text carries only representative/aggregated
  numbers plus the single most important full table (mean objectives,
  selection comparison).

## Key facts gathered (do not re-derive, cite directly)

- 6 datasets: adult, compas, german, lending, heloc, diabetes (socially
  sensitive binary classification). 5 CF methods benchmarked: DiCE, NICE,
  MOC, LORE; GrowingSpheres registered but excluded (too slow at R=50).
- Pool stats: DiCE ~50 unique/98% dedup, NICE ~10 (deterministic), MOC ~2319
  (7.2% dedup), LORE ~415 (83.4% dedup). Mean Pareto front sizes: DiCE 26,
  NICE 10, MOC 306, LORE 67.
- Mean objectives (σ=0.05): NICE best proximity (0.960), MOC best geometric
  (0.672) and intervention (0.177) instability; DiCE/LORE middling. No method
  dominates all three → genuine multi-objective trade-off (motivates Pareto
  framing over scalarization).
- Selection strategies: Min-Proximity best f1, Equal-Weight best f3,
  Pareto-Lex best f2; none dominates all — same "no free lunch" story.
- Friedman test (Demšar 2006 framework, n=6 datasets): SIGNIFICANT only for
  proximity (χ²=16.2, p=0.001); NOT significant for geometric_instability
  (p=0.072) or intervention_instability (p=0.102). Nemenyi CD=1.915 (k=4,
  n=6): only proximity moc-vs-nice pair exceeds CD (diff=3.0); all
  instability-metric pairs are within CD → apparent robustness differences
  between methods are NOT statistically confirmed at this sample size (n=6
  datasets is a power limitation — must be stated honestly, not spun as
  "methods are equivalent").
- Matcher equivalence (greedy NN vs Hungarian, TOST ε=0.05 on paired
  per-candidate records): overwhelming majority of method×dataset×metric
  combos are `tost_equivalent=True`, many with mean_diff=0.0 exactly (small
  pools have unique optimal=greedy assignment). A few exceptions: moc×german
  geometric_instability NOT equivalent (small effect d=-0.345); lore×compas
  geometric_instability equivalent=True but large Cohen's d (-0.88) despite
  tiny mean_diff (-0.00225) — classic "statistically detectable, practically
  negligible" artifact of huge n (581-4860 paired candidates) — flag this
  n-inflation caveat explicitly in Findings. Net conclusion: cheap greedy
  matching is a defensible default vs. expensive Hungarian assignment.
- Pool convergence (hypervolume vs pool size, 3 combos: compas×dice,
  adult×dice, compas×moc; sizes 50-300): MOC's HV plateaus by ~200-250
  (1.1056→1.1487, <5% change after 200); DiCE pools saturate immediately
  (constant HV from size 50, since deduplicated pool is already small/fixed).
  Supports R=50×N=5=250 budget but ONLY tested 3/24 combos — state as a
  limitation.
- Model multiplicity architecture (elegant reuse, worth emphasizing in
  Methodology): `ModelMultiplicityExperiment` wraps the exact same
  `RobustnessExperiment.evaluate_query` used for input-perturbation, treating
  each other Rashomon-set model's CF pool as a "perturbed pool" — i.e. input
  noise and model swap are measured with an IDENTICAL instability estimator
  (same matcher, same geometric/intervention distances). This licenses a
  direct statistical comparison via `model_vs_input_instability()` in
  `scripts/significance_tests.py` (paired Wilcoxon + Holm, per CF method,
  across datasets) of which threat — model multiplicity or input noise —
  dominates CF instability. This is the single most novel/citable angle:
  existing CF-robustness literature only studies input perturbation.
- Predictive multiplicity metrics (model-level, pre-explanation, Marx et al.
  2020 style): ambiguity, discrepancy, pairwise_disagreement_rate,
  score_variance, viable_prediction_range — computed in
  `src/robustness/predictive_multiplicity.py`, complementary to CF-level
  `model_instability`/`model_intervention_instability`.
- Rashomon set construction: `src/models/model_set.py`, epsilon-tolerance
  band on loss, seeds config in `configs/experiment/model_multiplicity_experiment.yaml`.
- Statistical toolkit used throughout: Demšar (2006) rank/Friedman/Nemenyi/
  Wilcoxon+Holm framework (`scripts/significance_tests.py`); TOST equivalence
  testing (`scripts/matcher_stats.py`) for the matcher-choice validation.

## Section-by-section outline

### 1. Introduction

- Para 1: motivate algorithmic recourse in socially sensitive domains
  (finance/justice/health — matches the 6 datasets); CFs = minimal actionable
  changes to flip a prediction.
- Para 2: state the trust gap — most CF methods (DiCE, NICE, MOC, LORE, GS)
  optimise only validity+proximity; TWO distinct sources of explanation
  non-uniqueness are usually studied in isolation or ignored: (a) instability
  under small input perturbation, (b) instability under model multiplicity
  (Rashomon sets of equally-accurate models). Emphasize: no prior work
  measures both with a shared instability estimator to ask which dominates.
- Para 3: contributions list (order matters — lead with the most novel):
  1. A shared, matcher-based instability estimator (geometric + intervention)
     applied uniformly to input-perturbation AND model-multiplicity settings,
     enabling direct statistical comparison of the two threats.
  2. A stochastic multi-objective (proximity/geometric/intervention) Pareto
     framework for CF evaluation, avoiding arbitrary scalarization, with five
     post-hoc selection strategies compared head-to-head.
  3. Rigorous statistical validation: Demšar (2006) rank-based significance
     testing across 6 datasets × 4 methods, plus two methodology-robustness
     checks (matcher-choice TOST equivalence, pool-size HV convergence).
  4. An open-source, config-driven benchmarking framework (registry pattern
     for datasets/methods) enabling reproducible extension.
- Para 4: roadmap of remaining sections.

### 2. Related Work

- 2.1 CF generation methods: group by strategy — optimisation-based (DiCE),
  instance-based (NICE), evolutionary/multi-objective (MOC / Dandl et al.
  2020, NSGA-II), rule-based surrogate (LORE), heuristic search
  (GrowingSpheres). State each method's original objective (mostly validity+
  proximity+sparsity) to set up the robustness gap.
- 2.2 Robustness/stability of CF explanations under input perturbation: cite
  the "explanations can be manipulated/unstable under small input changes"
  literature (e.g. Alvarez-Melis & Jaakkola-style stability critiques, Slack
  et al.-style adversarial fragility of explanations, Rawal/Dominguez-Olmedo
  style recourse-under-noise work) — user to verify exact citations; framing:
  existing robustness metrics are usually single-scalar, not multi-objective.
- 2.3 Predictive/model multiplicity: Breiman's "Rashomon effect" (2001) as
  origin; Marx, Calmon & Ustun (2020) "Predictive Multiplicity in
  Classification" as the direct metric source (ambiguity/discrepancy); Black,
  Raghavan & Barocas-style "model multiplicity" framing connecting to
  explanations — user to verify exact citation for CF-specific multiplicity
  work if any exists; state explicitly if this is a genuinely under-explored
  intersection (input-robustness vs. model-multiplicity for CFs).
  **IMPORTANT**: verify with a literature search whether any existing paper
  already directly compares CF instability under model multiplicity vs input
  perturbation — if none, that is the paper's clearest novelty claim.
- 2.4 Multi-objective optimisation / Pareto approaches to CF (pymoo,
  hypervolume indicator) and statistical significance testing conventions in
  ML benchmarking (Demšar 2006).
- Close with an explicit gap statement (1 paragraph): no existing benchmark
  (a) evaluates 4+ CF methods across 6 datasets with a shared multi-objective
  instability estimator applied to BOTH input noise and model multiplicity,
  and (b) validates its own measurement choices (matcher, pool size) via
  formal equivalence/convergence testing rather than asserting them.

### 3. Methodology

- 3.1 Problem formulation: define the 3-objective vector (f1 proximity, f2
  geometric instability, f3 intervention instability), Pareto dominance,
  non-scalarized front extraction (O(n²)). State that the SAME formulation
  is reused unchanged for the model-multiplicity variant — only how the
  "perturbed pool" is produced differs (Gaussian/uniform input noise vs.
  another Rashomon-set model's CF pool for the same query). This reuse is
  the connective architecture idea to emphasize visually (adapt
  `docs/framework_diagram.md` into a two-branch diagram: input-perturbation
  branch and model-multiplicity branch converging into shared Robustness
  Evaluation → Pareto → Selection → AUC blocks).
- 3.2 Datasets & preprocessing: table of the 6 datasets (instances, features,
  target, source) from README; MinMaxScaler + OHE preprocessing, 80/20 split.
- 3.3 CF generation & pool construction: R=50 runs × N=5 per query,
  exact-value dedup; per-method configs (gradient search for DiCE, HEOM
  sparsity for NICE, NSGA-II pop=20/gen=175 for MOC, genetic neighbourhood
  for LORE). Justify GS exclusion (computational infeasibility at R=50).
  Cross-reference pool convergence (3.9b) as the empirical justification for
  the R=50×N=5 budget.
- 3.4 Perturbation model: feature-type-aware Gaussian (continuous, clamped
  [0,1]) / uniform resampling (categorical), σ ∈ {0.03, 0.05, 0.07}, M copies.
- 3.5 Model multiplicity / Rashomon set construction: epsilon-tolerance band
  on validation loss around the best model, seeds config; emphasize the
  `ModelMultiplicityExperiment` reuse of `RobustnessExperiment.evaluate_query`
  (`src/evaluation/multiplicity_experiment.py`) — SAME matcher and distance
  metrics as 3.6, different perturbation source. Distinguish model-level
  predictive multiplicity metrics (ambiguity, discrepancy,
  pairwise_disagreement_rate, score_variance — Marx et al. 2020 style,
  pre-explanation) from CF-level model_instability/model_intervention_
  instability (post-explanation, this paper's extension).
- 3.6 Robustness metrics: matching (default greedy nearest-neighbour, L2),
  geometric instability f2 (L1/L2/L∞/cosine/Mahalanobis supported),
  intervention instability f3 (Jaccard dissimilarity of feature-change sets;
  justify Jaccard over Dice–Sørensen via the triangle-inequality/metric
  property needed for theoretical bounds).
- 3.7 Selection strategies: table of the 5 strategies (Min-Proximity,
  Equal-Weight, Prox-Heavy, Pareto-Knee, Pareto-Lex, Random baseline) with
  their formulas.
- 3.8 Stability profiles & AUC: trapezoidal AUC of mean instability vs σ.
- 3.9 Methodological validation (own subsection — this is what elevates the
  paper's rigor beyond a typical benchmark):
  - (a) Matching-strategy sensitivity: describe greedy vs Hungarian optimal
    assignment, and the TOST equivalence procedure (H01/H02, ε=0.05,
    90% CI, α=0.05) run pairwise on identical saved pools
    (`scripts/reeval_matcher.py` + `scripts/matcher_stats.py`). State this
    validates the cheaper default (greedy, O(NM)) used everywhere else.
  - (b) Pool-size convergence: hypervolume-of-Pareto-front vs pool size sweep
    (`scripts/pool_convergence.py`) justifying R=50 as sufficient (with the
    caveat it was only checked on 3 combos).
- 3.10 Statistical significance testing protocol: Demšar (2006) framework —
  per-dataset ranking → Friedman omnibus → Nemenyi CD post-hoc → pairwise
  Wilcoxon+Holm; plus the model-vs-input paired Wilcoxon+Holm comparison
  (`scripts/significance_tests.py::model_vs_input_instability`) that will
  answer, per CF method, whether model multiplicity or input perturbation
  is the statistically dominant instability source.

### 4. Findings and Discussion

- 4.1 Perturbation-robustness results (data already exists — primary section):
  - Pool statistics table (dedup rate, Pareto front size per method) —
    emphasize the extreme diversity-vs-redundancy contrast (NICE deterministic
    ~10 vs MOC ~2300) and flag as an evaluation-fairness consideration.
  - Mean objectives table (σ=0.05) — emphasize the trade-off: NICE wins
    proximity, MOC wins both instability metrics, no method dominates all
    three → motivates the Pareto/multi-objective framing over any single
    scalar "best method" claim.
  - Significance results — emphasize HONESTLY: Friedman rejects H0 only for
    proximity (p=0.001, driven by NICE/MOC gap, confirmed by Nemenyi CD);
    instability-metric differences are NOT statistically significant at
    n=6 datasets (p=0.07–0.10). Explicitly frame this as a sample-size power
    limitation, not evidence of true equivalence — do not overclaim.
  - Selection-strategy comparison table — emphasize no strategy dominates
    all three objectives (Min-Prox best f1, Equal-Weight best f3, Pareto-Lex
    best f2) → reinforces "there is no free lunch" and justifies offering
    multiple selection strategies rather than a single default.
  - Timing/cost table — emphasize NICE's speed advantage (deterministic, no
    repeated search) vs. DiCE/MOC cost, and use this to justify the earlier
    GS-exclusion decision.
- 4.2 Model-multiplicity results (PLACEHOLDER — data not yet generated):
  - Outline exactly what to report once `scripts/run_multiplicity.py` and the
    `model_vs_input_instability` analysis are run: (i) predictive-multiplicity
    table (ambiguity/discrepancy/pairwise disagreement per dataset for the
    Rashomon set), (ii) CF-level model_instability/model_intervention_
    instability per method/dataset, (iii) the paired Wilcoxon "dominant_source"
    result per method — THIS is the headline novel finding to emphasize if
    it shows model multiplicity ≥ input-perturbation instability for any
    method, since no prior CF-robustness work accounts for model choice.
  - Flag explicitly in the draft: "Results pending — run
    `scripts/run_multiplicity.py` at full scale (all 6 datasets × 4 methods),
    then `scripts/significance_tests.py`, before finalizing this subsection."
- 4.3 Methodological-validation results:
  - Matcher equivalence — emphasize the overall pattern (near-universal
    TOST equivalence) as justifying the cheap greedy default, while
    explicitly calling out the 1-2 exceptions (moc×german not equivalent;
    lore×compas statistically-detectable-but-negligible large-n artifact)
    as a nuance, not a contradiction.
  - Pool convergence — emphasize HV plateau supporting R=50, with the
    explicit limitation that only 3/24 combos were checked.
- 4.4 Cross-cutting discussion: practitioner guidance (pick MOC/Pareto-Lex
  if instability-under-noise is the priority, NICE/Min-Proximity if
  proximity/speed is the priority); implication for CF-trustworthiness
  research generally (model multiplicity may rival or exceed input-noise as
  an instability source — pending 4.2); limitations (n=10 queries, only 6
  datasets limits statistical power; GS excluded; NICE's determinism may
  understate its true variability; Rashomon epsilon/seed-count choices
  untested for sensitivity).

### 5. Appendix (recommended given conference length limits)

- Full Nemenyi CD diagrams (`results/significance/figures/cd_diagram_*.png`)
  and full pairwise Wilcoxon table (`pairwise_wilcoxon.csv`) beyond the
  headline pairs discussed in 4.1.
- Full matcher-equivalence table (all method×dataset×metric rows from
  `results/matcher_comparison/equivalence_tests.csv`), not just the exceptions.
- Full pool-convergence sweep table/figure (all pool sizes, all 3 combos).
- Per-dataset figures not shown in main text: stability curves, Pareto-front
  scatterplots per σ, metric-distribution plots (`results/<method>/figures/`).
- Per-method hyperparameter configs (`configs/cf_method/*.yaml`) in full.
- Model-multiplicity config (`configs/experiment/model_multiplicity_experiment.yaml`)
  and Rashomon-set manifest details, once populated.

## Verification (for the writing process, not code)

- Cross-check every number quoted in Findings against the actual CSVs in
  `results/` (aggregator tables, `significance/*.csv`, `matcher_comparison/*.csv`,
  `tables/pool_convergence.csv`) rather than the rounded figures in README, to
  avoid transcription drift.
- Before finalizing 4.2, confirm `results/<method>/multiplicity/<dataset>/`
  folders are populated and `results/significance/model_vs_input_instability.csv`
  exists.
- Have co-authors verify all Related Work citations (none were fabricated
  here beyond well-known, real papers — but exact venues/years must be
  confirmed before submission).

## Further considerations (open, for user to decide while writing)

1. Related Work citations for "CF explanation instability under model
   multiplicity specifically" need a literature check — if truly absent,
   state the gap explicitly as the paper's core novelty; if such work exists,
   Related Work must position against it directly.
2. Given conference page limits, consider whether 3.9 (matcher/pool-size
   validation) belongs in the main Methodology or should be compressed to a
   sentence with full detail deferred to the Appendix — recommend: one
   sentence + summary stat in Methodology, full tables in Appendix.
