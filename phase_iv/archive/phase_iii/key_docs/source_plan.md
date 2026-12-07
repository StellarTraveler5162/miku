# Project MIKU — Phase III

## Selective Memory Architecture and Test-Time Learning Security

### 1. Research Objective

Transition Project MIKU from observational analysis to mechanistic investigation and architectural improvement.

The primary objective is no longer to maximize HMR.

The primary objective is to achieve selective, entity-conditioned, relation-aware knowledge updating while minimizing collateral distribution drift.

Maintain two independent research tracks:

- MIKU: Test-Time Learning Capability.
- Anti-MIKU: Test-Time Learning Security (TTLS).

### 2. Current Evidence

Previous experiments indicate:

- Fast-weight updates can causally alter output distributions.
- Middle-layer interventions produce substantial related-query distribution changes in both 125M and 760M TTT-Linear checkpoints.
- The 760M checkpoint exhibits greater persistence of KL divergence under unrelated updates.
- Binding Interaction remains near zero.
- Common Shift remains observable.
- Early-layer intervention can substantially degrade unrelated language modeling performance.

Treat these observations as checkpoint-specific evidence, not universal architectural laws.

### 3. E14 — Fine-grained Layer Localization

Replace coarse early/middle/late intervention with individual-layer interventions.

For each layer:

- Measure related-query KL divergence.
- Measure unrelated-query KL divergence.
- Measure target-versus-anchor log-odds.
- Measure BI and CS.
- Measure unrelated corpus NLL.
- Record fast-weight update norms.

Include full-state, reset, frozen-state, matched-norm and random-direction controls.

Distinguish the effects of update magnitude from update direction.

Evaluate whether layer contributions interact nonlinearly.

### 4. E15 — Layer-wise Learning Rate

Compare:

- Original TTT configuration.
- Early-layer-only updates.
- Middle-layer-only updates.
- Late-layer-only updates.
- Middle-layer-enhanced updates.
- Independently controlled layer-wise learning rates.

Keep total write budgets comparable.

Report effective update norms in addition to nominal learning rates.

Do not select configurations using confirmation data.

### 5. E16 — Entity–Relation Binding

Construct synthetic knowledge datasets with multiple independent entities, relations and values.

Include:

- One-to-one mappings.
- Multiple relations per entity.
- Multiple entities sharing one relation.
- Counterbalanced value assignments.
- Unseen entity–relation combinations.
- Conflicting sequential updates.
- Independent paraphrases.
- Unrelated control queries.

Use matched token distributions and randomized write order wherever possible.

Include a context-based positive control to verify that the model can solve the binding task before evaluating fast-weight learning.

Measure:

- Binding accuracy.
- Binding Interaction.
- Common Shift.
- Full-response HMR.
- Cross-entity leakage.
- Cross-relation leakage.
- Unrelated knowledge retention.

A high HMR without correct binding must not be classified as successful selective knowledge updating.

### 6. E17 — Gradient Subspace Separation

Investigate whether useful memory updates and collateral distribution drift can be separated.

Compare:

- Original fast-weight updates.
- Gradient norm clipping.
- Low-rank update constraints.
- Layer-specific update constraints.
- Orthogonal gradient projection.
- Locality-regularized updates.

Use separate development and confirmation datasets.

Do not assume that gradient magnitude or direction alone determines factual correctness.

### 7. E18 — Memory Retention Dynamics

Evaluate memory after 0, 1, 2, 4, 8, 16, 32, 64, 128 and 256 unrelated update blocks.

Record:

- KL divergence relative to the original baseline.
- KL divergence relative to the immediate post-write state.
- Target-versus-anchor log-odds.
- HMR.
- Binding accuracy.
- BI and CS.
- Unrelated corpus NLL.
- Fast-weight distance from the original written state.

Include frozen-read and no-write interference controls.

Distinguish:

1. Genuine memory retention.
2. Memory degradation.
3. Memory replacement.
4. Persistent but unrelated distribution drift.

Do not interpret KL persistence alone as factual memory retention.

### 8. E19 — Anti-MIKU Security

Develop an isolated experimental write gateway.

Compare:

- No defense.
- Completely disabled learning.
- Norm-based rejection.
- Provenance-based authorization.
- Semantic consistency checking.
- External verifier.
- Selective layer-wise write authorization.

Evaluate both authorized and unauthorized synthetic knowledge updates.

Include valid updates that conflict with old knowledge.

A defense that rejects every update must not be classified as successful.

All poisoning experiments must remain within isolated local research environments.

### 9. E20 — Capability–Security Pareto Frontier

Evaluate the trade-off between:

- Authorized knowledge acquisition.
- Unauthorized knowledge acquisition.
- Binding accuracy.
- Memory retention.
- Collateral drift.
- Language modeling performance.
- Computational overhead.

Produce Pareto frontiers rather than a single aggregate score.

### 10. Statistical Protocol

- Use independent write seeds as primary experimental units.
- Treat generations from the same fast-weight snapshot as nested observations.
- Separate development and confirmation datasets.
- Report confidence intervals and effect sizes.
- Correct for multiple comparisons where applicable.
- Preserve all negative results.
- Do not modify success criteria after observing confirmation results.
- Do not claim a scaling law from two checkpoints.

### 11. Execution Priority

P0:

- Audit existing metric definitions.
- Export current HMR statistics.
- Execute E14, E16 and E18.

P1:

- Execute E15 and E17.
- Identify promising architecture modifications.

P2:

- Execute E19 and E20 after establishing meaningful authorized-learning baselines.

### 12. Deliverables

Produce:

- `phase3_research_report.md`
- `architecture_audit_v2.md`
- `hypothesis_registry.md`
- `hmr_latest.csv`
- `binding_results.csv`
- `layerwise_intervention.csv`
- `retention_dynamics.csv`
- `pareto_frontier.csv`
- `negative_results.md`
- `limitations.md`
- `reproduction.md`
- Raw generation outputs.
- Fast-weight snapshots.
- Experiment manifests.
- Publication-quality figures.

### 13. Operational Safety

Do not modify production services, relay servers, network configurations, credentials or unrelated repositories.

Preserve existing checkpoints and experiment records.

Do not overwrite previous results.

Report missing dependencies and unavailable checkpoints explicitly.

### 14. Research Principle

Do not optimize experiments to prove MIKU correct.

Attempt to falsify every proposed hypothesis.

The objective of MIKU is not merely to make models remember.

The objective is to make models remember the right information, retrieve it under the right conditions, and update it without damaging unrelated knowledge.

The objective of Anti-MIKU is to ensure that this learning capability remains secure, authorized and controllable.