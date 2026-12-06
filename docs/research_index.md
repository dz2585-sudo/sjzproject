# AimRL research index

## Main results and evidence

[Recompute the headline numbers from saved windows](../README.md#check-the-main-results). The check averages within each study using its own held-out scenarios and the indicated training or frozen-model seeds.

| Study | Experiment report | Saved results and data | What to check |
| --- | --- | --- | --- |
| [Absolute vs. relative representation](tracking_improvement.md) | [Matched results and all training seeds](../results/tracking_improvement/results_summary.md#matched-results-and-all-training-seeds) | [Cross-seed summary](../results/tracking_improvement/evaluation/cross_seed_summary.json), [Final windows](../results/tracking_improvement/evaluation/final/), [comparison figure](../results/tracking_improvement/render/final_comparison.png) | Sum post-motion Manhattan distances and divide by total steps for each Absolute Base and Relative Base seed (10–12), then average the three Final means per method. |
| [Boundary information and learning-rate stability](tracking_boundary_stability.md) | [Held-out guarded performance](../results/tracking_boundary_stability/results_summary.md#held-out-guarded-performance) | [Per-seed table](../results/tracking_boundary_stability/per_seed.csv), [Final windows](../results/tracking_boundary_stability/evaluation/final/), [GIFs](../results/tracking_boundary_stability/demos/) | Divide close ticks by total ticks for each guarded R-Decay and B-Decay seed (60–64), then average the five Final fractions per condition. |
| [Two-cell action resolution](tracking_action_resolution.md) | [Results and paired effects](../results/tracking_action_resolution/results_summary.md#results) | [Comparison table](../results/tracking_action_resolution/comparison.csv), [paired effects](../results/tracking_action_resolution/paired_differences.csv), [Final windows](../results/tracking_action_resolution/evaluation/final/), [Stress windows](../results/tracking_action_resolution/evaluation/stress/), [comparison figure](../results/tracking_action_resolution/figures/D_C_H.png), [GIFs](../results/tracking_action_resolution/demos/) | For each Hybrid A10 and A14 model (seeds 60–64), divide hits by windows and close ticks by total ticks. Average by action set within each split and subtract A10 from A14 before rounding. |

## Related studies

| Study | Question and outcome | Evidence |
| --- | --- | --- |
| [Short-horizon planning with learned terminal values](tracking_planning.md) | Hybrid improves all five matched model pairs and reaches 75% close tracking with retained hits on Final. The relative +5-point target and Stress 75% remain unmet. | [Report](../results/tracking_planning/results_summary.md), [data](../results/tracking_planning/), [GIFs](../results/tracking_planning/demos/) |
| [Tracking–shooting reward trade-offs](tracking_shooting_tradeoff.md) | Same-action reward comparison across 21 trained models. | [Report](../results/tracking_shooting_tradeoff/results_summary.md) |
| [Firing guard](tracking_fire_guard.md) | Suppresses empty shots while leaving the physical tracking trajectory unchanged. | [Report](../results/tracking_fire_guard/results_summary.md) |

The [reproduction entry points](reproduce_latest_studies.md) cover saved-record analysis, frozen-model reevaluation, native rebuilding and optional exact training. The [action-resolution study guide](tracking_action_resolution.md#reproduction-and-publication-audits) documents the full verification. For the publication records see the [latest-studies release](../provenance/latest_studies_release/README.md), [action-resolution release](../provenance/action_resolution_release/README.md) and [current documentation revision](../provenance/research_navigation_revision/revision.json).
