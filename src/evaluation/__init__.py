"""Phase 7 offline experiments over the existing ranking systems.

* :mod:`src.evaluation.ab_simulation` — offline A/B test simulation (deterministic
  assignment of simulated users to arms, per-arm metrics, between-arm and paired
  intervals). Not an online A/B test.
* :mod:`src.evaluation.metadata_ablation` — Phase 1 decision A3 ablation of the
  Amazon-metadata category features.
* :mod:`src.evaluation.inputs` — cache-only loading of the experiment inputs.
* :mod:`src.evaluation.report` — Markdown reports for ``reports/experiments/``.

Ranking metrics themselves live in :mod:`src.retrieval.evaluation` and
:mod:`src.ranking.evaluation` and are reused here, not duplicated.
"""
