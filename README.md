# Uncertainty-Aware Causal ML for Budget-Constrained Treatment Optimization

Does penalizing uncertainty in estimated treatment effects improve marketing allocation under a fixed budget? This project compares point uplift and uncertainty-aware policies on common cohorts and budgets, with validation-only penalty selection and paired held-out evaluation.

The initial research protocol, synthetic simulator, public-data ingestion, conventional baseline benchmark, S-, T-, X-, R- and DR-learners, honest causal forest evaluation, synthetic uncertainty checks, budget-constrained allocation, and uncertainty-aware policy comparison are complete. The allocator supports incremental outcome and net value, exact top-k for uniform costs, and greedy and integer solvers for heterogeneous costs. Hillstrom and corrected Criteo support schema-validated samples and reproducible splits. The simulator supports randomized and observational scenarios with known effects.

In the prespecified 100-replicate synthetic study, validation-tuned spread penalization averaged 0.956 fewer true incremental outcomes per 1,000 eligible rows than point uplift. The paired 95% interval was [−1.234, −0.679]. [Study results and scope](EXPERIMENTS.md#m10-frozen-primary-and-sensitivity-study)

[Research report](report/README.md) · [Reproduction guide and data use](report/REPRODUCE.md) · [Aggregate evidence](report/evidence/summary.json)

```bash
uv sync --locked
uv run --locked pytest
```

- [Quickstart](QUICKSTART.md) shows how to generate synthetic data, summarize public datasets, and reproduce the CPU policy experiments and figures.
- [Research](RESEARCH.md) defines the estimands, related work and evaluation protocol.
- [Design](DESIGN.md) describes the data interfaces, simulation and repository structure.
- [Plans](PLANS.md) gives acceptance criteria for M0–M11.
- [Progress](PROGRESS.md) records implementation and verification.
- [Experiments](EXPERIMENTS.md) records the completed runs and their provenance.
