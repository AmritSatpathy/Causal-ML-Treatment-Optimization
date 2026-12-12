# Uncertainty-Aware Causal ML for Budget-Constrained Treatment Optimization

Does penalizing uncertainty in estimated treatment effects improve marketing allocation under a fixed budget? This project will compare point-estimate uplift and uncertainty-aware policies on common cohorts, budgets and evaluation protocols.

The initial research protocol, synthetic simulator, public-data ingestion, and conventional baseline benchmark are complete. The CPU benchmark compares outcome prediction and treatment allocation separately and writes treatment group summaries, balance and overlap plots, and held-out policy point estimates. Hillstrom and corrected Criteo support schema-validated samples and reproducible splits. The simulator supports randomized and observational scenarios with known effects.

```bash
uv sync --locked
uv run --locked pytest
```

- [Quickstart](QUICKSTART.md) shows how to generate synthetic data, summarize public datasets and run the CPU benchmark.
- [Research](RESEARCH.md) defines the estimands, related work and evaluation protocol.
- [Design](DESIGN.md) describes the data interfaces, simulation and repository structure.
- [Plans](PLANS.md) gives acceptance criteria for M0–M11.
- [Progress](PROGRESS.md) records implementation and verification.
- [Experiments](EXPERIMENTS.md) records evidence and the protocol for future runs.
