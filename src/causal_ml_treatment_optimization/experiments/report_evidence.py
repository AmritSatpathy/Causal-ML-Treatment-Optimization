"""Export the report's aggregate evidence and figures from saved experiment artifacts."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from typing import Literal

from ..policies.uncertainty import DEFAULT_PENALTIES
from .sensitivity import paired_summary, practical_result, study_cases
from .sensitivity_plots import save_ablation_table, save_diagnostics, save_sensitivity


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_study(root: Path, study: Literal["primary", "exploratory"]) -> tuple[dict, dict]:
    manifest_path = root / study / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    results = json.loads((root / study / "results.json").read_text())
    cases, seeds = study_cases(study)
    if results["study"] != study or results["manifest_sha256"] != _sha(manifest_path):
        raise ValueError(f"{study} results do not match their manifest")
    if manifest["seeds"] != list(seeds) or manifest["cases"] != [asdict(case) for case in cases]:
        raise ValueError(f"{study} manifest differs from its declared protocol")
    if manifest["penalties"] != list(DEFAULT_PENALTIES) or manifest["confidence"] != 0.95:
        raise ValueError(f"{study} manifest has different penalties or confidence level")
    expected = {(case.name, seed): case.refits for case in cases for seed in seeds}
    rows = results["runs"]
    if len(rows) != len(expected) or {(row["case"], row["seed"]) for row in rows} != expected.keys():
        raise ValueError(f"{study} results do not cover the declared replicates")
    for row in rows:
        refits = row["refits"]
        if refits["successful"] + len(refits["failures"]) != expected[row["case"], row["seed"]]:
            raise ValueError(f"{study} has inconsistent refit counts")
        if study == "primary" and refits["failures"]:
            raise ValueError("The primary evidence requires a complete set of refits")
        for policy in row["policies"].values():
            if policy["spend"] > row["test_budget"] or policy["regret"] < -1e-12:
                raise ValueError(f"{study} includes an infeasible policy or oracle inconsistency")
    summaries = {item["case"]: item for item in results["cases"]}
    if len(results["cases"]) != len(cases) or summaries.keys() != {case.name for case in cases}:
        raise ValueError(f"{study} results do not summarize the declared cases")
    for case in cases:
        differences = [row["policies"]["penalized"]["value"] - row["policies"]["point"]["value"]
                       for row in rows if row["case"] == case.name]
        paired = paired_summary(differences)
        if any(not isclose(value, summaries[case.name]["paired"][key], rel_tol=0, abs_tol=1e-12)
               for key, value in paired.items() if value is not None):
            raise ValueError(f"{case.name} paired summary disagrees with the replicate values")
    return manifest, results


def _public_summary(path: Path) -> dict:
    source = json.loads(path.read_text())
    summaries = []
    for outcome in source["reports"]:
        provenance = outcome["provenance"]
        policies = outcome["policies"]
        summaries.append({
            "dataset": provenance["dataset"], "outcome": outcome["outcome"], "scope": provenance["source_scope"],
            "input_sha256": provenance["file_sha256"], "viewer_windows": provenance["viewer_windows"],
            "sample_rows": sum(part["rows"] for part in outcome["partitions"].values()),
            "test_rows": outcome["partitions"]["test"]["rows"],
            "test_outcome_mean": outcome["partitions"]["test"]["outcome_mean"],
            "selected_penalty": outcome["penalty_selection"]["penalty"], "successful_refits": outcome["successful_refits"],
            "policies": {name: {"treated": policies[name]["treated"], "contrasts": policies[name]["contrasts"]}
                         for name in ("point", "penalized", "lower_quantile")},
        })
    return {"report_sha256": _sha(path), "outcomes": summaries}


def build_evidence(root: Path, output: Path, *, public_report: Path | None = None) -> dict:
    """Write aggregate results and source digests, with no released rows or fitted models."""
    primary_manifest, primary = _load_study(root, "primary")
    exploratory_manifest, exploratory = _load_study(root, "exploratory")
    summary = primary["cases"][0]
    paired = summary["paired"]
    practical = practical_result(paired["lower"], paired["upper"])
    if primary["practical_result"] != practical:
        raise ValueError("Primary practical interpretation disagrees with the interval")
    diagnostics = next(row for row in exploratory["runs"] if "diagnostics" in row)
    segment_rows = [row for row in exploratory["runs"] if row["case"] == "rare_high_benefit"]
    report = {
        "synthetic_sources_sha256": {f"{study}/{artifact}": _sha(root / study / artifact)
                                     for study in ("primary", "exploratory") for artifact in ("manifest.json", "results.json")},
        "primary": {
            "protocol": primary_manifest["cases"][0], "penalty_grid": primary_manifest["penalties"],
            "lightgbm_settings": primary_manifest["lightgbm_settings"],
            "confidence": primary_manifest["confidence"],
            "practical_benchmark_per_1000": primary_manifest["practical_benchmark_per_1000"],
            "successful_refits": sum(row["refits"]["successful"] for row in primary["runs"]),
            "selected_penalties": dict(sorted(Counter(row["tuning"]["penalty"] for row in primary["runs"]).items())),
            "practical_result": practical,
            "summary": summary,
        },
        "exploratory": {
            "replicates": len(exploratory["runs"]), "seeds": exploratory_manifest["seeds"],
            "refit_level": exploratory_manifest["refit_level"],
            "successful_refits": sum(row["refits"]["successful"] for row in exploratory["runs"]),
            "cases": exploratory["cases"],
            "diagnostic_replicate": {key: diagnostics[key] for key in ("case", "seed")},
            "high_benefit_segment": {
                **{key: sum(row["segment"][key] for row in segment_rows)
                   for key in ("train_rows", "train_treated", "test_rows")},
                "selected": {name: sum(row["policies"][name]["segment_treated"] for row in segment_rows)
                             for name in segment_rows[0]["policies"]},
            },
        },
    }
    if public_report is not None:
        report["public"] = _public_summary(public_report)
    output.mkdir(parents=True, exist_ok=True)
    save_ablation_table(exploratory, output / "ablation.csv")
    save_diagnostics(diagnostics["diagnostics"], output / "diagnostics.pdf")
    save_sensitivity(exploratory, output / "policy-sensitivity.pdf")
    report["exports_sha256"] = {name: _sha(output / name) for name in ("ablation.csv", "diagnostics.pdf", "policy-sensitivity.pdf")}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the research report evidence from verified M10 results")
    parser.add_argument("--m10-dir", type=Path, default=Path("artifacts/m10"))
    parser.add_argument("--public-report", type=Path, help="Optional aggregate report from the bounded public runs")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        build_evidence(args.m10_dir, args.output_dir, public_report=args.public_report)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
