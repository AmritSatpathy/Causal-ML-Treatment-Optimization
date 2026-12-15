import csv
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest

from causal_ml_treatment_optimization.experiments.report_evidence import _load_study
from causal_ml_treatment_optimization.experiments.sensitivity import paired_summary, study_cases
from causal_ml_treatment_optimization.policies.uncertainty import DEFAULT_PENALTIES

REPORT = Path(__file__).resolve().parents[1] / "report"
EVIDENCE = REPORT / "evidence"


@pytest.fixture
def primary_files(tmp_path: Path) -> tuple[Path, dict]:
    folder = tmp_path / "primary"
    folder.mkdir()
    cases, seeds = study_cases("primary")
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"cases": [asdict(case) for case in cases], "seeds": seeds,
                                    "penalties": DEFAULT_PENALTIES, "confidence": 0.95}))
    rows = [{"case": "primary", "seed": seed, "refits": {"successful": cases[0].refits, "failures": []},
             "test_budget": 2, "policies": {"point": {"value": 0.005, "spend": 2, "regret": 0.003},
                                          "penalized": {"value": 0.004, "spend": 1, "regret": 0.004}}}
            for seed in seeds]
    result = {"study": "primary", "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "runs": rows, "cases": [{"case": "primary", "paired": paired_summary([-0.001] * len(rows))}]}
    return tmp_path, result


def test_accepts_a_complete_manifest_and_matching_replicates(primary_files: tuple[Path, dict]) -> None:
    root, result = primary_files
    (root / "primary/results.json").write_text(json.dumps(result))
    manifest, observed = _load_study(root, "primary")
    assert len(manifest["seeds"]) == observed["cases"][0]["paired"]["replicates"]


@pytest.mark.parametrize("defect", ["manifest", "replicate", "refits", "budget", "summary"])
def test_rejects_inconsistent_evidence(primary_files: tuple[Path, dict], defect: str) -> None:
    root, result = primary_files
    first = result["runs"][0]
    if defect == "manifest":
        result["manifest_sha256"] = "0" * 64
    elif defect == "replicate":
        first["seed"] = result["runs"][1]["seed"]
    elif defect == "refits":
        first["refits"]["successful"] -= 1
    elif defect == "budget":
        first["policies"]["point"]["spend"] += 1
    else:
        result["cases"][0]["paired"]["mean"] = 0.0
    (root / "primary/results.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match={"manifest": "manifest", "replicate": "replicates", "refits": "refit counts",
                                         "budget": "infeasible", "summary": "paired summary"}[defect]):
        _load_study(root, "primary")


def test_published_figures_and_ablation_table_match_evidence() -> None:
    evidence = json.loads((EVIDENCE / "summary.json").read_text())
    files = evidence["exports_sha256"]
    assert set(files) == {"ablation.csv", "diagnostics.pdf", "policy-sensitivity.pdf"}
    for file, digest in files.items():
        assert hashlib.sha256((EVIDENCE / file).read_bytes()).hexdigest() == digest
    with (EVIDENCE / "ablation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    cases = evidence["exploratory"]["cases"]
    assert [row["case"] for row in rows] == [case["case"] for case in cases]
    for row, case in zip(rows, cases, strict=True):
        assert float(row["paired_per_1000"]) == pytest.approx(1000 * case["paired"]["mean"])
        assert float(row["coverage"]) == pytest.approx(case["coverage"])


def _number(value: str) -> float:
    return float(value.replace("−", "-").replace(",", ""))


def test_primary_and_public_report_tables_match_evidence() -> None:
    summary = json.loads((EVIDENCE / "summary.json").read_text())
    manuscript = (REPORT / "README.md").read_text()
    rows = [list(map(str.strip, line.split("|")[1:-1])) for line in manuscript.splitlines() if line.startswith("| ")]
    paired = summary["primary"]["summary"]["paired"]
    assert f"**{abs(paired['mean']) * 1000:.3f} fewer true incremental outcomes per 1,000 eligible rows**" in manuscript
    bounds = f"[{paired['lower'] * 1000:.3f}, {paired['upper'] * 1000:.3f}]".replace("-", "−")
    assert bounds in manuscript
    for label, key in (("Point uplift", "point"), ("Validation-tuned spread", "penalized"),
                       ("Empirical lower quantile", "lower_quantile"), ("Feasible synthetic oracle", "oracle")):
        row = next(row for row in rows if row[0] == label)
        value = summary["primary"]["summary"]["policies"][key]
        assert list(map(_number, row[1:])) == pytest.approx(
            [round(1000 * value["mean_value"], 3), round(1000 * value["lower_tail_p10"], 3),
             round(value["mean_treated"], 2), round(1000 * value["mean_regret"], 3)],
        )
    for item in summary["public"]["outcomes"]:
        row = next(row for row in rows if row[0].lower() == f"{item['dataset']} {item['outcome']}")
        assert int(row[1]) == item["test_rows"]
        values = [item["policies"][name]["contrasts"][ref]["dr"]["estimate"]["value"]
                  for name, ref in (("point", "no_treatment"), ("penalized", "no_treatment"), ("penalized", "point"))]
        assert list(map(_number, row[2:])) == pytest.approx(values, abs=0.5e-6)


def test_report_local_links_resolve_without_generated_study_outputs() -> None:
    for doc in (REPORT.parent / "README.md", REPORT / "README.md"):
        for target in re.findall(r"\]\(([^\s()]+)\)", doc.read_text()):
            if not target.startswith(("https://", "http://", "#")):
                assert (doc.parent / target.split("#")[0]).is_file(), f"Unresolved link in {doc.name}: {target}"
