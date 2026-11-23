#!/usr/bin/env python3
"""Generate and validate the authoritative article OpenQuake job set."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import dataclass
from pathlib import Path


SIZES = (225, 529, 892, 1658, 3454, 7071)
VARIANTS = ("sigmaminus", "sigmaplus")
ARTICLE_RETURN_PERIODS = (
    "1000 2000 5000 10000 20000 50000 100000 200000 500000 1000000"
)
MINIMAL_RETURN_PERIODS = "1000"
COMMON_REQUIRED_OUTPUTS = (
    "tsunami_portfolio_aal_stats.csv;tsunami_aal_stats.csv;"
    "risk_by_event_*.csv;agg_keys.txt;provenance.json;.complete"
)
FIELDNAMES = (
    "task_id",
    "profile",
    "scope",
    "token",
    "job_ini",
    "aggregation",
    "hazard_file",
    "export_dir",
    "required_outputs",
    "datastore_policy",
)


@dataclass(frozen=True)
class Job:
    profile: str
    scope: str
    token: str
    aggregation: str
    return_periods: str
    datastore_policy: str

    @property
    def hazard_name(self) -> str:
        if self.token == "true":
            return "tsunami_prob_true.hdf5"
        return f"tsunami_prob_{self.token}.hdf5"

    @property
    def relative_case(self) -> str:
        if self.token == "true":
            return "true"
        return self.token.replace("_", "/", 1)

    @property
    def ini_name(self) -> str:
        return f"job_{self.token}_{self.scope}.ini"

    @property
    def repository_hazard(self) -> str:
        return f"hazard/oq_inputs/{self.hazard_name}"

    @property
    def repository_export(self) -> str:
        return f"tmp_article_corrected/{self.scope}/{self.relative_case}"

    @property
    def required_outputs(self) -> str:
        if self.profile == "primary_foglio":
            return (
                "tsunami_portfolio_curves_stats.csv;"
                + COMMON_REQUIRED_OUTPUTS
            )
        return COMMON_REQUIRED_OUTPUTS


def jobs() -> list[Job]:
    generated = [
        Job(
            "primary_foglio",
            "foglio",
            "true",
            "Foglio",
            ARTICLE_RETURN_PERIODS,
            "delete_after_article_validation",
        )
    ]
    generated.extend(
        Job(
            "primary_foglio",
            "foglio",
            f"{size}_mean",
            "Foglio",
            ARTICLE_RETURN_PERIODS,
            "delete_after_article_validation",
        )
        for size in SIZES
    )
    generated.extend(
        Job(
            "sigma_foglio",
            "foglio",
            f"{size}_{variant}",
            "Foglio",
            MINIMAL_RETURN_PERIODS,
            "delete_after_article_validation",
        )
        for size in SIZES
        for variant in VARIANTS
    )
    generated.append(
        Job(
            "asset",
            "asset",
            "true",
            "id",
            MINIMAL_RETURN_PERIODS,
            "retain_until_event_compaction",
        )
    )
    generated.extend(
        Job(
            "asset",
            "asset",
            f"{size}_mean",
            "id",
            MINIMAL_RETURN_PERIODS,
            "retain_until_event_compaction",
        )
        for size in SIZES
    )
    assert len(generated) == 26
    return generated


def render(job: Job) -> str:
    return f"""[general]
description = Article risk rerun ({job.profile}, {job.token})
calculation_mode = event_based_risk
concurrent_tasks = 16
ses_seed = 42

[exposure]
exposure_file = ../../exposure/oq_inputs/exposure_model.xml

[vulnerability]
structural_vulnerability_file = ../../vulnerability/oq_inputs/vulnerability_model_cm.xml

[hazard sites]
gmfs_file = ../../hazard/oq_inputs/{job.hazard_name}
asset_hazard_distance = 0.01 # 10 m; OpenQuake expects this distance in km

[risk_calculation]
time_event = night
asset_correlation = 0
aggregate_by = {job.aggregation}
return_periods = {job.return_periods}
postrisk_func = tsunami.main
postrisk_args = {{'event_rates_file': '../../hazard/oq_inputs/event_rate_samples.csv','plot': False}}

[export]
export_dir = ../../{job.repository_export}
"""


def manifest_text(job_set: list[Job]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDNAMES, lineterminator="\n")
    writer.writeheader()
    for task_id, job in enumerate(job_set):
        writer.writerow(
            {
                "task_id": task_id,
                "profile": job.profile,
                "scope": job.scope,
                "token": job.token,
                "job_ini": job.ini_name,
                "aggregation": job.aggregation,
                "hazard_file": job.repository_hazard,
                "export_dir": job.repository_export,
                "required_outputs": job.required_outputs,
                "datastore_policy": job.datastore_policy,
            }
        )
    return stream.getvalue()


def expected_files(output: Path) -> dict[Path, str]:
    job_set = jobs()
    expected = {output / job.ini_name: render(job) for job in job_set}
    expected[output / "job_manifest.csv"] = manifest_text(job_set)
    return expected


def validate_source_inputs(root: Path, job_set: list[Job]) -> None:
    common = (
        root / "exposure/oq_inputs/exposure_model.xml",
        root / "vulnerability/oq_inputs/vulnerability_model_cm.xml",
        root / "hazard/oq_inputs/event_rate_samples.csv",
    )
    required = [*common]
    required.extend(root / job.repository_hazard for job in job_set)
    missing = sorted(str(path) for path in set(required) if not path.is_file())
    if missing:
        raise FileNotFoundError("Missing article inputs:\n" + "\n".join(missing))


def check_generated(output: Path, expected: dict[Path, str]) -> None:
    problems = []
    for path, content in expected.items():
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif path.read_text() != content:
            problems.append(f"out of date: {path}")
    extras = sorted(set(output.glob("job_*.ini")) - set(expected))
    problems.extend(f"unexpected generated job: {path}" for path in extras)
    if problems:
        raise RuntimeError("Generated article jobs failed validation:\n" + "\n".join(problems))


def parse_with_openquake(output: Path, job_set: list[Job]) -> None:
    try:
        from openquake.commonlib import readinput
    except ImportError as error:
        raise RuntimeError(
            "OpenQuake is unavailable; run --openquake-parse with the "
            "OpenQuake virtual-environment Python"
        ) from error
    for job in job_set:
        readinput.get_params(str(output / job.ini_name))
    print(f"OpenQuake parsed {len(job_set)} generated article jobs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate inputs and generated files without writing anything",
    )
    parser.add_argument(
        "--openquake-parse",
        action="store_true",
        help="also parse every generated INI using the installed OpenQuake",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs_dir = Path(__file__).resolve().parent
    root = jobs_dir.parent
    output = jobs_dir / "article_jobs"
    job_set = jobs()
    validate_source_inputs(root, job_set)
    expected = expected_files(output)
    if args.check:
        check_generated(output, expected)
        if args.openquake_parse:
            parse_with_openquake(output, job_set)
        print(f"Validated {len(job_set)} generated article jobs in {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    for path, content in expected.items():
        path.write_text(content)
    check_generated(output, expected)
    if args.openquake_parse:
        parse_with_openquake(output, job_set)
    print(f"Generated and validated {len(job_set)} article jobs in {output}")


if __name__ == "__main__":
    main()
