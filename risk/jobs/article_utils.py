#!/usr/bin/env python3
"""Safety and provenance helpers for the article Slurm launcher."""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
from pathlib import Path

import h5py


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculation_files(oqdata: Path) -> list[tuple[int, Path]]:
    found = []
    for path in oqdata.glob("calc_*.hdf5"):
        try:
            found.append((int(path.stem.removeprefix("calc_")), path))
        except ValueError:
            continue
    return sorted(found)


def embedded_job_ini(path: Path) -> Path:
    with h5py.File(path, "r") as handle:
        raw = handle["oqparam"][()]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    parameters = json.loads(raw)
    return Path(parameters["inputs"]["job_ini"]).resolve()


def max_calc_id(args: argparse.Namespace) -> None:
    calculations = calculation_files(args.oqdata)
    print(calculations[-1][0] if calculations else 0)


def resolve_calc_id(args: argparse.Namespace) -> None:
    expected = args.job_ini.resolve()
    matches = []
    for calc_id, path in calculation_files(args.oqdata):
        if calc_id <= args.after:
            continue
        try:
            if embedded_job_ini(path) == expected:
                with h5py.File(path, "r") as handle:
                    if "risk_by_event" not in handle or "agg_keys" not in handle:
                        continue
                matches.append((calc_id, path))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    if len(matches) != 1:
        rendered = ", ".join(f"{calc_id}:{path}" for calc_id, path in matches)
        raise RuntimeError(
            f"Expected exactly one completed calculation for {expected} after "
            f"calculation {args.after}; found {len(matches)} ({rendered})"
        )
    print(matches[0][0])


def matching_outputs(output: Path, patterns: str) -> list[str]:
    problems = []
    for pattern in patterns.split(";"):
        matches = glob.glob(str(output / pattern))
        if len(matches) != 1:
            problems.append(f"{pattern}: expected 1 match, found {len(matches)}")
    return problems


def validate_outputs(args: argparse.Namespace) -> None:
    problems = matching_outputs(args.output, args.required_outputs)
    if problems:
        raise RuntimeError(
            f"Output validation failed in {args.output}:\n" + "\n".join(problems)
        )
    print(f"Validated outputs in {args.output}")


def check_completion(args: argparse.Namespace) -> None:
    problems = matching_outputs(args.output, args.required_outputs)
    provenance_path = args.output / "provenance.json"
    if provenance_path.is_file():
        try:
            provenance = json.loads(provenance_path.read_text())
            if provenance["task_id"] != args.task_id:
                problems.append("provenance task_id does not match")
            if Path(provenance["job_ini"]).resolve() != args.job_ini.resolve():
                problems.append("provenance job_ini does not match")
            if provenance["input_sha256"]["job_ini"] != sha256(args.job_ini):
                problems.append("generated job INI changed after completion")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            problems.append(f"invalid provenance: {error}")
    if problems:
        raise RuntimeError("Invalid completion state:\n" + "\n".join(problems))
    print(f"Task {args.task_id} already completed and validated")


def write_provenance(args: argparse.Namespace) -> None:
    inputs = {
        "job_ini": args.job_ini,
        "manifest": args.manifest,
        "hazard": args.hazard,
        "exposure": args.exposure,
        "vulnerability": args.vulnerability,
        "event_rates": args.event_rates,
    }
    payload = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(),
        "task_id": args.task_id,
        "profile": args.profile,
        "scope": args.scope,
        "token": args.token,
        "aggregation": args.aggregation,
        "calculation_id": args.calculation_id,
        "job_ini": str(args.job_ini.resolve()),
        "export_dir": str(args.output.resolve()),
        "datastore": str((args.oqdata / f"calc_{args.calculation_id}.hdf5").resolve()),
        "datastore_policy": args.datastore_policy,
        "openquake_version": args.openquake_version,
        "input_sha256": {name: sha256(path) for name, path in inputs.items()},
    }
    destination = args.output / "provenance.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, destination)


def path_argument(value: str) -> Path:
    return Path(value).expanduser()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    maximum = commands.add_parser("max-calc-id")
    maximum.add_argument("--oqdata", type=path_argument, required=True)
    maximum.set_defaults(function=max_calc_id)

    resolve = commands.add_parser("resolve-calc-id")
    resolve.add_argument("--oqdata", type=path_argument, required=True)
    resolve.add_argument("--after", type=int, required=True)
    resolve.add_argument("--job-ini", type=path_argument, required=True)
    resolve.set_defaults(function=resolve_calc_id)

    validate = commands.add_parser("validate-outputs")
    validate.add_argument("--output", type=path_argument, required=True)
    validate.add_argument("--required-outputs", required=True)
    validate.set_defaults(function=validate_outputs)

    completion = commands.add_parser("check-completion")
    completion.add_argument("--output", type=path_argument, required=True)
    completion.add_argument("--required-outputs", required=True)
    completion.add_argument("--task-id", type=int, required=True)
    completion.add_argument("--job-ini", type=path_argument, required=True)
    completion.set_defaults(function=check_completion)

    provenance = commands.add_parser("write-provenance")
    provenance.add_argument("--output", type=path_argument, required=True)
    provenance.add_argument("--oqdata", type=path_argument, required=True)
    provenance.add_argument("--task-id", type=int, required=True)
    provenance.add_argument("--profile", required=True)
    provenance.add_argument("--scope", required=True)
    provenance.add_argument("--token", required=True)
    provenance.add_argument("--aggregation", required=True)
    provenance.add_argument("--calculation-id", type=int, required=True)
    provenance.add_argument("--job-ini", type=path_argument, required=True)
    provenance.add_argument("--manifest", type=path_argument, required=True)
    provenance.add_argument("--hazard", type=path_argument, required=True)
    provenance.add_argument("--exposure", type=path_argument, required=True)
    provenance.add_argument("--vulnerability", type=path_argument, required=True)
    provenance.add_argument("--event-rates", type=path_argument, required=True)
    provenance.add_argument("--datastore-policy", required=True)
    provenance.add_argument("--openquake-version", required=True)
    provenance.set_defaults(function=write_provenance)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
