"""Artifact packaging and validation for data and browser pipelines."""

from csv import reader
from hashlib import file_digest, sha256
from html import escape
from importlib import import_module, metadata
import json
import math
import os
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[2]
FORMAT = 1


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def demo_assets(project):
    entry = ROOT / project.entry
    math = ROOT / "math"
    files = [entry, math / "math.css", math / "plots.js"]
    if project.companion:
        files.extend(sorted(entry.parent.glob("*.js")))
        files.extend(sorted(entry.parent.glob("*.css")))
        files += [ROOT / project.companion, ROOT / "mini-projects/assets/site.css"]
    else:
        files.append(math / "data.js")
    if any(not file.is_file() for file in files):
        raise ValueError(f"The static source files for {project.slug} are incomplete.")
    return tuple(dict.fromkeys(files))


def write_demo(project, stage):
    files = demo_assets(project)
    entry = f'<a href="{escape(project.entry)}">Open {escape(project.title)}</a>'
    title = escape(project.title)
    index = ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><meta name=\"viewport\" "
             f"content=\"width=device-width,initial-scale=1\"><title>{title}</title>"
             f'<main id="projects"><h1>{title}</h1>{entry}</main></html>\n')
    with ZipFile(stage / "browser.zip", "w", compression=ZIP_DEFLATED, compresslevel=8) as package:
        entries = {"index.html": index.encode("utf-8"),
                   **{file.relative_to(ROOT).as_posix(): file.read_bytes() for file in files}}
        for name, body in sorted(entries.items()):
            item = ZipInfo(name)
            item.compress_type = ZIP_DEFLATED
            package.writestr(item, body)
    metrics = {"entry": project.entry, "asset_count": len(entries), "files": sorted(entries)}
    (stage / "summary.json").write_bytes(json_bytes(metrics))
    return [{"file": file.relative_to(ROOT).as_posix(), "sha256": sha(file)} for file in files]


def input_specs(project):
    from studies.shared import SOURCES, dataset

    inputs = []
    for source in project.source_ids:
        if source.startswith("sklearn:"):
            kind = source.removeprefix("sklearn:")
            loader = getattr(import_module("sklearn.datasets"), f"load_{kind}")
            args = {"scaled": False} if kind == "diabetes" else {}
            data = loader(**args)
            digest = sha256()
            digest.update(data.data.astype("<f8").tobytes())
            digest.update(data.target.astype("<f8").tobytes())
            digest.update(json_bytes(list(data.feature_names)))
            inputs.append({"file": source, "rows": len(data.target), "sha256": digest.hexdigest(),
                           "url": project.source_url})
        else:
            path = dataset(source)
            address, checksum = SOURCES[source]
            inputs.append({"file": path.name, "bytes": path.stat().st_size, "sha256": checksum, "url": address})
    return inputs


def outcome_for(project):
    if project.module == "legacy":
        from .legacy import run
        return run(project.slug)
    module = import_module(f".{project.module}", __package__)
    return getattr(module, project.slug.replace("-", "_"))()


def validate_charts(views):
    if not views:
        raise ValueError("A research result must include a chart.")
    for title, spec in views.items():
        if not spec["x"] or not spec["series"] or spec["kind"] not in {"line", "bars", "dots"}:
            raise ValueError(f"Invalid chart structure in {title}.")
        for series in spec["series"]:
            if len(series["values"]) != len(spec["x"]) or not all(
                value is None or math.isfinite(value) for value in series["values"]
            ):
                raise ValueError(f"Malformed chart series in {title}.")


def table_records(tables):
    blocks = []
    for title, frame in tables.items():
        if frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"The result table {title} is empty or has duplicate fields.")
        blocks.append({"title": title, "columns": list(frame.columns.astype(str)),
                       "rows": json.loads(frame.to_json(orient="records", date_format="iso", double_precision=10))})
    if not blocks:
        raise ValueError("A research result must include a nonempty evidence table.")
    return blocks


def write_study(project, stage):
    import joblib
    import pandas as pd

    inputs = input_specs(project)
    outcome = outcome_for(project)
    validate_charts(outcome.charts)
    evidence = {
        "takeaway": outcome.takeaway, "counts": outcome.counts or {},
        "charts": [{"title": key, "spec": spec} for key, spec in outcome.charts.items()],
        "tables": table_records(outcome.tables), "model": outcome.schema,
    }
    (stage / "summary.json").write_bytes(json_bytes(evidence))
    next(iter(outcome.tables.values())).to_csv(stage / "results.csv", index=False, lineterminator="\n")
    if outcome.estimator is not None:
        joblib.dump(outcome.estimator, stage / "model.joblib", compress=3)
        schema = {**outcome.schema, "scikit_learn": metadata.version("scikit-learn")}
        (stage / "model.json").write_bytes(json_bytes(schema))
        pd.DataFrame([outcome.example]).to_csv(stage / "sample-input.csv", index=False, lineterminator="\n")
    return inputs


def run_id(manifest):
    return sha256(json_bytes({key: value for key, value in manifest.items() if key != "run_id"})).hexdigest()[:16]


def verify_bundle(bundle):
    manifest = read_json(bundle / "manifest.json")
    if manifest.get("format") != FORMAT or manifest.get("run_id") != run_id(manifest):
        raise ValueError("Manifest format or release fingerprint did not match.")
    files = manifest["files"]
    expected = {"summary.json", "browser.zip"} if manifest["kind"] == "browser" else {"summary.json", "results.csv"}
    if manifest["kind"] not in {"batch", "browser"} or not expected <= set(files):
        raise ValueError("The declared release files are incomplete.")
    if "model.joblib" in files and not {"model.json", "sample-input.csv"} <= set(files):
        raise ValueError("The model schema or input example is missing.")
    if {path.name for path in bundle.iterdir()} != set(files) | {"manifest.json"}:
        raise ValueError("The files on disk differ from the manifest.")
    for name, info in files.items():
        if name != Path(name).name or "\\" in name or not (bundle / name).is_file():
            raise ValueError(f"Invalid release path: {name}")
        path = bundle / name
        if sha(path) != info["sha256"] or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Checksum or size mismatch: {name}")
    summary = read_json(bundle / "summary.json")
    if manifest["kind"] == "browser":
        with ZipFile(bundle / "browser.zip") as package:
            names = sorted(package.namelist())
            if names != summary["files"] or summary["entry"] not in names or package.testzip():
                raise ValueError("The browser package does not match its asset listing.")
    else:
        validate_charts({result["title"]: result["spec"] for result in summary["charts"]})
        with (bundle / "results.csv").open(encoding="utf-8", newline="") as stream:
            header = next(reader(stream), None)
        if header != summary["tables"][0]["columns"]:
            raise ValueError("CSV fields differ from the primary table.")
    return manifest


def create_bundle(project, output):
    parent = output / project.slug
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=".build-", dir=parent))
    try:
        inputs = write_demo(project, stage) if project.browser else write_study(project, stage)
        versions = {} if project.browser else {name: metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "scipy", "networkx", "joblib")}
        manifest = {
            "format": FORMAT, "project": project.slug, "kind": "browser" if project.browser else "batch",
            "inputs": inputs, "runtime": versions,
            "files": {file.name: {"sha256": sha(file), "bytes": file.stat().st_size} for file in stage.iterdir()},
        }
        manifest["run_id"] = run_id(manifest)
        (stage / "manifest.json").write_bytes(json_bytes(manifest))
        verify_bundle(stage)
        final = parent / manifest["run_id"]
        try:
            stage.rename(final)
        except OSError:
            if not final.is_dir():
                raise
            verify_bundle(final)
        return final
    finally:
        if stage.exists():
            rmtree(stage)


def score_csv(bundle, source, output):
    import joblib
    import numpy as np
    import pandas as pd

    manifest = verify_bundle(bundle)
    if "model.joblib" not in manifest["files"]:
        raise ValueError("This project publishes a batch analysis and has no row-scoring model.")
    schema = read_json(bundle / "model.json")
    if metadata.version("scikit-learn") != schema["scikit_learn"]:
        raise ValueError(f"Load this model with scikit-learn {schema['scikit_learn']}.")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        header = next(reader(stream), [])
    if len(header) != len(set(header)):
        raise ValueError("Scoring CSV headers must be unique.")
    plain = pd.read_csv(source, dtype=str, keep_default_na=False)
    fields = {field["name"]: field["type"] for field in schema["fields"]}
    missing = set(fields) - set(plain.columns)
    if plain.empty or missing:
        raise ValueError("The scoring CSV needs rows and all model fields. Missing fields: " + ", ".join(sorted(missing)))
    features = pd.DataFrame(index=plain.index)
    for name, kind in fields.items():
        values = plain[name].str.strip()
        if kind == "number":
            numbers = pd.to_numeric(values, errors="coerce")
            valid = values.eq("") | np.isfinite(numbers)
            if not valid.all():
                raise ValueError(f"{name} requires finite numbers or blank entries.")
            features[name] = numbers.astype(float)
        else:
            features[name] = values.astype(object).where(values.ne(""), np.nan)
    model = joblib.load(bundle / "model.joblib")
    prediction = model.predict_proba(features)[:, 1] if schema["task"] == "probability" else model.predict(features)
    result = pd.DataFrame({"row": np.arange(1, len(prediction) + 1), "prediction": prediction})
    output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(prefix=".scores-", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        result.to_csv(temporary, index=False, lineterminator="\n")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
