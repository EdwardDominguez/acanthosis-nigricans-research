"""Read-only dataset access and local audit provenance."""

import hashlib
import json
import os
import platform
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import mkdtemp

import PIL
from PIL import Image, ImageOps

SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class AuditConfig:
    project_root: Path
    dataset_root: Path
    output_root: Path
    dataset_version: str
    source_zip: Path | None


def read_json(path, label):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} is missing.") from None
    except (OSError, UnicodeError, ValueError):
        raise ValueError(f"{label} could not be read as JSON.") from None


def load_config(path=None):
    project = Path(__file__).resolve().parent.parent
    path = Path(path).resolve() if path is not None else project / "dataset.local.json"
    values = read_json(path, "Local audit configuration")
    if not isinstance(values, dict):
        raise ValueError("dataset.local.json must contain a JSON object.")

    def resolve(key, default=None):
        value = values.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Set {key} in dataset.local.json.")
        return (path.parent / Path(value.strip()).expanduser()).resolve()

    dataset = resolve("dataset_root")
    output = resolve("output_root", str(dataset.parent / "acanthosis-audit-runs"))
    source_zip = resolve("source_zip") if "source_zip" in values else None
    version = values.get("dataset_version", "unspecified")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("dataset_version must be a nonempty string.")
    if any(output.is_relative_to(base) or base.is_relative_to(output) for base in (project, dataset)):
        raise ValueError("The audit output folder must be separate from the dataset and repository.")
    if source_zip is not None and (not source_zip.is_file() or source_zip.is_relative_to(output)):
        raise ValueError("source_zip must be an existing file outside the output folder.")
    missing = [split for split in SPLITS if not (dataset / split).is_dir()]
    if missing:
        raise FileNotFoundError("Missing dataset folders: " + ", ".join(missing))
    return AuditConfig(project, dataset, output, version.strip(), source_zip)


def source_files(directory):
    def fail(error):
        raise OSError("Could not inspect the dataset directory.") from error

    for current, directories, files in os.walk(directory, onerror=fail):
        current = Path(current)
        for name in sorted(directories + files):
            path = current / name
            if path.is_symlink() or path.is_junction():
                raise ValueError("Dataset paths must not contain symbolic links or junctions.")
        directories.sort()
        for name in sorted(files):
            yield current / name


def image_paths(directory):
    return {path.relative_to(directory).as_posix(): path for path in source_files(directory)
            if path.suffix.lower() in IMAGE_EXTENSIONS}


def load_image(path, *, orient=False):
    """Return a fully decoded image detached from its source file."""
    with Image.open(path) as image:
        if orient:
            return ImageOps.exif_transpose(image)
        image.load()
        return image.copy()


def load_coco(directory, split):
    """Return structurally valid records and the indices of rejected rows."""
    data = read_json(directory / "_annotations.coco.json", f"{split} COCO annotations")
    required = {
        "images": {"id": int, "file_name": str, "width": int, "height": int},
        "annotations": {"id": int, "image_id": int, "category_id": int},
        "categories": {"id": int, "name": str},
    }
    accepted, invalid = {}, {}
    for table, fields in required.items():
        rows = data.get(table) if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise ValueError(f"{split} COCO annotations must contain a {table} list.")
        accepted[table], invalid[table] = [], []
        for index, row in enumerate(rows):
            if isinstance(row, dict) and all(type(row.get(key)) is kind for key, kind in fields.items()):
                accepted[table].append(row)
            else:
                invalid[table].append(index)
    return accepted, invalid


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(config):
    files = {path.relative_to(config.dataset_root).as_posix(): sha256_file(path)
             for path in source_files(config.dataset_root)}
    return {"dataset_files": files,
            "source_zip": sha256_file(config.source_zip) if config.source_zip else None}


def code_version(config, notebook):
    files = [Path(__file__), config.project_root / "exploration" / f"{notebook}.ipynb"]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.project_root,
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"git_commit": commit, "files": {path.name: sha256_file(path) for path in files}}


@contextmanager
def audit_run(config, notebook, parameters):
    """Write an isolated report and fail the run if source integrity cannot be verified."""
    started = datetime.now(timezone.utc)
    config.output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-{notebook}-", dir=config.output_root))
    try:
        kernel_version = version("ipykernel")
    except PackageNotFoundError:
        kernel_version = None
    report = {
        "notebook": notebook, "started_utc": started.isoformat(), "dataset_version": config.dataset_version,
        "parameters": parameters, "environment": {
            "platform": platform.system(), "python": platform.python_version(), "pillow": PIL.__version__,
            "ipykernel": kernel_version,
        },
        "status": "failed", "source_unchanged": None, "results": {},
    }
    before = None
    try:
        report["code"] = code_version(config, notebook)
        before = snapshot(config)
        report["inputs_before"] = before
        yield report["results"]
        report["status"] = "completed"
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        try:
            if before is not None:
                after = snapshot(config)
                report["inputs_after"] = after
                report["source_unchanged"] = before == after
                if before != after:
                    raise RuntimeError("Source files changed during the audit.")
        except Exception as error:
            report["status"] = "failed"
            report["integrity_error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            temporary = directory / "run.tmp"
            temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            temporary.replace(directory / "run.json")
            print("Local audit report:", directory.name + "/run.json")
