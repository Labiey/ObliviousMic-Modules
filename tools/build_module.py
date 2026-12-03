"""Build deterministic code packages or licensed, model-inclusive release packages."""

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from jsonschema import Draft202012Validator

from tools.model_payloads import digest

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
MAX_BUNDLE_BYTES = 1024**3


def archive_member(relative):
    info = zipfile.ZipInfo(relative, (2026, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def _payloads(manifest, wheelhouse, python_runtime):
    runtime = manifest["runtime"]
    python = runtime.get("python", {})
    result = {}
    if wheelhouse is not None:
        if "requirements" not in manifest or python.get("environment") == "bundled":
            raise ValueError("wheelhouse requires shared Python requirements")
        for file in sorted(Path(wheelhouse).iterdir()):
            if not file.is_file() or file.is_symlink() or file.suffix != ".whl":
                raise ValueError("wheelhouse must contain regular .whl files")
            result[f"wheelhouse/{file.name}"] = file
    if python.get("environment") == "bundled":
        if python_runtime is None:
            raise ValueError("bundled Python requires --python-runtime")
        directory = Path(python_runtime)
        executable = directory / python["executable"].removeprefix(".venv/")
        if not executable.is_file():
            raise ValueError("bundled Python executable is missing")
        package = runtime["entrypoint"].partition(":")[0].split(".")[:-1]
        for file in sorted(directory.rglob("*")):
            if file.is_symlink():
                raise ValueError("bundled Python must contain regular files and directories")
            relative = file.relative_to(directory)
            if file.is_file() and "__pycache__" not in relative.parts:
                result["/".join([*package, ".venv", relative.as_posix()])] = file
    elif python_runtime is not None:
        raise ValueError("--python-runtime requires a bundled Python worker declaration")
    return result


def build(
    name,
    output=None,
    *,
    include_models=False,
    cache=None,
    download=True,
    wheelhouse=None,
    python_runtime=None,
):
    if include_models:
        from tools.model_payloads import build_release

        return build_release(
            name,
            output,
            cache=cache,
            download=download,
            wheelhouse=wheelhouse,
            python_runtime=python_runtime,
        )
    folder = ROOT / "modules" / name
    manifest = json.loads((folder / "obliviousmic.module.json").read_text("utf-8"))
    schema = json.loads((SCHEMAS / "obliviousmic-module-v1.json").read_text("utf-8"))
    Draft202012Validator(schema).validate(manifest)
    if (
        "distribution" in manifest
        or (folder / "manifest.json").exists()
        or (folder / "obliviousmic.theme.json").exists()
    ):
        raise ValueError("module source must contain one new internal declaration")
    if "requirements" in manifest and not (folder / manifest["requirements"]).is_file():
        raise ValueError("declared module requirements.txt is missing")
    payloads = _payloads(manifest, wheelhouse, python_runtime)
    output = Path(output or ROOT / "dist")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}-{manifest['module_version']}.obmic.zip"
    files = {}
    for file in folder.rglob("*"):
        relative = file.relative_to(folder)
        if file.is_file() and not {"__pycache__", "tests", ".venv", "wheelhouse"}.intersection(
            relative.parts
        ):
            files[relative.as_posix()] = file
    if (
        len(files) + len(payloads) > 16_384
        or sum(file.stat().st_size for file in [*files.values(), *payloads.values()])
        > MAX_BUNDLE_BYTES
    ):
        raise ValueError("module bundle exceeds installer limits")
    with tempfile.TemporaryDirectory(prefix=".package-", dir=output) as stage:
        temporary = Path(stage) / path.name
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for relative in sorted(files.keys() | payloads.keys()):
                info = archive_member(relative)
                if relative in payloads:
                    with payloads[relative].open("rb") as source, archive.open(info, "w") as target:
                        shutil.copyfileobj(source, target, 1024 * 1024)
                    continue
                file = files[relative]
                if file.suffix not in {".py", ".json", ".md", ".txt"} and file.name not in {
                    "LICENSE",
                    "NOTICE",
                }:
                    raise ValueError("module source contains prohibited file")
                # ZIP text stays UTF-8/LF across build platforms.
                archive.writestr(info, file.read_text("utf-8-sig").encode("utf-8"))
        if temporary.stat().st_size > MAX_BUNDLE_BYTES:
            raise ValueError("module bundle exceeds installer limits")
        temporary.replace(path)
    return {
        "module_id": manifest["module_id"],
        "name": name,
        "version": manifest["module_version"],
        "api": manifest["api"],
        "license": "GPL-3.0-only" if name == "translate" else "Apache-2.0",
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "source_path": "modules/" + name,
        "bundle_path": str(path),
        "bundled_resources": [],
        "declaration": manifest,
        "display_names": manifest.get("display_names", {}),
        "descriptions": manifest.get("descriptions", {}),
        "keywords": manifest.get("keywords", []),
        "author": manifest.get("author"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name",
        choices=[
            "campplus",
            "bsrnn",
            "asr",
            "asr_api",
            "tts",
            "subtitles",
            "translate",
            "denoise",
        ],
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--code-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--python-runtime", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.name,
                args.output,
                include_models=not args.code_only,
                cache=args.cache,
                download=not args.offline,
                wheelhouse=args.wheelhouse,
                python_runtime=args.python_runtime,
            ),
            indent=2,
        )
    )
