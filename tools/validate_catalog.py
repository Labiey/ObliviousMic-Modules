"""Validate published declarations and deterministic package digests without executing code."""

import argparse
import ast
import json
import tempfile
from pathlib import Path

from jsonschema import Draft202012Validator

from tools.build_module import build
from tools.catalog_network import ENTRY_NAMES, REPOSITORY_ID
from tools.prepare_catalog import CURRENT_CATALOG, LEGACY_CATALOG, module_wheelhouse

ROOT = Path(__file__).resolve().parents[1]


def validate(path=None, *, metadata_only=False, wheelhouses=None, cache=None, download=True):
    catalog_path = Path(path or ROOT / CURRENT_CATALOG).resolve()
    published = catalog_path in (ROOT / LEGACY_CATALOG, ROOT / CURRENT_CATALOG)
    catalog = json.loads(catalog_path.read_text("utf-8"))
    schema = json.loads((ROOT / "schemas/obliviousmic-module-v1.json").read_text("utf-8"))
    validator = Draft202012Validator(schema)
    assert (
        catalog["catalog_version"] == 1 and catalog["repository"] == "Labiey/ObliviousMic-Modules"
    )
    ids = [item["module_id"] for item in catalog["modules"]]
    assert len(ids) == len(set(ids)), "duplicate catalog module"
    for item in catalog["modules"]:
        name = item["name"]
        folder = ROOT / "modules" / name
        internal = json.loads((folder / ENTRY_NAMES["module"]).read_text("utf-8"))
        validator.validate(internal)
        assert "distribution" not in internal and internal["module_id"] == item["module_id"]
        if item.get("declaration", {}).get("distribution"):
            declared = item["declaration"]
            validator.validate(declared)
            assert declared["module_id"] == item["module_id"]
            assert declared["module_version"] == item["version"] and declared["api"] == item["api"]
            if (
                metadata_only
                and published
                and internal["module_version"] != item["version"]
            ):
                # Published declarations stay pinned while the next version is in development.
                source_version = tuple(map(int, internal["module_version"].split(".")))
                release_version = tuple(map(int, item["version"].split(".")))
                assert source_version > release_version
            else:
                assert {k: v for k, v in declared.items() if k != "distribution"} == internal
            distribution = declared["distribution"]
            assert catalog["repository_id"] == distribution["repository_id"] == REPOSITORY_ID
            assert (distribution["bytes"], distribution["sha256"], distribution["url"]) == (
                item["bytes"],
                item["sha256"],
                item["download_url"],
            )
            declaration_path = ROOT / item["declaration_path"]
            if published:
                assert declaration_path == catalog_path.parent / "declarations" / name / ENTRY_NAMES["module"]
                assert json.loads(declaration_path.read_text("utf-8")) == declared
        else:
            assert internal["module_version"] == item["version"] and internal["api"] == item["api"]
        assert name in {
            "campplus",
            "bsrnn",
            "asr",
            "asr_api",
            "tts",
            "subtitles",
            "translate",
            "denoise",
        }
        assert len(item["sha256"]) == 64 and 0 < item["bytes"] <= 1024 * 1024 * 1024
        if not metadata_only:
            with tempfile.TemporaryDirectory(prefix="obmic-catalog-") as stage:
                package = build(
                    name,
                    stage,
                    include_models=bool(item.get("bundled_resources")),
                    cache=cache,
                    download=download,
                    wheelhouse=module_wheelhouse(wheelhouses, name),
                )
            assert item["sha256"] == package["sha256"] and item["bytes"] == package["bytes"], (
                f"{name}: catalog {item['sha256']} / {item['bytes']} bytes; "
                f"built {package['sha256']} / {package['bytes']} bytes"
            )
            assert (
                item["module_id"] == package["module_id"] and item["version"] == package["version"]
            )
        assert (folder / "LICENSE").is_file() and (folder / "NOTICE").is_file()
        for source_path in folder.rglob("*.py"):
            ast.parse(source_path.read_text("utf-8-sig"))
        resources = json.loads((folder / "resources.json").read_text("utf-8"))["assets"]
        for resource in resources:
            if resource["auto_download"]:
                assert resource["redistribution"] == "allowed" and resource["license"] in {
                    "Apache-2.0",
                    "MIT",
                }
                assert len(resource["sha256"]) == 64 and resource["bytes"] > 0
            if resource["redistribution"] != "allowed":
                assert not resource["auto_download"]
    print("PASS: catalog declarations, package digests and licensing metadata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--wheelhouses", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    paths = [args.catalog]
    if args.catalog is None and args.metadata_only:
        paths = [ROOT / LEGACY_CATALOG]
        if (ROOT / CURRENT_CATALOG).is_file():
            paths.append(ROOT / CURRENT_CATALOG)
    for path in paths:
        validate(
            path,
            metadata_only=args.metadata_only,
            wheelhouses=args.wheelhouses,
            cache=args.cache,
            download=not args.offline,
        )
