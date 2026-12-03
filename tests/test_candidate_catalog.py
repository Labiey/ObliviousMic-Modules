import io
import json
import zipfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from obliviousmic.catalog import CATALOG_URL, OfficialCatalog
from obliviousmic.plugin_manager import PluginManager
from obliviousmic.sdk import ModuleRegistry

from tools import publish_release
from tools.prepare_catalog import ROOT, prepare
from tools.release_declarations import bind, write
from tools.validate_catalog import validate


def released(candidate):
    releases = {}
    for index, item in enumerate(candidate["modules"]):
        tag = f"{item['name']}-v{item['version']}"
        releases[tag] = {
            "id": index + 1,
            "draft": False,
            "tag_name": tag,
            "assets": [
                {
                    "id": index + 100,
                    "browser_download_url": item["download_url"],
                    "size": item["bytes"],
                    "digest": "sha256:" + item["sha256"],
                }
            ],
        }
    return bind(candidate, releases, "a" * 40)


def test_candidate_is_deterministic_accepted_by_host_and_preserves_published_entries(tmp_path):
    published = (ROOT / "catalog/index.json").read_bytes()
    first = prepare(tmp_path / "a" / "catalog.next.json", include_models=False)
    second = prepare(tmp_path / "b" / "catalog.next.json", include_models=False)
    assert first.read_bytes() == second.read_bytes()
    assert (ROOT / "catalog/index.json").read_bytes() == published
    candidate = json.loads(first.read_text("utf-8"))
    assert {x["name"] for x in candidate["modules"]} == {
        "campplus",
        "bsrnn",
        "asr",
        "asr_api",
        "tts",
        "subtitles",
        "translate",
        "denoise",
    }
    validate(first)
    first.write_text(json.dumps(released(candidate)), encoding="utf-8")
    catalog = OfficialCatalog(
        tmp_path, None, None, opener=lambda *_a, **_k: io.BytesIO(first.read_bytes())
    )
    assert all(item["compatible"] for item in catalog.read()["modules"])
    assert all(
        item["installation"] == {"direct": item["name"] in {"tts", "asr_api"}}
        for item in candidate["modules"]
    )
    duplicate = {**candidate, "modules": candidate["modules"] + candidate["modules"][:1]}
    first.write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(AssertionError, match="duplicate"):
        validate(first)


def test_candidate_installs_packages_through_catalog_and_restores(tmp_path):
    path = prepare(tmp_path / "packages" / "catalog.next.json", include_models=False)
    candidate = json.loads(path.read_text("utf-8"))
    candidate = released(candidate)
    path.write_text(json.dumps(candidate), encoding="utf-8")
    prepared = []
    registry = ModuleRegistry()
    manager = PluginManager(tmp_path / "data", registry)

    def open(request, **_kwargs):
        url = request.full_url
        if url == CATALOG_URL:
            return io.BytesIO(path.read_bytes())
        item = next(x for x in candidate["modules"] if x["download_url"] == url)
        response = io.BytesIO((path.parent / url.rsplit("/", 1)[1]).read_bytes())
        response.geturl = lambda: item["download_url"]
        return response

    setup = SimpleNamespace(prepare=lambda module_id, job: prepared.append(module_id))

    def installation(archive_path, job):
        with zipfile.ZipFile(archive_path) as archive:
            module_id = json.loads(archive.read("obliviousmic.module.json"))["module_id"]
        return nullcontext(lambda _registration=None: setup.prepare(module_id, job))

    setup.installation = installation
    job = SimpleNamespace(progress=lambda *_: None, checkpoint=lambda: None, commit=lambda fn: fn())
    catalog = OfficialCatalog(tmp_path / "data", manager, setup, opener=open)
    for item in candidate["modules"][2:]:
        record = catalog.install(item["module_id"], job, item["sha256"])
        assert record["bundle_sha256"] == item["sha256"]
    assert set(prepared) == {
        "org.obliviousmic." + name
        for name in ("asr", "asr_api", "tts", "subtitles", "translate", "denoise")
    }
    restored = PluginManager(tmp_path / "data", ModuleRegistry())
    assert restored.restore() == []
    assert {x["module_id"] for x in restored.discover()} == set(prepared)


def test_release_preflight_checks_supported_tag_and_catalog_digest_before_network(
    tmp_path, monkeypatch
):
    candidate = prepare(tmp_path / "catalog.next.json", include_models=False)
    monkeypatch.setattr(publish_release, "prepare", lambda **_kwargs: candidate)
    monkeypatch.setattr(
        publish_release, "request", lambda *_a, **_k: pytest.fail("unexpected publish")
    )
    current = json.loads((ROOT / "modules/tts/obliviousmic.module.json").read_text("utf-8"))[
        "module_version"
    ]
    name, version, package = publish_release.audited_package("tts-v" + current)
    assert (name, version, package["module_id"]) == ("tts", current, "org.obliviousmic.tts")
    for tag in ("tts-v99.0.0", "unlisted-v1.0.0", "../tts-v1.0.0"):
        with pytest.raises(ValueError, match="not in"):
            publish_release.audited_package(tag)
    data = json.loads(candidate.read_text("utf-8"))
    next(x for x in data["modules"] if x["name"] == "tts")["sha256"] = "0" * 64
    candidate.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        publish_release.audited_package("tts-v" + current)


def test_manual_promotion_rejects_bad_assets_and_publication_hosts(tmp_path):
    candidate = json.loads(
        prepare(tmp_path / "catalog.next.json", include_models=False).read_text("utf-8")
    )
    published = released(candidate)
    assert published["modules"][0]["declaration"]["distribution"]["asset_id"] == 100
    assert "distribution" not in candidate["modules"][0]["declaration"]
    legacy = tmp_path / "catalog/index.json"
    legacy.parent.mkdir()
    legacy.write_bytes(b"previous catalog")
    write(published, tmp_path)
    assert legacy.read_bytes() == b"previous catalog"
    assert json.loads((tmp_path / "catalog/v2/index.json").read_bytes()) == published
    for url in ["https://example.org/upload", "http://api.github.com/repos/x"]:
        with pytest.raises(ValueError, match="hosts"):
            publish_release.request(url)
