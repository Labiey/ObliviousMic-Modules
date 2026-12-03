# ObliviousMic Modules

Official optional modules and distribution catalog for [ObliviousMic](https://github.com/Labiey).
Framework code and basic audio modules remain in the main project. This repository owns the
optional adapters, module-local reusable algorithms, initialization and package declarations.

WebUI installation badges describe author guidance. Packages that declare
`requirements.txt` let a compatible framework prepare missing Python dependencies on installation.
See [installation declarations and preparation requirements](docs/INSTALLATION_GUIDANCE.md).

| Module | Installation | First use | Weight license |
| --- | --- | --- | --- |
| [DPDFNet Denoise](docs/guides/DPDFNET_DENOISE_ZH_CN.md) | Installer includes both pinned ONNX models | Light / Enhanced, 48 kHz CPU; no enrollment or manual paths | Official Ceva-IP model card and source: Apache-2.0 |
| [CAM++](docs/guides/CAMPLUS_ZH_CN.md) | Release installer includes verified public ONNX | Select a parameter table and provide at least 3 seconds of suitable speech | Upstream ModelScope v1.0.0 declares Apache-2.0; download from sherpa-onnx, SHA-256 pinned |
| [BSRNN](docs/guides/BSRNN_ZH_CN.md) | Release installer includes the public speaker model used for enrollment | Import an authorized compatible template; provide suitable speech (at least 4 seconds); registration and baking run together | Current REAL-TSE template redistribution permission is unresolved |
| [Whisper](docs/guides/ASR_WHISPER_ZH_CN.md) | Release installer includes all four pinned Whisper resources | CPU/int8 defaults; automatic Chinese/English/Japanese detection | Whisper conversion model card: MIT; faster-whisper/CTranslate2: MIT |
| [ASR API](modules/asr_api/README.md) | Client-only installer, no models | OpenAI-compatible key/base/model, Azure Speech key/region or Bailian key/region | Original Apache-2.0 client; selected service and model terms remain separate |
| [TTS](modules/tts/README.md) | Release installer | Bailian or Azure key and region, or DeepSeek API key (1.5.0+) | Adapter Apache-2.0; cloud, model and voice terms remain separate |
| [Subtitles](docs/guides/SUBTITLES_ZH_CN.md) | Release installer | Windows floating window, no voice profile or model | Original Apache-2.0 code; Python/Tk runtime supplied separately |
| [Text Translation](modules/translate/README.md) | Release installer | Microsoft by default without a key; 13 web engines, 12 traditional API engines, one OpenAI-compatible interface | Combined module GPL-3.0; pinned LunaTranslator engine sources, no model weights |

Broadcast is no longer maintained or recommended as an official module. Its third-party extraction
is being reviewed locally for `Labiey/ObliviousMic-Broadcast-Module`; it is not published yet.
Previously installed official packages and their graph references are not automatically migrated.

Git contains no weight binaries. Release installers include only audited public CAM++/Whisper/DPDFNet resources.
Recordings, user embeddings, personalized models and unresolved BSRNN templates are excluded.
`LICENSE` applies to project code and Apache-licensed adapted OwnerMic leaves, except the GPL-3.0
translation module (see its own LICENSE/NOTICE), and not to all third-party
weights or dependencies. Read [licensing](docs/licensing.md) and [provenance](docs/provenance.md).

The local first-use and distribution tests require the same framework version; code packages are intended for installation through the framework catalog, not an implicit dependency on the main source tree.

Modules use stable IDs `org.obliviousmic.<name>` and Module API 1.0. Updated source packages use
the framework's Python environment declaration and dependency installer. The published catalog
continues to describe the versions and contents of its published ZIPs.

Build deterministic full installers: `python -m tools.build_module campplus` / `asr`.
Use `--code-only` only for development; those archives omit public model payloads.
`--wheelhouse PATH` adds prepared dependency wheels. A bundled Python worker declares its
interpreter in `runtime.python` and uses `--python-runtime PATH` to place a portable runtime
next to its entry module under `.venv/`.
Packages are published as GitHub Actions artifacts and per-module GitHub Release attachments.
Catalog entries pin package SHA-256 and size. `resources.json` identifies bundled model payloads, pinned fallback sources and separate weight licenses;
`setup.json` declares automatic bindings and first-use actions. [Package format](docs/module-format.md).

Prepare the module bundles in an ignored staging directory before publishing:

```powershell
python -m tools.prepare_catalog
python -m tools.validate_catalog --catalog dist/catalog.next.json
```

Translate needs a `langid` wheel built on the release machine, since its PyPI release provides
a source archive. Stage that wheel before preparing an installer for users with a minimal backend.
The framework resolves the remaining packages as wheels.

```powershell
python -m pip wheel --no-deps --wheel-dir dist/wheelhouses/translate "langid==1.1.6"
python -m tools.build_module translate --wheelhouse dist/wheelhouses/translate
python -m tools.prepare_catalog --wheelhouses dist/wheelhouses
python -m tools.validate_catalog --catalog dist/catalog.next.json --wheelhouses dist/wheelhouses
```

Use the same `--wheelhouses` directory if you rebuild that candidate for publication.

The generated candidate, model cache and ZIPs stay in ignored `dist/`. Model payloads are fetched/verified by the build, never committed. Review package licenses and acceptance
records, publish matching module releases, verify the attached bytes/digests, then promote the candidate
to `catalog/v2/index.json` for ObliviousMic 0.3.3 and later. Keep `catalog/index.json` and its
declarations pinned to installers readable by older hosts. The preparation command writes a candidate only.

Development requires an installed ObliviousMic SDK, plus `pip install -e .` and pytest.
Automated regression inputs are synthetic. Separate opt-in local acceptance has exercised real local
models, user-authorized cloud calls, a subtitle window and audio devices; those private artifacts and
credentials stay outside Git. See individual module READMEs and the framework's development record.
