# Module package format

Official Release installers use <module>-<version>.obmic.zip. GitHub Source ZIPs and development
code-only packages are not the full user installer. Large weight binaries never enter Git.

Each package contains obliviousmic.module.json, settings.schema.json, actions.schema.json, setup.json,
resources.json, runtime code, LICENSE, NOTICE and README.md. A package containing permitted public
weights additionally includes models/, complete model licenses and upstream model cards under licenses/,
and licensing.md. Code and weight licenses remain independent.

## Live audio workbench

In `settings.schema.json`, a property with `"apply_policy": "hot"` can optionally
declare `"workbench_control"`. Use `"field"` for the standard select, switch or
input, `"knob"` for a horizontally dragged dial, or `"fader"` for a vertical
slider. A knob or fader needs numeric `minimum` and `maximum`. Set `ui_step`
when a particular adjustment increment is useful.

The workbench uses the schema of the module version loaded by each running node.
It evaluates `visible_when` against the current draft, including the selected
provider. If a quick control is applicable, the card shows the quick controls
and an “All N parameters” button. Otherwise the card lists all applicable hot
fields directly. Older framework versions ignore this optional presentation
annotation. Module authors still implement the existing `update_parameters()`
contract.

| Module | Quick controls |
| --- | --- |
| Whisper | Recognition language |
| Online ASR | Recognition language for the current provider, request timeout |
| CAM++ | Inference silence floor knob |
| DPDFNet | Dry/wet mix knob |
| Text translation | Source language, target language |
| Online TTS | Voice for the current provider |
| Subtitles | Window width, top/bottom position |

“Switch live parameters now” applies the edited values at the next input
boundary for the current session. “Save current settings” writes the edited
fields to the saved graph or its linked preset after confirmation. Apply the
graph again to load saved values in a new session.

## Package verification

Each bundled resource declares bundled_path, license_file, original source/model revision, license,
redistribution=allowed, exact bytes and SHA-256. Current audited payload licenses are MIT/Apache-2.0.
Unresolved or prohibited weights cannot be bundled or automatically downloaded. BSRNN's template
remains local-import only. User voice assets and credentials are never public package content.

The host verifies the catalog package digest/identity, resource metadata and every model digest before
executing package code. Models are imported into the content-addressed public cache and removed from
the installed code directory to avoid duplicate model storage. Removing/upgrading module code does not
remove shared models or private profiles. Missing public cache resources can still use their pinned
upstream download declaration. Declared Python/native dependencies are installed separately.

Build full installers with python -m tools.build_module asr (or another module name).
Use --cache PATH --offline for local verified-cache builds, and --code-only only for development.
Prepare all release installers and a catalog candidate with python -m tools.prepare_catalog.
Validate the exact artifacts before publishing; publish and verify Release assets before promoting
catalog/index.json. Module tags and versions are independent.

Initialization runs on the control plane, never the audio callback. The minimum framework is the
matching ObliviousMic 0.3.0rc1 development build supporting bundled resources and large packages.
