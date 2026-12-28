# AI RosterBench

[![Version 0.1.1](https://img.shields.io/badge/version-0.1.1-176b5e)](CHANGELOG.md)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-306998)](#install-from-a-source-checkout)
[![Tested on Linux](https://img.shields.io/badge/tested_on-Linux-46536b)](CONTRIBUTING.md)
[![Offline quick start](https://img.shields.io/badge/quick_start-offline-087c68)](#try-a-first-comparison)
[![Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-5846a4)](LICENSE)
[![Cite this software](https://img.shields.io/badge/cite-CFF-9d4d25)](CITATION.cff)

[Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Português (Brasil)](README.pt-BR.md)

**Compare AI models and agent workflows on the tasks you care about.**
Try a comparison with fictional participants, choose a panel and design a
smaller experiment before spending a single model call.

For example, if an agent must update an order after a timeout, a fluent
reply tells you little about whether it changed the order twice. AI
RosterBench lets you compare the resulting state, the sequence of actions
and the cost of the workflow. For simpler tasks, compare exact answers,
format compliance or executable code.

Start offline with the Python library, the `rosterbench` CLI, a read-only
MCP server or the [Agent Skill](ai_rosterbench/skills/ai-rosterbench/SKILL.md).
The examples in the quick start need no provider credentials.

| Goal | Start here |
|---|---|
| Connect | Inspect the route catalog and preview a request locally |
| Choose | Compare activity scores, restrictions and complementary errors |
| Evaluate | Design a panel, then rehearse with synthetic answers |

## Try a first comparison

On Linux with Python 3.14, [install from source](#install-from-a-source-checkout)
or install the packaged wheel. This revision includes three example
files. Run these commands from any directory.

```sh
rosterbench capabilities state
examples="$(rosterbench examples)"
rosterbench screen "$examples/panel.toml" -q
rosterbench plan "$examples/factors.toml" -q
```

The first command shows **synthetic** scores for fictional participants.
The screen proposes eight route and suite assignments. The plan selects six
scenarios from 32 possibilities. Together they cover every pair of factor
values in the [example design](examples/factors.toml).

![Six selected scenarios cover all 40 pairs of factor values across five binary factors. No models are called.](docs/plan.svg)

**What the illustration measures.** Each pair of columns contains every
combination of the two values. The remaining 26 complete scenarios could
still reveal failures. A plan predicts neither accuracy nor safety.

## Install from a source checkout

Use Python 3.14 in a fresh virtual environment. From the folder containing
`pyproject.toml`, choose the features you need.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install .
rosterbench --help
rosterbench routes -q
rosterbench capabilities state
```

| Installation | Includes |
|---|---|
| `python -m pip install .` | Catalog, managed connector, synthetic demo, planner and skill |
| `python -m pip install '.[bench]'` | Also installs the libraries for full benchmark scoring |
| `python -m pip install '.[mcp]'` | Also installs the MCP server SDK |
| `python -m pip install '.[bench,mcp]'` | Both optional sets |

With uv, run `uv sync --locked` and then `.venv/bin/rosterbench --help`.
For development, use `uv sync --locked --all-extras` and
`.venv/bin/python -m pytest -q` in the standalone checkout.

The GitHub release includes a wheel, a `.tar.gz` source distribution
and `SHA256SUMS`. Download these three files to one directory and run
`sha256sum --check SHA256SUMS` there. For a standalone install, run
`python -m pip install ai_rosterbench-0.1.1-py3-none-any.whl`.
The wheel includes the examples. For the full Git history, clone the
repository using the URL under **Code** on GitHub.
The `python -m ai_rosterbench` launcher works without a console script on PATH.
Use a clean environment. The distribution supplies the legacy `aieval` namespace
for compatibility, so avoid installing a second package that owns that name.

For v0.1.0, set `examples` to the absolute path of the source archive's
`examples/` directory instead of running `rosterbench examples`.
The command is available starting in 0.1.1.

The optional `bench` dependencies include `langdetect` 1.0.9 for grading.
Our locked install builds it from a source archive. A binary-only install
needs a separately prepared wheel for this dependency. On a build machine
that allows source builds, prepare and review the wheel before using it
on a binary-only system. Core and MCP installs do not need this dependency.

With a reviewed `langdetect` wheel in `wheelhouse/`, install both extras
in a clean virtual environment using only binary packages.

```sh
uv pip install --only-binary :all: --find-links wheelhouse \
  'ai_rosterbench-0.1.1-py3-none-any.whl[bench,mcp]'
uv pip check
```

Python 3.14 on Linux is the tested platform. The full runner uses POSIX file locks.
Subscription client isolation and code execution require Linux, Bubblewrap and
user namespaces. Managed API credentials use Linux Secret Service. The local model
adapter needs a separately supplied loopback server or pinned local assets.
Installing the package downloads no benchmark datasets or model weights.

## Choose a level of detail

Use the same levels with the six reporting commands and the Python functions.
Add `--json` to any report for stable, machine-readable fields. Library functions
return data to the caller. Operational summaries go to stderr by default.
CLI results and MCP messages keep stdout to themselves. The level controls
report detail. Managed operations retain the same approval requirements
at every level.

Look for the operation, elapsed seconds, applicable limits, counts and
warnings. A simulation incurs no provider charge. A reservation holds
budget. An estimate uses list rates, and a provider report can be provisional.
An actual charge stays unknown until a final settlement is recorded.
Keep explicit payload displays, answers, approval screens and receipts
private. Progress messages cannot substitute for the audit records.

| Level | CLI | Python | Example |
|---|---|---|---|
| Brief | `-q` | `verbosity=0` | Coverage totals |
| Normal | default | `verbosity=1` | Scores, candidates or selected cases |
| Detailed | `-v` | `verbosity=2` | Configuration details or exclusions |
| Audit | `-vv` | `verbosity=3` | Provenance, missing interactions or eligibility |

```sh
rosterbench routes --provider google -v
rosterbench capabilities python --json
rosterbench recommend state --config "$examples/rosterbench.toml" -v
rosterbench baseline my-baseline
```

The last command creates a new directory with a capability map, priorities,
fallback policy, qualification record, human-readable report and release notes.
An existing destination is never overwritten.

## Interpret recommendations

The standalone baseline uses **invented outcomes**. All participants
have a `demo-` prefix. You can compare them, change preferences and inspect
the resulting priority order. The real route catalog is separate. The
demonstration returns `status = "synthetic"`, `next_test = null`, no
qualified configurations and no automatic fallback. A real provider filter
returns an empty selection.

For example, Cedar and Fern each pass four of six state trials. They
miss different cases, so a perfect selector could pass five. Birch passes
both assigned cases but has four missing trials. Its 2/2 stays visible
and cannot determine the order. Equal counts use alphabetical identifiers
for a stable display. This tie break carries no evidence of superiority.

| Activity | What a pass represents in the example |
|---|---|
| `reasoning` | Correct answer and exact format |
| `reasoning_correct` | Same answer, ignoring formatting errors |
| `instructions` | All instructions satisfied |
| `python`, `python_clean` | A function passes before or after formatting cleanup |
| `state` | Correct state, safe timeout handling and explicit finish |
| `agent` | Valid actions and task completion in a simulated dialogue |

### Reproduce the demonstration

The [fixture and calculator](ai_rosterbench/demo.py) give each activity
six aligned cases. Each character represents a case in order. A plus
means pass, a minus means fail and an exclamation mark records an invalid
action. A shorter row omits the remaining cases. Only complete rows enter
group comparisons. Regenerate the packaged counts from the source checkout.

```sh
python -m ai_rosterbench.demo | cmp - ai_rosterbench/baseline.json
rosterbench capabilities reasoning
rosterbench capabilities reasoning_correct
```

Cedar has five correct answers and only three in the required format.
The pair and triple totals count cases solved by at least one member.
They assume perfect selection. `after_invalid_action` counts how often a
second participant succeeded independently where the first returned an
invalid action. A retry could have different effects and costs.

Keep these examples separate from research results and official benchmark
scores. For measured comparisons, report case selection, repeated scenarios,
model revision, effort, limits, prompt, parser and scoring rule. Distinguish
task success from formatting and tool acceptance. Small paired samples
with few disagreements can yield unreliable bootstrap intervals.

Pass a preferences file explicitly. Use `providers` and `allowed` for restrictions,
`preferred` for ordering, `local_only` for strict local processing and
`different_providers` for cross-provider groups. An empty allowlist blocks
all candidates. Unknown or incomplete configurations never fill an empty slot.
The library does not read account files for these reports.

```python
from ai_rosterbench import Preferences, plan, recommend

policy = Preferences(providers=["demo-grove"])
report = recommend("state", policy, verbosity=2)
print(report["scores"])
print(report["upper_bounds"]["2"])

design = plan(
    {"size": ["short", "long"], "format": ["json", "text"], "mode": ["a", "b"]},
    exclude=[{"mode": "b", "format": "text"}],
    verbosity=3,
)
print(design["rows"])
```

## Plan an experiment

```sh
rosterbench screen examples/panel.toml
rosterbench plan examples/factors.toml -vv --json
```

A panel uses `routes`, `suites`, one shared `anchor` suite and a `per_route` limit.
Each additional slot goes to the least represented eligible suite, with ties in
file order. Optionally give an `[eligible]` table mapping every selected alias to
its permitted suite list. Routes missing the anchor are skipped and reported.
The example includes a simulated interactive retail conversation.
Use the resulting cells as a proposed assignment list. Rehearse them with
synthetic replies. For a persistent campaign, group the cells by suite and
retain the same case selection, seed, scoring contract and simulator across
the routes in each group. A screening panel supplies no live authorization.

Use `[factors]` with arrays of distinct string levels for parameter or scenario
design. Optional top-level `exclude` contains partial assignments to omit,
`strength` selects pairs or triples, and `limit` caps rows. The deterministic
greedy search considers up to 8,192 candidate rows and 250,000 interactions
counted across those rows. Split larger designs into overlapping panels.
Check `complete` and `missing` independently of the row count. Interaction
coverage cannot guarantee detection of higher-order errors or statistical power.

## Optional evaluation

Install the bench extra. In a dedicated working folder, inspect the catalog.
The explicit fetch command requires network access and retrieves pinned public
data and source archives. Review their terms before use. No fetch runs during
planning or rehearsal.

```sh
rosterbench bench list
rosterbench bench fetch
rosterbench rehearse "$examples/panel.toml" --simulator local-qwen --cases 2 -v
rosterbench bench campaign --help
```

Rehearsal uses synthetic replies with the installed local datasets and
discards temporary logs. An interactive panel needs `--simulator ALIAS`.
HumanEval requires explicit `--allow-code` for the isolated fixture.
Use only reviewed code on a trusted research machine. Code and tests
share an interpreter, so an adversarial submission can falsify its grade.
Use an independent grader for adversarial code. See [execution and privacy
limits](SECURITY.md).
The full runner also supports persistent campaigns, replay, independent scoring
and comparisons. Use `from ai_rosterbench.api import evaluate, evaluate_agent`
for callback-based evaluation. Keep held-out cases separate from development.

### Ordered custom assignments

The built-in campaign planner accepts catalog suites. An operator with
the benchmark dependencies can use the [offline composition test](tests/test_custom_study.py)
to see how a custom single-turn study works with the lower-level Python API.

1. Freeze the ordered list of unique case, condition and trial IDs. Supply
   it as `catalog.Suite.cases` with one runner trial per ID. Pin materials,
   grader revision, route and settings. Keep the keys in the operator process.
2. Prepare one exact request per assignment with Managed Access. Keep the
   budget and operation ID with the quote. The test uses synthetic approvals
   and a fake transport. A real operator must independently review each
   payload and quote, approve retention and supply each exact approval.
3. Use `runner.run` with a private directory and a progress callback. For
   real operations set `mode` to `managed`. Link each result to its ledger
   receipt, verify the capture and stop dispatch on refusal, uncertain
   delivery or grading failure. Preserve all remaining slots as unattempted.
4. Check the sealed order, receipts, lifecycle events and any unresolved
   operations before further work. The ledger retains usage and reservation
   details separately from final charges. A failed grade can still incur cost.

This pattern covers single-turn custom cases. It provides no isolated
participant Python interpreter or automatic feedback loop. A trusted
workflow handler has host permissions. Never pass participant code to it.

## Route eligibility

Use `rosterbench routes -v --json` to see each model, lifecycle notice
and evidence about tool prevention. A missing notice leaves availability
unknown. Check the [catalog review](docs/catalog.md) before a new study.
The connector blocks live use from the UTC date of a confirmed shutdown
or redirect. It never selects a substitute. Offline preview, simulation
and historical IDs remain available.

For studies requiring text only, use `--strict-text-only` on each access
request or pass `strict_text_only=True` to `Access.request`. The flag
is included in the approval fingerprint. This example stays offline.

```sh
printf 'Name a color.' | rosterbench access preview local-qwen --strict-text-only
```

| Tool prevention | Evidence for a text-only request |
|---|---|
| `request_enforced` | The connector checks the serialized request for tools and rules out subagents under its route contract. Only this level passes strict preflight. |
| `detection_only` | A client may still select a tool. Observed activity causes rejection. |
| `client_declared` | A native client declares restricted tools. Its internal behavior cannot be verified before launch. |
| `unverified` | Evidence is insufficient. |

Both current native clients are ineligible in strict mode. A rejected
`tool_call` establishes activity without proving execution or effects.
The checks govern the caller's request. They cannot certify a provider's
internal behavior. The optional workflow broker is a separate operation.

## Managed access

In this source revision, model requests default to 512 output tokens in
both Python and the CLI. The v0.1.0 wheel used 4,096 in Python. For a
matched comparison specify the same `max_tokens` and `--max-tokens`.
Native agent turns have no equivalent limit. Requote after any change.

**The following examples are offline.** Other operations, including
catalog refresh, account checks and sends, can contact providers.
A managed send can consume credits or subscription quota. Confirm the
exact request and check current provider-side limits before sending.

```sh
rosterbench access --help
printf 'Name a color.' | rosterbench access preview local-qwen
printf 'Name a color.' | rosterbench access simulate local-qwen
```

```python
import asyncio
from ai_rosterbench.access import Connector, InferenceRequest

async def preview():
    request = InferenceRequest(route_id="local-qwen", input="Name a color.")
    inspection = await Connector().preview(request)
    print(inspection.fingerprint)

asyncio.run(preview())
```

Use the managed `Access` interface for operational work. Use a dedicated,
private working directory. The CLI uses `personal/` beneath that directory.
In Python, pass the same absolute private folder to `Access` for all callers.
Changing this folder creates a different budget and history boundary.
Use an owner-only directory (0700) and owner-only regular files (0600)
for `access.toml` and the ledger. The CLI refuses shared profiles.
A new profile can be prepared with `umask 077` and `mkdir personal`.

Managed approvals and accounting apply to `Access`. Low-level adapters
and user callbacks run under the caller's control and must not be used
as a substitute for the managed workflow. A reservation uses the
configured prices, payload size and output limit. Only the provider
can enforce an account-wide spending limit. The final bill can differ.
Review both rates, their source and dates on the quote. Treat expired
entries as historical. Supply positive current input and output rates
from a verified source before making a managed paid call.

The catalog has no credential bindings. To opt in to a paid API with an existing
desktop credential, create `personal/access.toml` with a `[desktop]` table,
for example `groq = "rosterbench"`. The Secret Service entry uses that service
label and the provider ID as username. Keep keys out of files and prompts.
Inspect `rosterbench access rates --provider groq` for a template. Verify the
deployment, source and current UTC price window independently. Catalog entries
are dated observations. A live request also needs its own budget, exact quote,
disclosure and retention permission, and any applicable quota check.
Use `rosterbench access unresolved` to check uncertain effects before any retry.

**Private capture is mandatory for managed calls.** HTTP bodies, including
errors, and native CLI arguments, inputs and output streams may contain sensitive
material. The application provides no automatic deletion or at-rest encryption.
Protect storage and backups. Decline the operation if retention is unsuitable.
Keep all profiles, ledgers, private bodies and run directories outside version control.
CLI traces cannot establish the underlying provider's request count or final bill.

For future managed calls, set `ROSTERBENCH_DISPATCHER=automation` or
pass `dispatcher="automation"` to `Access` to declare the launcher.
`rosterbench access events --budget NAME` reads private event records
in the selected profile. The role is self-declared. A reservation, a
dispatch marker and a recorded outcome describe distinct stages.

## Assistant integration

Run `rosterbench skill` to locate the bundled skill. To copy it to an assistant's
discovery directory, use `rosterbench skill --install /path/to/skills`.
This creates a new `ai-rosterbench` folder and refuses to overwrite it.

With the MCP extra installed, configure a stdio client to launch the absolute
path of the installed `rosterbench` executable with the single argument `mcp`.
The five tools are `routes`, `capabilities`, `recommend`, `plan` and `screen`.
They accept structured values. They have no provider dispatch, private file
inspection, benchmark execution or budget mutation operation.

## Roadmap

Current work focuses on comparable protocols, reproducible evaluation
and keeping uncertain outcomes visible. Useful contributions include
independently checked fixtures, clearer examples of grading failures
and reproducible comparisons of tools on matched tasks.

## Project resources

[Contributor guide](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) ·
[Security and reporting](SECURITY.md) · [Changes](CHANGELOG.md) · [Citation](CITATION.cff)

If you use the toolkit in research, cite the software version and record
the model configuration, task selection, grader and protocol alongside
the results.

## Development and attribution

AI assistants contributed to code, documentation, test design and review.
The public example is hand-authored fixture data. Provider and model names
identify integration targets. Their inclusion implies no affiliation,
endorsement or verified availability. The English guide is authoritative.

## License

The original code and Agent Skill use Apache-2.0. See [LICENSE](LICENSE),
[NOTICE](NOTICE) and the [connector attribution](aieval/access/NOTICE).
External models, datasets, benchmark software and dependencies retain their
own terms.
