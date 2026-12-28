# Changelog

## 0.1.1 · 2026-12-28

- Carry forward the upstream MCP 2.4.1 and Pydantic AI Slim 2.84.0
  updates. Regression checks cover forced tool-choice rejection, an
  attempted second submission and approval changes across versions.
- Report lifecycle dates and block confirmed redirects and shutdowns
  on the effective UTC day. Preserve original model IDs for replay.
  See the [catalog review](docs/catalog.md) before using an older route.
- Add `--strict-text-only` and `strict_text_only=True` for requests
  requiring tool prevention. Current native clients cannot pass this check.
- Document single-turn custom assignments with a tested offline example,
  private grading and preservation of unattempted cases.
- Distribute the wheel, source archive and checksums. Full Git history
  remains available through the repository.
- Install the three quick start TOML files with the wheel. Locate them
  with `rosterbench examples` from any directory.
- Missing datasets in the standalone package now point to `rosterbench bench fetch`.
- Model requests default to 512 output tokens from both Python and the CLI.
  Set `max_tokens=4096` explicitly to retain the old Python limit.
- Rejected native tool items now carry a fixed `tool_call` audit label.
  The label records activity without revealing arguments or claiming execution.
  Changes to the connector require fresh quotes.

## 0.1.0 · 2026-12-28

The first standalone release supports Linux with Python 3.14.

- Explore the model and client catalog from the CLI, Python, the bundled Agent Skill or the read-only MCP server.
- Rebuild the synthetic example and compare correctness, formatting and complementary successes.
- Select screening panels, cover pairs or triples of factors and rehearse with synthetic answers.
- Run supported benchmark suites with separately installed dependencies and data.
- Inspect managed requests and track private captures, budget reservations, dispatch events and outcomes.

The fictional example never selects a live participant. No workflow is qualified as a production default. Automatic fallback stays disabled.
