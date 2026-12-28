---
name: ai-rosterbench
license: Apache-2.0
description: Use AI RosterBench to inspect model and agent configurations, compare activity scores and complementary errors, design sparse benchmark panels or rehearse evaluations offline.
---

# AI RosterBench

Start with the installed `rosterbench` command or the read-only MCP tools.
Use `--json` for programmatic results. Use `-q` for totals, default output for
scores, `-v` for configuration details and `-vv` for audit evidence.

- Use `rosterbench routes --json` to discover aliases. Catalog membership
  establishes neither account access nor current capacity. A CLI product may
  hide its serving model. Keep it distinct from a direct API deployment.
- Read the baseline `status` first. For `synthetic`, label every result
  fictional. Never select a live participant from a demonstration or
  attribute a demo score to a real product. Its `next_test` is null.
- Use `rosterbench capabilities --json` to find an activity. Compare complete
  arms under the same scoring rule. State the assigned and scored denominators.
  Treat the raw and normalized Python results as two views of the same data.
- For a user's constraints, pass an explicit TOML file with keys such as
  `providers = ["demo-grove"]` or `local_only = true` to
  `rosterbench recommend state --config rosterbench.toml -v --json`.
  Report empty eligible sets. Group unions assume a perfect selector.
  Describe candidates as experiments until independently qualified.
- Locate the three installed TOML files with `rosterbench examples`.
  Copy a file to your workspace before editing it.
- Use `rosterbench screen panel.toml --json` for a panel with `routes`,
  `suites`, `anchor` and `per_route`. For parameter interactions, use
  `rosterbench plan factors.toml -vv --json` with a `[factors]` table
  of string arrays. Report uncovered interactions and exclusions.
- A requested `rosterbench rehearse panel.toml` uses synthetic replies and local
  benchmark data. Keep simulated counts separate from observed performance.
  HumanEval requires explicit permission to execute code.

For live work, inspect the managed access preview and the exact quote privately.
Respect a fixed participant, restrictions on disclosure, retention, costs and
the user's authorization for the specific operation. Never turn a generated
recommendation or quote into consent. Reconcile an uncertain effect before
considering another attempt. Keep private bodies and account files out of reports.
