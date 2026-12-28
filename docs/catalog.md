# AI RosterBench model catalog review

**Reviewed 28 December 2026.** The catalog has 51 route aliases for
41 distinct provider and model pairs. Public documentation can describe
an endpoint without establishing current availability, billing, identity
or permission for a particular caller. No live probe is part of this review.

## Actions for study owners

Use `rosterbench routes -v --json` to inspect the requested model,
tool prevention and lifecycle. The [connector](../aieval/access/policy.py)
blocks live quotes and dispatch on the effective UTC day for the first
three entries. Preview and simulation preserve the requested ID. An
advisory by itself does not change eligibility.

| Requested model | Finding | Action |
|---|---|---|
| `gemini-4-argon` | [Google](https://aistudio.google.com/docs/deprecations#gemini-4-models) redirects existing projects to Carbon from 15 December 2026 and excludes new projects. | Blocked. Review identity and pricing evidence before comparing older calls across that boundary. Never relabel a past result based on the notice alone. |
| `gpt-4.1-mini-2025-04-14` | [OpenAI](https://developers.openai.com/api/docs/deprecations) lists shutdown on 14 January 2027 for both the alias and this snapshot. | Keep the pinned snapshot in historical fixtures. Choose any successor explicitly and establish a new baseline. |
| `gemini-3.1-flash-lite` | [Google](https://aistudio.google.com/docs/deprecations) lists shutdown on 7 May 2027. | Plan separately for work crossing this date. The 3.5 alias is a different model. |
| `magistral-medium-latest` | [Mistral](https://docs.mistral.ai/resources/deprecated/native-reasoning) marks the native reasoning family deprecated. The cited guidance gives no definite shutdown for this alias. | Advisory. Review reasoning settings, output parsing and identity before any new study. |

The supplied panel keeps its original IDs for offline exercises.
For new work, copy the file, review each route and obtain fresh quotes.
A change in model, settings or provider behavior can change the experiment.

## Remaining catalog

No further confirmed shutdown or forced redirect was identified for the
listed IDs in the sources below. A missing date is an open question.

| Provider | Scope and maintenance notes |
|---|---|
| [OpenAI](https://developers.openai.com/api/docs/models) | The [5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) snapshot, 5.6 Luna and Sol, 6 Luna, Sol and Astra, 6.1 Sol and Terra, 6.2 Sol and Astra and 6.3 Astra. Recheck product-client support separately from API model pages. |
| [Anthropic](https://platform.claude.com/docs/en/about-claude/model-deprecations) | Fable 5.2, Opus 5.5 and 5.6, Sonnet 4.6, 5.5 and 5.6, Haiku 4.5 and 5.5 were listed as active. A minimum support period ending does not establish a shutdown. |
| [Google](https://aistudio.google.com/docs/deprecations) | Flash 3.8, Flash-Lite 3.5 and Gemini 4 Carbon, Hydrogen and Neon. Track redirects independently of endpoint availability. |
| [DeepSeek](https://api-docs.deepseek.com/quick_start/pricing/) | `deepseek-flash` refers to the 4.1 Flash 1214 build and `deepseek-v4-pro` to the 0813 build in the reference. Record the observed version where available. Mutable aliases do not pin weights. |
| [Mistral](https://docs.mistral.ai/models) | Check the target of `mistral-large-latest` at each study boundary. Track the dated [Ministral 3B](https://docs.mistral.ai/models/ministral-3-3b-25-12) ID separately. |
| [Groq](https://console.groq.com/docs/models) | Both GPT-OSS sizes and Qwen 3.8 27B appear in the catalog. Review [preview status and changes](https://console.groq.com/docs/deprecations) before committing a study schedule. |
| [Kimi](https://platform.kimi.ai/docs/pricing/chat) | K3.1 Pro is listed. Reconfirm pricing, cache and context assumptions before quoting. |
| OpenRouter | Listings for [Gemma 4 31B free](https://openrouter.ai/google/gemma-4-31b-it:free), [Llama 4 Maverick](https://openrouter.ai/meta-llama/llama-4-maverick), [Qwen 3.8 Max 0902](https://openrouter.ai/qwen/qwen3.8-max-0902) and [GLM 5.3](https://openrouter.ai/z-ai/glm-5.3). Actual hosts and free capacity can change. Preserve routing evidence. |
| [Local Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Check the exact local Qwen2.5 0.5B artifact and runtime separately from the model card. |
