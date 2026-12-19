# Penny Royal 3.3.1

## Codex compatibility restored

Penny Royal 3.3.0 could reject the first Codex message with HTTP 400 before the model saw it. The Rust Responses API now accepts `client_metadata` and `include=["reasoning.encrypted_content"]`. Client metadata stays out of the prompt and reply. Normal `metadata` still round-trips. Penny has no encrypted reasoning to return.

We tested Codex 0.179.0 against the native server. It streamed a reply, recalled the previous answer on the next turn, then ran a shell command and used the result in its answer. All 43 focused Rust Responses tests passed.

## Update

- [Native](BUILD.md#update-an-existing-install) — from 3.3.0, rebuild the Rust HTTP module and restart. You can reuse FlashInfer, the Rust cache tree and both W4 sampler libraries.
- [Docker](docker/pennyroyal/README.md#start-and-verify) — use `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.3.1` with your existing 3.3.0 settings.

The patch leaves inference, model settings, cache allocation and dependencies unchanged. Hosted OpenAI web search remains unsupported.

[Responses fix #306](https://github.com/jpezzulli/pennyroyal/pull/306) · [Version and packaging #307](https://github.com/jpezzulli/pennyroyal/pull/307) · [Release record](release-3.3.1.json) · [3.3 feature release](RELEASE_NOTES_3.3.md)
