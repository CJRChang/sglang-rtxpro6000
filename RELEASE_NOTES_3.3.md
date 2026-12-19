# Penny Royal 3.3

On one 96 GB RTX PRO 6000, Penny Royal now holds **1,513,408 tokens of shared GPU cache** in our Flash-Next setup. That’s **177,472 more tokens (+13.3%)** than we measured with 3.2.2. Each conversation can still use up to 524,288 tokens.

## Seven active requests on one GPU

The single-GPU FR-Spec recipe now defaults to seven requests, 36 Mamba state slots and a fixed verification width of four tokens. Penny shares the draft vocabulary before it sizes the cache and reuses temporary GPU buffers across expert layers. That leaves more memory for conversation history.

On the final native candidate we measured **218.48 tok/s** with one request and **744.64 tok/s total** with seven generating together. With kernels warm and no prefix hit, a 489,921-token prompt returned its first token in **34.55 seconds** and the answer included all three requested keys. [Measurements and settings](RESULTS.md#penny-royal-33)

## What happens when a conversation comes back

Penny now serves OpenAI Chat Completions, stateless Responses and Anthropic Messages through an embedded Rust server. When a client resends a long conversation, Penny can reuse the token IDs for the part of the rendered prompt that matches exactly. It can also reuse images it has already processed.

A separate Rust cache tree tracks which parts of the conversation the model has already processed. It coordinates attention data and Mamba state across GPU memory and HiCache, with optional NIXL storage for restarts. Thanks to **Jialin Ouyang** and the [upstream SGLang contributors](https://github.com/sgl-project/sglang/pull/32710) for the unified cache tree.

The server checks configured API keys, reports token usage and carries reasoning settings through all three APIs. The default one-GPU FR-Spec recipe enables strict thinking. Responses preserves tool identities when clients replay a conversation. You can quote a vision marker in a chat that also includes a real image ([#243](https://github.com/jpezzulli/pennyroyal/issues/243)). Non-streaming Chat retains the optional `prompt_token_ids` and `response_token_ids` fields.

## Less work on the GPU

Thanks to **[lihong (@leehom0123)](https://github.com/leehom0123)**, attention can read selected FP8 cache entries directly during prefill on long cached conversations. Penny also uses direct reads for eligible verification batches.

The new verification kernels process eight rows per tile for the gate and up projections and sixteen for the down projection. Compact sampling kernels decide which draft tokens to keep. Penny also specializes Gated DeltaNet projections for one or two active requests and fuses residual updates with normalization to save trips through GPU memory.

**FP8 remains the default for the conversation cache.** The model uses NVFP4 expert weights with losslessly packed FP8 scales. lihong also contributed [experimental NVFP4 cache storage](docs/qsa-nvfp4-kv.md). It’s off by default and outside the 3.3 qualification.

## Watch Penny work

Rust now reads Prometheus metrics without taking the Python interpreter lock. In a [paired test during development](RESULTS.md#metrics-polling), polling four times per second added about 16 seconds to a long prefill with the earlier reader. With the Rust reader, the same request took about 34 seconds with or without extra polling.

The native journal highlights throughput and cache usage. For a live view, enable the optional [Grafana Live dashboard](configs/pennyroyal/GRAFANA-LIVE.md). It’s off by default.

## Updating from 3.2

- **Native installs** need the Rust server, Rust cache tree and both W4 sampling libraries. Follow the [native update guide](BUILD.md#update-an-existing-install) before restarting.
- **Docker users** should update the image and [launch files](docker/pennyroyal/README.md#get-the-launch-files) together. The GitHub repository is now [jpezzulli/pennyroyal](https://github.com/jpezzulli/pennyroyal). The image stays at `ghcr.io/jpezzulli/sglang-rtxpro6000`.
- **Existing settings** take precedence. If you saved a width policy, request limit or Mamba slot count, clear that override to pick up the new default. Two-GPU and plain NEXTN launches keep their previous capacity and width defaults.

[Native qualification, coverage and exceptions](RESULTS.md#qualification-by-revision)

<details>
<summary>Pull requests by area</summary>

- **Conversation history, multimodal input and sampling** [#251](https://github.com/jpezzulli/pennyroyal/pull/251) · [#252](https://github.com/jpezzulli/pennyroyal/pull/252) · [#253](https://github.com/jpezzulli/pennyroyal/pull/253) · [#254](https://github.com/jpezzulli/pennyroyal/pull/254) · [#255](https://github.com/jpezzulli/pennyroyal/pull/255) · [#263](https://github.com/jpezzulli/pennyroyal/pull/263)
- **Rust cache and native modules** [#256](https://github.com/jpezzulli/pennyroyal/pull/256) · [#257](https://github.com/jpezzulli/pennyroyal/pull/257) · [#262](https://github.com/jpezzulli/pennyroyal/pull/262) · [#269](https://github.com/jpezzulli/pennyroyal/pull/269) · [#282](https://github.com/jpezzulli/pennyroyal/pull/282) · [#295](https://github.com/jpezzulli/pennyroyal/pull/295)
- **Rust request handling and API compatibility** [#264](https://github.com/jpezzulli/pennyroyal/pull/264) · [#265](https://github.com/jpezzulli/pennyroyal/pull/265) · [#266](https://github.com/jpezzulli/pennyroyal/pull/266) · [#267](https://github.com/jpezzulli/pennyroyal/pull/267) · [#268](https://github.com/jpezzulli/pennyroyal/pull/268) · [#270](https://github.com/jpezzulli/pennyroyal/pull/270) · [#271](https://github.com/jpezzulli/pennyroyal/pull/271) · [#272](https://github.com/jpezzulli/pennyroyal/pull/272) · [#274](https://github.com/jpezzulli/pennyroyal/pull/274) · [#275](https://github.com/jpezzulli/pennyroyal/pull/275) · [#276](https://github.com/jpezzulli/pennyroyal/pull/276) · [#280](https://github.com/jpezzulli/pennyroyal/pull/280) · [#281](https://github.com/jpezzulli/pennyroyal/pull/281)
- **Metrics, Grafana and diagnostics** [#260](https://github.com/jpezzulli/pennyroyal/pull/260) · [#261](https://github.com/jpezzulli/pennyroyal/pull/261) · [#273](https://github.com/jpezzulli/pennyroyal/pull/273) · [#277](https://github.com/jpezzulli/pennyroyal/pull/277) · [#278](https://github.com/jpezzulli/pennyroyal/pull/278) · [#279](https://github.com/jpezzulli/pennyroyal/pull/279) · [#285](https://github.com/jpezzulli/pennyroyal/pull/285) · [#286](https://github.com/jpezzulli/pennyroyal/pull/286)
- **Single-GPU defaults and setup** [#283](https://github.com/jpezzulli/pennyroyal/pull/283) · [#284](https://github.com/jpezzulli/pennyroyal/pull/284)
- **GPU memory, prefill and verification** [#248](https://github.com/jpezzulli/pennyroyal/pull/248) · [#258](https://github.com/jpezzulli/pennyroyal/pull/258) · [#259](https://github.com/jpezzulli/pennyroyal/pull/259) · [#287](https://github.com/jpezzulli/pennyroyal/pull/287) · [#288](https://github.com/jpezzulli/pennyroyal/pull/288) · [#289](https://github.com/jpezzulli/pennyroyal/pull/289) · [#290](https://github.com/jpezzulli/pennyroyal/pull/290) · [#291](https://github.com/jpezzulli/pennyroyal/pull/291) · [#292](https://github.com/jpezzulli/pennyroyal/pull/292) · [#293](https://github.com/jpezzulli/pennyroyal/pull/293) · [#294](https://github.com/jpezzulli/pennyroyal/pull/294)
- **Experimental NVFP4 KV** [#246](https://github.com/jpezzulli/pennyroyal/pull/246) · [#250](https://github.com/jpezzulli/pennyroyal/pull/250) · [#296](https://github.com/jpezzulli/pennyroyal/pull/296)
- **Repository rename** [#297](https://github.com/jpezzulli/pennyroyal/pull/297) · [#298](https://github.com/jpezzulli/pennyroyal/pull/298)

</details>
