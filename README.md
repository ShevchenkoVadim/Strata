<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

## This fork: `strata-q4-lite` tuned for two RTX 30-series cards

> **Branch `q4lite-batch-decode-prefill`.** Strata v0.2.27 plus changes to its Qwen4-35B-A3B engine `strata-q4-lite`
> (`engine/src/q4lite`, `engine/src/prefill/gdn_chunk.cu`). They are built and tuned for **NVIDIA Ampere (sm_86)** and
> run every day on an RTX 3090 (24 GB) + RTX 3080 Ti (12 GB, PCIe x4) with an i9-14900K and 91 GB RAM. Other
> cards fall back to the stock paths where noted. Not an official Strata release.

### What changed

| Area | Change |
| --- | --- |
| **Two cards** | Layer split over several GPUs (`STRATA_Q4_SPLIT="dev:end,dev"`, e.g. `1:14,0` = card 1 runs layers 0-13, card 0 the rest + head + drafter). Streams cross through pinned host buffers (GeForce has no P2P). One host thread per card for prompt reading. |
| **VRAM** | Before READY, warm-up requests create every CUDA graph and workspace; then experts fill the card down to 512 MiB free. The stock engine captured graphs later, on a full card (`graph instantiate: out of memory`). |
| **Conversation cache** | State snapshots every 4096 prompt tokens and at the end of each prompt; up to 4 parked conversations in pinned RAM. A follow-up turn or a switch back to a parked conversation resumes instead of re-reading the prompt. |
| **Pictures** | The server's picture requests (`GENI`) on CUDA: picture rows replace the `<|image_pad|>` embeddings, M-RoPE positions, picture-aware cache keys. The stock CUDA engine had no picture input. |
| **Long context** | The KV cache takes free VRAM before it evicts experts, and the QSA decode selection uses the split top-k and the halving scorer on Ampere (flat cost per token at any context). |
| **Parallel requests** | `STRATA_Q4_BATCH=4`: 4 batch slots, each with its own state. All busy slots decode as one batch through one CUDA graph per set of busy slots; a running request is moved into a slot when a second one arrives. |
| **Decode** | PLE table mapped in RAM (`STRATA_Q4_PLE_IO=ram`) instead of an NVMe read per row; top-64 sampling candidates computed on the card; a wider packed int8 GEMV; packed copies of the dense matrices (`STRATA_Q4_PACK=1`). |
| **Prefill** | Int8 tensor cores (`mma m16n8k32 s8`, sm_80+) for the routed experts and an int8 GEMM for the dense matrices. Activations are split into 3 int8 terms per 64-group (~22 bits). An 8-warp expert tile with word-wise superblock decode. New GDN chunk kernels (the 64×64 inverse in shared memory, fused forward). The host copy of the experts grows on demand. |
| **Packed-only matrices** | The original S8_K matrices are freed once their packed copies exist: 1.52 GiB back on the 3090, 0.58 GiB on the 3080 Ti, for experts and the KV cache. GDN `in_proj_qkv` / `in_proj_z` are packed too when they are S8_K (our own conversions). |

Every speed change was checked for output. Most are bit-identical to the code they replace. The rest stay within the
measured noise of the engine itself: changing the prompt chunk from 512 to 1024 tokens moves the output by KL 0.0047 / 0.0038.

### Test results

Setup: RTX 3090 + RTX 3080 Ti, layer split `1:14,0`, Strata 0.2.27 server (OpenAI API), int8 KV, 256K context,
Ultra-recipe Qwen4-35B-A3B weights + PLE Q8_0 table + MTP drafter (`--spec 2`), thinking on.
Prose and code are 2,000-token answers. The 28K test is a 27,976-token prompt with a needle (found every time) + 700 tokens after it.

| | stock engine, RTX 3090 alone | this branch, both cards |
| --- | ---: | ---: |
| Prose | 46.6-49.7 tok/s | **115.7 tok/s** |
| Code | 34.5-36.0 tok/s | **138.8 tok/s** |
| 28K prompt (time to first token) | 70 s (~400 tok/s) | **8.3 s (3,380 tok/s)** |
| Decode after the 28K prompt | 53.7-55.3 tok/s | **149.7 tok/s** |
| Picture (small, colours checked) | not supported on CUDA | **1.0 s** |
| Next turn of a 12K conversation | full re-read (~30 s) | **0.2-0.4 s** |
| VRAM left free | ~2 GB (1 GB reserve crashed) | 512 MiB |

**Decode at long context** (code corpus + an essay request, greedy, 1,000 tokens, through the server):

| Context | 16K | 64K | 128K | 160K | 200K | 240K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| before the long-context fix | 106.4 | 101.0 | 95.3 | 93.1 | 83.1 | 77.6 |
| **this branch** | **124.0** | **115.7** | **112.6** | **112.1** | **107.1** | **103.6** |

**Parallel requests** (4 slots, greedy 300-token streams, engine directly):

| Streams | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| tok/s each | 113.4 | 81-84 | 65-70 | 54-58 |
| **tok/s together** | 113.4 | **168.7** | **208.6** | **232.3** |

**Prompt reading, 24K prompt with the drafter** (engine directly, both cards unless noted):

| Step | Time |
| --- | ---: |
| stock engine, RTX 3090 alone | 54 s |
| expert staging + 1024-token chunks, 3090 alone | 18.8 s |
| two cards, one host thread per card | 12.5 s |
| int8 tensor cores (first version) | 8.46 s |
| new GDN kernels, 8-warp int8 expert tile, freed originals | **7.15 s** (prompt alone 6.80 s) |

**Quality** (teacher-forced on 22 texts: docs and Python, 5,632 scored tokens):

| Check | Result |
| --- | --- |
| Noise of the engine itself (chunk 512 vs 1024) | KL 0.0047 / 0.0038 |
| Int8 prefill vs fp16 tensor cores | KL 0.0048 / 0.0041, perplexity 4.773 / 3.474 vs 4.781 / 3.465 |
| Decode path vs the near-exact packed kernel | KL 0.0041 / 0.0032, perplexity 4.770 / 3.468 |
| Batch slots vs single requests | same tokens (greedy) |
| Drafter (MTP) output vs plain decode | identical |
| Sampled decode, same seed, card top-k vs host | same tokens |

### Build and use

```sh
# CUDA 13.0 toolkit (e.g. nvidia/cuda:13.0.2-devel-ubuntu24.04 + cmake + ninja)
cmake -S engine/src/q4lite -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH=86 \
      -DQ4LITE_VENDORED_ZSTD=ON '-DCMAKE_BUILD_RPATH=$ORIGIN' -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build build
```

The result `build/strata-q4-lite` replaces the binary of the image's engine package
(`/opt/strata/components/shapes/q4_lite/engine/0.1.74-linux-x86_64-cuda-cuda13`). Control checks each file's SHA-256 against
the package manifest (`engine-component.json`) but loads unsigned packages. So copy the package, put in the new binary,
write its hash into the manifest, drop the `signature` field, and mount the copy over that folder. Set
`STRATA_UPDATE_FEED` to a folder that does not exist, or setup fetches the stock engine. Engine settings go in the
container's `STRATA_SET`. The set used for the results above:

```
STRATA_Q4_SPLIT=1:14,0 chunk=1024 STRATA_Q4_PACK=1 STRATA_Q4_BATCH=4 STRATA_Q4_PLE_IO=ram
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `STRATA_Q4_SPLIT` | (one card) | layer split, `dev:end,dev` |
| `STRATA_Q4_PACK` | off | packed int8 copies of the dense matrices (originals freed) |
| `STRATA_Q4_PACK_KEEP_ORIG` | off | keep the S8_K originals too |
| `STRATA_Q4_BATCH` | 0 | batch slots for parallel requests |
| `STRATA_Q4_PLE_IO` | direct | `ram` = PLE table mapped, faulted in and mlocked (needs `memlock` unlimited) |
| `STRATA_Q4_TC_MODE` / `STRATA_Q4_MOE_TC_MODE` | 8 on sm_80+ | 8 = int8 tensor cores, 0 = fp16 hi + lo split |
| `STRATA_Q4_CONV_CACHE_MIB` | 16384 | conversation cache size (0 = off) |
| `STRATA_Q4_HOST_SAMPLE` | off | sample on the host (the old path) |
| `STRATA_Q4_GEMV_V2` | on | `0` = the exact packed split GEMV |
| `STRATA_Q4_TC8W` | on | `0` = the 4-warp int8 expert tile |
| `STRATA_GDN_KKT_OLD` | off | the old GDN kkt kernel |

---

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.27-windows-x64-setup.exe` · `Strata-0.2.27-linux-x86_64.AppImage` · `Strata-0.2.27-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

