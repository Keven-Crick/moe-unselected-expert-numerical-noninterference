# Attribution

Code, Lean 4 formalizations, verification scripts, and documentation in this reproduction package:
copyright 2026 Keven Crick (kevencrick@icloud.com, ORCID 0009-0005-1705-5205), licensed under the
Apache License, Version 2.0 (see `LICENSE`).

No model weights, tokenizer binaries, or third-party source code are bundled or redistributed in this
package. The JSON files under `results/` contain compact factual measurement receipts (SHA-256 hashes,
scalar router logits for one contextual witness position, layer-wise difference counts, modular pivot
witnesses, and calibration totals) generated from local copies of the upstream Apache-2.0 checkpoints
listed below.

## Upstream Models and Datasets

* **Qwen4-35B-A3B (MoE target):** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  and [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (Apache License 2.0;
  40 text layers, 256 routed experts, top-8 renormalization, Per-Layer Embedding table). Measurements
  were captured locally on NVIDIA GB10 using PyTorch 2.15.0+cu132 and Hugging Face Transformers 5.26.0
  (Apache License 2.0).
* **Muse-Glimmer-1.5-30B (Dense target):** [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
  and its NVFP4 / STQ-Basalt exports
  ([meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4),
  [florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt),
  Apache License 2.0; 52 blocks, hidden dimension 6,656, FFN dimension 19,968, zero-centered 1+w RMSNorm
  offset gains).
* **Expert Routing Statistics (Independent Recount Reference):**
  [MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics](https://huggingface.co/datasets/MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics/tree/5e9fbfc6da29fa496932a4aff24df9fad2d4248b),
  revision `5e9fbfc6da29fa496932a4aff24df9fad2d4248b` (Apache License 2.0). Cited for independent zero-hit
  reconciliation (41/10,240 original on 196,608 tokens under <32 suppression; 15/10,240 uncensored on
  393,216 tokens); no upstream dataset files are vendored here.

## Direct Prior Art Credited in the Companion Paper

* **M. Marosi** (`arXiv:2612.04520v1`, December 2026, Table 3 and p. 14; companion repo `Mapika/in-weight-computing`
  at `c8946af8`, MIT License): established that editing unselected cold-expert router rows changes full
  logit vectors at zero selected hits via the full 256-way softmax denominator in BF16.
* **A. Valeev** (`doi:10.5281/zenodo.25144534`, Concept DOI `10.5281/zenodo.25144533`, December 2026, CC BY 4.0):
  demonstrated single-unselected-row router divergence on Qwen4-35B-A3B with unchanged ordered selections
  and selected-weight restoration across 47,677,440 output logits.
* **P. V. Konda** (`arXiv:2612.02679v1`, December 2026) and the classical functional-identifiability
  lineage (Sussmann 1992; Albertini and Sontag 1993; Fefferman 1994; Vlacic and Bolcskei 2021, 2022;
  Bona-Pellissier et al. 2023): proved identifiability of LLaMA-style (RMSNorm + SwiGLU) decoders under
  nonzero weights and gate rows pairwise neither equal nor opposite.
* **M. West** (`xmattwest/autohalo` at `2c809d4737865df8b86ca261dc57f10cfc187eb9`, Apache License 2.0),
  **S. Khare** (`Siddhant-K-code/qwen-lab` at `bbb3188dd18df9ce2df9c449110772c601ba9dce`, MIT License),
  **pizzy00** (`pizzy00/averyputer` at `3ee09a058916fece6977f13c3aba7e4901c1dafe`, MIT License),
  **C. Lua** (`ChetasLua/qwen4-computer` at `5fc3b93872c2e175056d42d8ee7d1eef9898a5a8`, MIT License),
  **H. Lo and C.-Y. Cheng** (`doi:10.5281/zenodo.25297080`, Concept DOI `10.5281/zenodo.25297079`),
  **moneykoikoi** (`doi:10.5281/zenodo.24054479`, Concept DOI `10.5281/zenodo.24036161`; and `doi:10.5281/zenodo.24128862`, Concept DOI `10.5281/zenodo.24128861`), and companion publication
  **K. Crick** (`doi:10.5281/zenodo.25734298`, Concept DOI `10.5281/zenodo.25734297`, Apache License 2.0).
* **Lean 4** (de Moura and Ullrich 2021, Apache License 2.0): pinned toolchain `leanprover/lean4:v4.37.0`
  (commit `8ace68f13a4e75a6379035dc8cb6366221ca8c1d`, pure `Init`, zero external packages).
