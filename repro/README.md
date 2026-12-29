# When Unselected Experts Change the Output: Exact Floating-Point Boundaries and Noninterference in Mixture-of-Experts and Dense Transformers (Reproduction Package)

Copyright 2026 Keven Crick (kevencrick@icloud.com, ORCID 0009-0005-1705-5205). Licensed under the
Apache License, Version 2.0 (see `LICENSE`).

This folder is the clean-room offline reproduction package for version 1.0.0 of *When Unselected Experts
Change the Output: Exact Floating-Point Boundaries and Noninterference in Mixture-of-Experts and Dense
Transformers* (`moe-unselected-expert-numerical-noninterference`; Version DOI `10.5281/zenodo.25761925`,
Concept DOI `10.5281/zenodo.25761924`). It bundles a zero-dependency pure-Init
Lean 4.37.0 formalization (`lean/`), 17 archived numeric measurement receipts (`results/`), 15 archived
reference capture source files (`scripts/`), paired Lean semantic mutants (`lean_mutants.json`), and two
strictly read-only Python 3.11+ standard-library verification runners (`verify_all.py` and `verify.py`).
No network access, third-party Python libraries, or model weight files are required to run the offline
verification suite.

## Contribution Classification and Compounding Leverage

No claim in this package is assigned `Original Discovery`; all headline results sit under
`OVERLAP-MUST-CITE` and credit prior work up front (specifically M. Marosi, `arXiv:2612.04520v1`,
Table 3 and p. 14; A. Valeev, `doi:10.5281/zenodo.25144534`, Concept DOI `10.5281/zenodo.25144533`;
and P. V. Konda, `arXiv:2612.02679v1`, together with the classical functional-identifiability literature).

| Result | Contribution Badge(s) | Exact Grounding and Scoped Extension |
| --- | --- | --- |
| Observation-contract separation & sufficient execution certificates (`S5.route_iff`, `pullback`, `cells`, `reachable`, `readOnly`, `selectedOnly`, `allSteps`, `shield`) | **Formalization** | Pure-Init Lean 4.37.0 separation of universal ordered-interface equivalence on `(Fin 256 x Fin 65536)^8` post-cast words, fixed-suffix kernel equivalence, and reachable-read sufficient certificates (building on Goguen-Meseguer 1982 and prior Lean noninterference work). |
| Unselected-router-row BF16 midpoint crossing & signed-Taylor enclosure on Qwen4-35B-A3B (`S5.denominator`, `renorm`, `early`; `GB10.flip`, `strict`) | **Rediscovery + Extension**; **Formalization** | Credits Marosi (`2612.04520v1`) on full 256-way BF16 softmax denominator drift at zero hits and Valeev (`zenodo.25144534`) on single-unselected-row Qwen4-35B-A3B divergence. Adds two independent exact rational softmax enclosures (`92605272861375779 < 2^60 r < 92605272861375780` strictly above `2^60 M = 92605267337805824` for `M = 329/4096`), kernel-checked adjacent binary32-to-BF16 RNE casts (`15780` vs `15781`), `735,280 / 993,280` changed logit words with `0/4` greedy flips, and a matched 6-batch-height (`B = 1, 2, 4, 5, 10, 16`) native vs early-cast vs restored sweep. |
| Controlled noninterference implementations: FP8 PLE 32-row address partition & pre-linear dyadic row restoration (`GB10.dyadic`) | **Rediscovery + Extension**; **Independent Verification** | Credits Valeev (`zenodo.25144534`) on selected-weight restoration and Lo-Cheng (`zenodo.25297080`) on Qwen4 PLE structure. Adds exhaustive 4-address LCM certification across all `248,320^3` raw token triples alongside single-head aliasing (`[7, 2, 76752]`), `28,308,480` clean PLE logits (`241,125` hot trigger), and `37,744,640` dyadic restored logits (explicitly scoped as paired alternating evaluation). |
| Dense affine obstruction & positive-epsilon RMSNorm radial injectivity on Muse-Glimmer-1.5-30B (`S5.obstruction`, `radial`, `GB10.quiet`; 7 centered mod-251 minors) | **Formalization**; **Rediscovery + Extension** | Credits span/null-space editing duality (AlphaEdit, Dima) and RMSNorm squared-norm coupling (moneykoikoi, `zenodo.24054479` / Concept `24036161` and `zenodo.24128862` / Concept `24128861`). Mechanizes the cleared-denominator functional obstruction and `eps > 0` radial cancellation in Lean 4, checks 7 exact mod-251 `6,656 x 6,656` centered pivot products (`[8, 236, 144, 141, 12, 79, 22]`), and separates real injectivity from rounded-output collisions (`GB10.quiet`). |
| Sharp `1+w` offset-gain exception & unused-ID input-lookup switch (`GB10.nibbles`, `erasedColumn`) | **Rediscovery + Extension**; **Formalization** | Credits Gemma 2/3 zero-centered `1+w` RMSNorm parameterization. Measures the exact 14 stored `-1` (`0xbf80`) pre-FFN gains across 7 blocks (`559,104` invisible real gate/up coefficients), exhibits a same-sign packed NVFP4 nibble edit (`91 -> 90` at byte `2,126,995,644`) preserving all 52 layer digests and both logit views, and contrasts it with an unused-ID input-lookup switch (`86067 -> 86068`, `16,163,840` clean logits/view, `1,994,084` BF16 bytes changed on 0-indexed row 8 [9th batch row; JSON key `glimmer_row9_*` in `expected_output.json`]). |
| Analytic SwiGLU down-projection uniqueness corollary (`features.json`, `silence.json`) | **Rediscovery + Extension** | Credits Konda (`arXiv:2612.02679v1`) and classical neural identifiability for `g_j != +/- g_k` uniqueness; adds an elementary single-block proof on surviving axes after `diag(1+w)` and checks `1,038,336` gate/up row pairs per view across all 52 blocks. |
| Cross-architecture offline verification & MouseWurX recount | **Independent Verification** | Bit-identical `x86_64` and `aarch64` Lean 4.37.0 + receipt verification, independent signed-Taylor rational arithmetic, and independent MouseWurX zero-hit recount (`41/10,240` original, `15/10,240` uncensored). |

**Compounding Leverage:**
1. *Contract-first router auditing:* MoE router edits, quantization passes, and serving kernels claiming
   noninterference on untouched prompts must verify ordered post-cast `(expert_id, weight_word)`
   transcripts across matched batch heights, not zero hit counts or greedy argmax preservation alone.
2. *Backend-convention-first dense auditing:* Dense weight-editing audits must pin the observation site,
   gain parameterization (`w` vs `1+w`), and rounding regime (`R` vs FP32/BF16), separating dead
   unobservable coordinates from discrete address switches.
3. *Reusable pure-Init Lean modules:* `Interface.lean` (`S5`) and `Witness.lean` (`GB10`) depend solely
   on `Format.lean` and `Checker.lean` with zero Mathlib or external dependencies.

## Strict Anti-Inflation Inventory

* **Lean 4.37.0 theorems (`lean/`, 4 verbatim proof modules + `Audit.lean`):**
  * **42 public theorems audited in `Audit.lean`**, strictly decomposed as:
    * **20 arithmetic foundation theorems** (`Format.lean`: 9 in `PW`; `Checker.lean`: 11 in `PW`)
      — prerequisite BF16/E2M1/UE4M3 encoder and bounded-checker modules retained verbatim to satisfy
      the exact transitive import closure of `Interface.lean` and `Witness.lean`.
    * **22 paper-specific theorems** (`Interface.lean`: 15 in `S5`; `Witness.lean`: 7 in `GB10`), of
      which **19** directly back the manuscript prose and **3** (`S5.eps`, `S5.scaleMid`, `GB10.power`)
      are auxiliary/encoding notes.
  * The larger dual-architecture reference archive contained **74** theorems (**42** inherited sidecar = **20** retained arithmetic foundation in `Format.lean` and `Checker.lean` + **22** omitted sidecar theorems across `Bounds`, `Boundary`, and `Radius`; **10** omitted DeltaNet store theorems; and **22** retained paper-specific theorems in `Interface.lean` and `Witness.lean`, giving `42 = 20 + 22` audited here and `32 = 22 + 10` omitted). **Zero `.lean` files were edited** (`edited_lean_files: []`; all 4 proof modules are byte-identical to the verified reference archive; see `source_edits.json`).
* **Fail-closed controls:**
  * **296 paper-specific Python negative controls** (`256` post-edit router score corruptions on
    `results/discovery.json` + `40` layer-wise weight-drift injections on `results/clean.json`),
    reported strictly separately from the `760` inherited sidecar controls in the reference archive.
  * **28 single-fault in-memory damaged-copy controls** (`D01..D28`) exercised on every run of
    `verify_all.py` without touching disk.
  * **18 paired Lean semantic twins (`T01..T18`) & refused false mutants (`M01..M18`)** in
    `lean_mutants.json` directly covering `Interface.lean` (`S5.*`), `Witness.lean` (`GB10.*`),
    `Format.lean`, and `Checker.lean` (plus `leanchecker` refusal of both a planted `False` via
    `debug.skipKernelTC` and a corrupted `Witness.olean`).

## Running the Offline Verification Suite

Only Python 3.11+ (standard library only) is needed for `verify_all.py`. Both runners write nothing
inside this folder and succeed on a strictly read-only (`0555`/`0444`) tree invoked from `/`.

```bash
# Fast offline check (<10 s; no Lean required): manifest, source_edits, Lean hygiene,
# both rational softmax enclosures, all 17 receipts, 4-address LCM, 296 controls, and 28 damaged copies
python3 -I -B verify_all.py

# Full offline check including Lean 4.37.0 build, 42/42 Audit.lean axioms, leanchecker --fresh Audit,
# planted-False and corrupted-.olean refusals, and all 18 paired twins + 18 false mutants
python3 -I -B verify.py --with-lean

# Point explicitly to an unpacked Lean 4.37.0 release directory (or offline elan shim directory)
python3 -I -B verify.py --with-lean --toolchain /path/to/lean-4.37.0-linux
```

`verify.py --with-lean` validates the Lean 4.37.0 toolchain upfront (failing closed with exit code 2 in
under 0.5 s if missing or non-executable), strips `ELAN_TOOLCHAIN`, `LEAN_PATH`, `LEAN_SYSROOT`, and
`LEAN_SRC_PATH`, and resolves `lean --print-prefix` inside `lean/` where `lean-toolchain` lives.
`verify_all.py` rejects unknown flags (including `--with-lean`, pointing to `verify.py --with-lean`) with
exit code 2. Exit codes for both runners: `0` = PASS, `1` = failed verification check (including manifest,
checksum, receipt, enclosure, or control failures), `2` = missing required files/tools or CLI usage error.

## Important Distinction: Offline Verification vs. Archived Reference Capture Source

* **Runnable offline verification suite (`verify_all.py`, `verify.py`):** Self-contained, stdlib-only,
  read-only safe, and directly executable against `lean/` and `results/`.
* **Archived reference capture source (`scripts/`):** The 15 files under `scripts/` (`forward.py`,
  `double.py`, `trace.py`, `shield.py`, `short.py`, `stock4.py`, `diagnostic.py`, `features.py`,
  `null_edit.py`, `glimmer_audit.py`, `addresses.py`, `span.py`, `rank.cpp`, `unpack.cpp`, and
  `glimmer.py`) are **archived reference capture source** preserved for transparency and auditability.
  They are **not standalone runnable directly inside `repro/scripts/`** without restoring the original
  capture directory layout (for example, `glimmer_audit.py` and `null_edit.py` import from `measure/src/`
  and cross-check paired `results/glimmer.json` and `measure/results/glimmer.json` captures that differ
  only in `elapsed`) and supplying local Apache-2.0 model checkpoints, PyTorch/Transformers, C++
  toolchain (`rank.cpp`/`unpack.cpp`), and GPU/CPU hardware prerequisites.

## Key Verified Numbers and Trust-Boundary Fences

| Measurement / Theorem | Verified Value | Trust-Boundary Fence |
| --- | --- | --- |
| Exact selected share `r` (`discovery.json`) | `92605272861375779 < 2^60 r < 92605272861375780` vs midpoint `2^60 M = 92605267337805824` (`M = 329/4096`) | Both shifted-Maclaurin-100 and signed-Taylor-80/81 enclosures verified in Python `fractions.Fraction`; `GB10.strict` is conditional on this rational lower bound. |
| Final BF16 RNE midpoint flip (`trace.json`) | `M -> 15780` (`164/2048`), `M + 2^-27 -> 15781` (`165/2048`), strict rank-8/9 gap `-4.625 > -4.65625` | `GB10.flip` verifies `PW.code` on supplied integer mantissas, not CUDA warp reduction order; `S5.renorm` is a real/Nat identity, not a floating-point theorem. |
| 40-layer Qwen4 propagation (`drift.json`) | `735,280 / 993,280` words (`[0, 243986, 246342, 244952]`), peak `1.8984375`, `0/4` greedy flips; layer words `120 -> 24,259` (peak `24,267` at layer 30, 10 downward steps) | Non-monotone layer trajectory; single adaptively discovered 4-token prefix (`[1344, 1345, 1346, 1347]`), not a population frequency estimate. |
| Batch-height sweep (`trace.json`, `B = 1,2,4,5,10,16`) | Native `[1, 2, 4, 0, 0, 0]`, cast early `[15, 30, 60, 80, 250, 400]`, restored `[0, 0, 0, 0, 0, 0]` | Route-weight differences only; `B in {5, 10, 16}` refutes any shape-independent flip assumption. |
| PLE partition & dyadic restoration (`clean`, `hot`, `shield`) | `28,308,480` clean PLE logits (`241,125` hot trigger); `37,744,640` restored logits; 4-addr LCM over `248,320^3` triples | `shield.py` performs paired alternating evaluation, not a concurrent production serving switch. |
| Dense centered rank (`span.json`, `normalized.json`) | 7 mod-251 `6,656 x 6,656` determinants `[8, 236, 144, 141, 12, 79, 22]` | Offline replay checks pivot products and swap parity; binding pivots to raw checkpoint tensors requires re-running `span.py`/`rank.cpp` on the local checkpoint. |
| Dense `1+w` offset-gain exception & lookup switch (`features`, `null_edit`, `glimmer`, `silence`) | `14` erased axes (`559,104` invisible real coeffs); nibble `91 -> 90` at byte `2,126,995,644` (`52` traces match); `86067 -> 86068` gives `16,163,840` clean logits/view and `1,994,084` BF16 **bytes** (`5,214,175` FP32 bytes) on 0-indexed row 8 (9th batch row; clean rows 0..7; JSON keys `glimmer_row9_*` in `expected_output.json`) | `1,994,084` is BF16 **bytes**, not words; `1+w` erasure is backend-convention dependent; `83,066,880` nonzero SwiGLU values over 80 positions do not prove a span or open patch; CPU offline replay does not rerun GPU kernels or raw checkpoints. |

## Verification Runs

`lean_verification_receipt.json` records two complete, non-overlapping verification entries:
1. `settled_dual_isa_reference_runs` (`status: "complete"`): both settled cross-architecture (`x86_64`
   AMD EPYC 7B12 and `aarch64` Arm Cortex-X925/A725) CPU replays of the 74-theorem reference archive
   sharing bit-identical `cross_isa_digest` `9e59b24f61ccd493...`, certifying all four unmodified `.lean`
   proof modules (`Format.lean`, `Checker.lean`, `Interface.lean`, `Witness.lean`; `0` `.lean` edits) on
   both architectures.
2. `trimmed_public_package_x86_64_run` (`status: "complete_x86_64_only"`): complete `x86_64`-only
   (Intel Xeon E5-1650 v4) full run of `verify.py --with-lean` on the exact trimmed 42-theorem
   `MoENoninterference` package (`Audit.lean`, `lake env leanchecker -v --fresh Audit`, planted-False and
   corrupted-`Witness.olean` refusals, and `18/18` paired twins accepted + `18/18` false mutants refused,
   digest `bd1be254e427784b...`).

## Prior-Art Search Disclaimer

Literature searches across arXiv, Zenodo, Crossref, OpenAlex, GitHub, and Hugging Face were conducted on
2026-12-29 UTC. MathSciNet, zbMATH, paywalled non-open-access journals/proceedings, and unindexed private
repositories were not exhaustively searched; no claim of global priority is made.

## Files

| Path | Content |
| --- | --- |
| `verify_all.py`, `verify.py` | Runnable offline Python and full Lean 4.37.0 verification runners |
| `lean/Format.lean`, `lean/Checker.lean` | Verbatim arithmetic foundation modules (9 + 11 = 20 public theorems, `PW`) |
| `lean/Interface.lean`, `lean/Witness.lean` | Verbatim paper-specific Lean modules (15 + 7 = 22 public theorems, `S5` / `GB10`) |
| `lean/Audit.lean`, `lean/lakefile.toml`, `lean/lake-manifest.json`, `lean/lean-toolchain` | Standalone zero-dependency Lean 4.37.0 package manifest and complete 42-theorem axiom audit |
| `lean_mutants.json` | 18 paired accepted twins (`T01..T18`) and 18 refused false semantic mutants (`M01..M18`) |
| `lean_verification_receipt.json` | Settled dual-ISA reference receipts (`complete`), `x86_64`-only trimmed-package replay (`complete_x86_64_only`), and all 42 axiom sets |
| `expected_output.json` | Canonical JSON summary checked verbatim by `verify_all.py` |
| `source_edits.json` | Exact SHA-256 provenance record (`edited_lean_files: []`; 1 docstring-only edit in `scripts/glimmer.py` with identical code AST after dropping module docstring) |
| `results/*.json` (17 files) | Verbatim archived measurement receipts backing Tables 2-6 and Figures 1-3 (zero weights) |
| `scripts/*` (15 files) | Archived reference capture source (not standalone runnable without original capture layout and model checkpoints) |
| `ATTRIBUTION.md`, `LICENSE`, `SHA256SUMS` | Apache-2.0 attribution, license text, and strict SHA-256 manifest |
