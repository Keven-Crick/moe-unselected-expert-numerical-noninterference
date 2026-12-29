# When Unselected Experts Change the Output: Exact Floating-Point Boundaries and Noninterference in Mixture-of-Experts and Dense Transformers

**Author:** Keven Crick (`kevencrick@icloud.com`, ORCID [0009-0005-1705-5205](https://orcid.org/0009-0005-1705-5205), Independent Researcher)
**Version:** 1.0.0 (December 29, 2026) | **License:** Apache-2.0
**Version DOI:** [10.5281/zenodo.25761925](https://doi.org/10.5281/zenodo.25761925) | **Concept DOI:** [10.5281/zenodo.25761924](https://doi.org/10.5281/zenodo.25761924)
**Repository:** [https://github.com/Keven-Crick/moe-unselected-expert-numerical-noninterference](https://github.com/Keven-Crick/moe-unselected-expert-numerical-noninterference)

This repository contains the camera-ready manuscript (`latex/main.tex`, `latex/references.bib`, `latex/main.pdf`, 20 pages, 50 live-verified references in exact 1:1 BibTeX parity, 3 inline vector TikZ figures, zero embedded rasters) and self-contained offline reproduction package (`repro/`: 50 files [49 manifest-listed files + `repro/SHA256SUMS`], 674.66 KiB; zero pretrained model weights, zero third-party source code, and zero GitHub Actions CI workflows).

## Contribution Classification and Prior-Art Search Boundary

- **Contribution Badges:** **Rediscovery + Extension** | **Formalization** | **Independent Verification**. **Original Discovery is not claimed for any result**, and no claim of global priority is made.
- **Direct Prior Art Credited Up Front:** All headline findings sit under `OVERLAP-MUST-CITE` and build directly on M. Marosi (`arXiv:2612.04520v1`, Table 3 and p. 14: unselected-expert router drift through the full 256-way BF16 softmax denominator at zero modified-expert hits), A. Valeev (`doi:10.5281/zenodo.25144534`, Concept DOI `10.5281/zenodo.25144533`: single-unselected-row router divergence and selected-weight restoration on `Qwen4-35B-A3B`), and P. V. Konda (`arXiv:2612.02679v1`, alongside Sussmann 1992, Albertini-Sontag 1993, Fefferman 1994, Vlacic-Bolcskei 2021/2022, and Bona-Pellissier et al. 2023 on functional identifiability of LLaMA-style decoders).
- **Prior-Art Search Boundary (2026-12-29 UTC):** Searches across arXiv, Zenodo, Crossref, OpenAlex, GitHub, and Hugging Face were completed on December 29, 2026 UTC. MathSciNet, zbMATH, paywalled non-open-access venues, and private repositories were not exhaustively searched.
- **Compounding Leverage:** (1) *Contract-first router auditing* requiring ordered post-cast `(expert_id, weight_word)` verification across matched batch heights rather than hit counts or greedy argmax preservation; (2) *backend-convention-first dense auditing* pinning observation site, gain parameterization (`w` vs `1+w`), and rounding regime (`R` vs FP32/BF16); and (3) reusable zero-dependency pure-Init Lean 4.37.0 modules (`Interface.lean` [`S5`] and `Witness.lean` [`GB10`]).

## Summary of Verified Results

### 1. Observation Contracts and Exact MoE Softmax Midpoint Witness (`Qwen4-35B-A3B`)

- **Machine-checked observation contracts (`repro/lean/Interface.lean`):** Pure-Init Lean 4.37.0 separation of universal ordered-interface equivalence on `(Fin 256 x Fin 65536)^8` post-cast route transcripts (`S5.route_iff`, `S5.cells`), fixed-suffix pullbacks (`S5.pullback`), and reachable-state prefix-inductive execution certificates (`S5.reachable`, `S5.allSteps`, `S5.readOnly`, `S5.selectedOnly`, `S5.shield`).
- **Exact floating-point localization (`results/discovery.json`, `results/trace.json`, `results/drift.json`):** On NVFP4 `Qwen4-35B-A3B` (40 layers, 256 experts, top-8 renormalization), doubling one unselected layer-0 router row (`z_0`: `-4.8125 -> -9.625`, `0` hits, strict rank-8/9 gap `-4.625 > -4.65625`) rescales the eight selected FP32 probabilities onto a differently aligned binary32 grid (`+53,505` to `+92,448` binary32 ULPs at `B = 1`; slot 6 shifts by `+88,714` ULPs before renormalization), leaving a measured `+1` ULP residual at witness slot 6 (expert 138, raw `-4.59375`; `+2` ULPs on slot 0 at `B in {1, 2, 4}` and on slots 3-4 at `B = 5`). Because stock slot 6 lands directly on the BF16 round-to-nearest-even midpoint `M = 329/4096 = 164.5/2048`, the `+1` binary32 ULP (`2^-27`) shift flips BF16 word `15780 -> 15781` (`GB10.flip`) and alters `735,280 / 993,280` final BF16 logit words across the four token positions (`[0, 243986, 246342, 244952]`, peak `1.8984375`, `0/4` greedy flips; non-monotone 40-layer hidden-state drift `120 -> 24,259`, peak `24,267` at layer 30, 10 downward steps).
- **Two independent exact rational enclosures (`verify_all.py`, `GB10.strict`):** Degree-100 shifted Maclaurin and degree-80/81 signed-Lagrange Taylor enclosures in Python `fractions.Fraction` place the exact real selected share `r` at `92605272861375779 < 2^60 * r < 92605272861375780`, strictly above `2^60 * M = 92605267337805824` (`+0.643028` binary32 ULPs), showing ideal direct RNE would pick `15781` on both sides.

### 2. Matched Six-Batch-Height Sweep and Controlled Noninterference Mechanisms

- **Matched batch-height sweep (`B in {1, 2, 4, 5, 10, 16}`, `results/trace.json`):** Native route-weight diffs follow `[1, 2, 4, 0, 0, 0]` (preceding GEMM tiling perturbations shift 32 unselected raw logits by `1 ULP_BF16` at `B = 5` and 37 at `B in {10, 16}`, moving both sides onto word `15780`), early BF16 casting amplifies drift to `[15, 30, 60, 80, 250, 400]` (`S5.early`), and pre-linear dyadic row restoration stays at `[0, 0, 0, 0, 0, 0]`.
- **Two 40-layer mechanisms (`clean.json`, `hot.json`, `address.json`, `shield.json`):**
  1. **32-row FP8 PLE address partition:** `0` changed logits across `28,308,480` clean logits (`6` batches, `38` sequences, `114` positions, `36,480` slots; fail-closed layer-39 unread-expert assertion guard `check(self.ban not in active)` in `forward.py`), `241,125` changed logits on hot trigger `[218, 219, 65824]` (peak `0.5869140625`, `0/3` flips), and exact 4-address LCM certification (3 bigram moduli + trigram head 8, with head 9 as redundant fifth check) across the `248,320^3` triple domain contrasted against single-head aliasing (`[7, 2, 76752] -> op 1`).
  2. **Reversible dyadic row restoration (`GB10.dyadic`):** `0` changed logits across `37,744,640` logits (`6` batches, `38` sequences, `152` positions, `48,640` slots), explicitly scoped as paired alternating evaluation (not a concurrent production switch).

### 3. Dense-Transformer Boundary (`Muse-Glimmer-1.5-30B`)

- **Conditional affine obstruction and seven mod-251 minors (`span.json`, `normalized.json`, `S5.obstruction`):** Seven centered `6,656 x 6,656` minors yield nonzero mod-251 determinants `[8, 236, 144, 141, 12, 79, 22]` (integer mantissa reduction for the 2 packed `exact` views; dyadic `2^e mod 251` reduction for the 5 BF16/FP32 views). All 104 post-attention and post-FFN `(1+w)` norm tensors have `0` stored `-1.0` (`0xbf80`) entries, and `output_norm` applies unoffset gain `w` with all finite, strictly nonzero entries (`min |w|` code `14243`).
- **Sharp `(1+w)` offset-gain exception vs. untied input-lookup switch (`features.json`, `null_edit.json`, `glimmer.json`, `GB10.nibbles`, `GB10.erasedColumn`):** Exactly `14` stored `-1.0` (`0xbf80`) pre-FFN gains across `7` blocks (`2, 3, 5, 6, 10, 12, 13`) erase `559,104` real gate/up coefficients (`Delta W * D = 0`), witnessed by flipping `blk.2.ffn_gate[0, 376]` at byte `2,126,995,644` from `91 -> 90` (same-sign low nibble `11 -> 10`, scale `101`) with all 52 layer digests and both logit views bitwise identical. In contrast, substituting unused token ID `86067 -> 86068` on the untied `token_embd` input lookup leaves `16,163,840` clean logits/view intact across rows `0..7` while altering `1,994,084` BF16 **bytes** (peak `12.7265625`) and `5,214,175` FP32 **bytes** (peak `12.730239868164062`) on 0-indexed row 8 (9th batch row; JSON keys `glimmer_row9_*` in `expected_output.json`).
- **Positive-epsilon RMSNorm radial injectivity & SwiGLU uniqueness (`S5.radial`, `GB10.quiet`, `silence.json`):** Contrasts real-analytic diffeomorphism onto `B_{sqrt(d)}` with BF16 rounding collisions (`256 != 257` colliding under `PW.readNat`), and proves single-block SwiGLU down-projection uniqueness on surviving `(1+w)` axes (`1,038,336` gate/up pairs verified per view across 52 blocks; `83,066,880` nonzero calibration values over 80 positions strictly fenced as not proving a span or open patch).

## Anti-Inflation Verification Accounting

- **Pure-Init Lean 4.37.0 package (`repro/lean/`, `packages = []`, zero Mathlib, zero `sorry`/`axiom`/`native_decide`/`unsafe`):**
  - **`42` audited public theorems = `20` arithmetic foundation** (`Format.lean`: 9, `Checker.lean`: 11; namespace `PW`) **+ `22` paper-specific** (`Interface.lean`: 15 [`S5`], `Witness.lean`: 7 [`GB10`]; 19 prose + 3 auxiliary notes `S5.eps`, `S5.scaleMid`, `GB10.power`). `32` unrelated sidecar/store theorems from the 74-theorem superset are omitted. `edited_lean_files: []`.
  - **Two settled records in `repro/lean_verification_receipt.json`:** (i) `settled_dual_isa_reference_runs` (`status: "complete"`, `x86_64 == aarch64`, `cross_isa_digest` `9e59b24f61ccd493...`) certifying all 4 unmodified `.lean` proof modules on both architectures; (ii) `trimmed_public_package_x86_64_run` (`status: "complete_x86_64_only"`, `x86_64`-only `verify.py --with-lean` replay of `lean/`, `lake env leanchecker -v --fresh Audit`, planted-False and corrupted-`Witness.olean` refusals, and **`18/18` paired accepted twins + `18/18` refused false semantic mutants**, digest `bd1be254e427784b...`).
- **Offline Python controls (`repro/verify_all.py`):** **`296/296` paper-specific routing/trajectory negative controls** (`256` router-score corruptions + `40` layer weight-drift injections) + **`28/28` in-memory single-fault damaged-copy refusals (`D01..D28`)**, kept strictly separate from inherited superset controls.

## Archived Reference Capture Source Disclosure

The `15` files under `repro/scripts/` (`forward.py`, `double.py`, `trace.py`, `shield.py`, `short.py`, `stock4.py`, `diagnostic.py`, `features.py`, `null_edit.py`, `glimmer_audit.py`, `addresses.py`, `span.py`, `rank.cpp`, `unpack.cpp`, `glimmer.py`; `14` byte-identical, `glimmer.py` has a line-1 module docstring cleanup whose code AST is identical after dropping the module docstring) are **archived reference capture source** preserved for transparency. They are **not standalone runnable directly inside `repro/scripts/`** without restoring the original `measure/src/` layout and supplying local Apache-2.0 model checkpoints, PyTorch/Transformers, C++ toolchain, and GPU/CPU hardware. All offline checks run directly through `repro/verify_all.py` and `repro/verify.py`.

## Quick Start (Offline, Read-Only Safe)

```bash
# 1. Verify root and repro SHA-256 manifests
sha256sum -c --strict SHA256SUMS
(cd repro && sha256sum -c --strict SHA256SUMS)

# 2. Fast offline verification (< 10 s; Python 3.11+ stdlib only, no Lean required)
python3 -I -B repro/verify_all.py

# 3. Full offline verification including Lean 4.37.0 build, 42/42 Audit.lean axioms,
#    lake env leanchecker -v --fresh Audit, refusal probes, and 18/18 paired twins/mutants
python3 -I -B repro/verify.py --with-lean

# 4. Point explicitly to an unpacked Lean 4.37.0 release directory (or offline elan shim)
python3 -I -B repro/verify.py --with-lean --toolchain /path/to/lean-4.37.0-linux
```

Both verifiers write nothing inside the repository tree and succeed on strictly read-only (`0555`/`0444`) copies invoked from `/`. Exit codes:
- `0`: all verification checks passed;
- `1`: failed verification check (manifest, checksum, receipt, enclosure, or control failure);
- `2`: missing required files or tools (such as Lean 4.37.0 in `verify.py --with-lean`) or CLI usage error (including unknown flags or passing `--with-lean` to `verify_all.py`).

## Repository Layout

- `latex/main.tex`, `latex/references.bib`, `latex/main.pdf`: camera-ready LaTeX source, 50-entry bibliography, and compiled 20-page PDF.
- `repro/`: self-contained offline verification artifact (`lean/`, `results/`, `scripts/`, `verify_all.py`, `verify.py`, `lean_mutants.json`, `lean_verification_receipt.json`, `expected_output.json`, `source_edits.json`, `README.md`, `ATTRIBUTION.md`, `LICENSE`, `SHA256SUMS`).
- `CITATION.cff`, `.zenodo.json`, `LICENSE`, `SHA256SUMS`: release metadata, Apache-2.0 license, and complete root SHA-256 manifest.
