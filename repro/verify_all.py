#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Fast offline verification of the reproduction package (Python 3.11+ stdlib only).

Checks, strictly read-only from any working directory (including 0555/0444 trees from /):
  1. Strict SHA256SUMS manifest and inventory check (zero missing/extra/symlink files).
  2. source_edits.json verification (0 edited .lean files; AST-exact 1-line docstring edit in scripts/glimmer.py).
  3. Static Lean 4.37.0 hygiene (zero dependencies, zero forbidden tokens, 42-theorem Audit.lean parity:
     20 arithmetic foundation + 22 paper-specific) and receipt/mutant schema verification.
  4. Both independent exact rational softmax enclosures on results/discovery.json (degree-100 shifted
     Maclaurin AND degree-80/81 signed-Lagrange Taylor around slot 6) proving
     92605272861375779 < 2^60 * r < 92605272861375780 strictly above 2^60 * (329/4096) = 92605267337805824,
     plus exact rational BF16 RNE midpoint casts (15780 vs 15781).
  5. Complete audit of all 17 archived measurement receipts (discovery, trace, drift, clean, hot, shield,
     7 centered 6,656 x 6,656 mod-251 determinants, silence, features/14 erased 1+w axes, null_edit,
     glimmer byte diffs, and exact 4-address LCM certification across 248,320^3 triples).
  6. All 296 paper-specific routing & trajectory fail-closed negative controls (256 router-score
     corruptions + 40 layer-wise weight-drift injections).
  7. 28 single-fault in-memory damaged-copy refusals (zero disk writes, zero __pycache__).

Exit codes: 0 = PASS, 1 = FAIL (failed verification check, including manifest/checksum/receipt failures), 2 = missing prerequisite or CLI usage error.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
import re
import struct
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
RECEIPT = "lean_verification_receipt.json"
ALLOWED_AXIOMS = frozenset({"Classical.choice", "Quot.sound", "propext"})
BATCH_HEIGHTS = [1, 2, 4, 5, 10, 16]
LEAN_MODULES = ("Format", "Checker", "Interface", "Witness")
EXPECTED_MODULE_COUNTS = {
    "lean/Format.lean": 9,
    "lean/Checker.lean": 11,
    "lean/Interface.lean": 15,
    "lean/Witness.lean": 7,
}
FOUNDATION_THEOREMS = 20
PAPER_THEOREMS = 22
TOTAL_THEOREMS = 42
FORBIDDEN_LEAN_RE = re.compile(
    r"\b(?:sorry|admit|native_decide|unsafe|Mathlib|implemented_by|extern)\b|^\s*axiom\b",
    re.M,
)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class Failed(Exception):
    pass


class Missing(Exception):
    pass


def need(cond: bool, msg: str, exc_cls=Failed) -> None:
    if not cond:
        raise exc_cls(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_hex64(s: object) -> bool:
    return isinstance(s, str) and bool(HEX64_RE.fullmatch(s))


def read_tree(root: Path = ROOT) -> dict[str, bytes]:
    tree: dict[str, bytes] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        need(not p.is_symlink(), f"symlink not allowed in package: {rel}")
        if p.is_file():
            need("__pycache__" not in p.parts and not p.name.endswith(".pyc"), f"bytecode artifact present: {rel}")
            tree[rel] = p.read_bytes()
    return tree


def parse_json_bytes(raw: bytes, label: str):
    def unique_pairs(pairs):
        d = {}
        for k, v in pairs:
            need(k not in d, f"{label}: duplicate JSON key {k!r}")
            d[k] = v
        return d

    def no_nonfinite(tok: str):
        raise Failed(f"{label}: non-finite JSON constant {tok!r}")

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs, parse_constant=no_nonfinite)
    except Failed:
        raise
    except Exception as exc:
        raise Failed(f"{label}: malformed JSON: {exc}") from exc


def load_json(tree: dict[str, bytes], rel: str):
    need(rel in tree, f"missing file: {rel}")
    return parse_json_bytes(tree[rel], rel)


def lean_package_of(tree: dict[str, bytes]) -> dict[str, bytes]:
    return {
        k[len("lean/"):]: v
        for k, v in tree.items()
        if k.startswith("lean/") and not k.startswith("lean/.lake/")
    }


def sums_digest(files: dict[str, bytes]) -> str:
    lines = [f"{sha256_bytes(files[k])}  ./{k}\n" for k in sorted(files)]
    return sha256_bytes("".join(lines).encode("utf-8"))


def ast_sha256_without_docstring(txt: str) -> str:
    mod = ast.parse(txt)
    if (
        mod.body
        and isinstance(mod.body[0], ast.Expr)
        and isinstance(mod.body[0].value, ast.Constant)
        and isinstance(mod.body[0].value.value, str)
    ):
        mod.body = mod.body[1:]
    return sha256_bytes(ast.dump(mod, include_attributes=False).encode("utf-8"))


def strip_lean_comments(src: str) -> str:
    no_blk = re.sub(r"/-.*?-/", "", src, flags=re.S)
    return re.sub(r"--[^\n]*", "", no_blk)


def bfword(x: float) -> int:
    v = struct.unpack("<I", struct.pack("<f", x))[0]
    return (v + 32767 + ((v >> 16) & 1)) >> 16


def bf32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<I", bfword(x) << 16))[0]


def check_manifest(tree: dict[str, bytes]) -> int:
    need("SHA256SUMS" in tree, "missing SHA256SUMS")
    lines = [ln for ln in tree["SHA256SUMS"].decode("utf-8").splitlines() if ln.strip()]
    seen: set[str] = set()
    for ln in lines:
        parts = ln.split(None, 1)
        need(len(parts) == 2 and is_hex64(parts[0]), f"SHA256SUMS: malformed line: {ln[:80]}")
        digest, raw_rel = parts[0], parts[1]
        need(not raw_rel.startswith("/") and ".." not in Path(raw_rel).parts, f"SHA256SUMS: bad path {raw_rel!r}")
        rel = re.sub(r"^\./", "", raw_rel)
        need(rel != "SHA256SUMS", "SHA256SUMS must not hash itself")
        need(rel not in seen, f"SHA256SUMS: duplicate entry {rel}")
        need(rel in tree, f"SHA256SUMS: missing file {rel}")
        need(sha256_bytes(tree[rel]) == digest, f"SHA256SUMS: checksum mismatch for {rel}")
        seen.add(rel)
    actual = set(tree) - {"SHA256SUMS"}
    extra = sorted(actual - seen)
    need(not extra, f"SHA256SUMS: unhashed stray file(s): {', '.join(extra[:5])}")
    return len(seen)


def check_source_edits(tree: dict[str, bytes]) -> dict:
    se = load_json(tree, "source_edits.json")
    need(se.get("edited_lean_files") == [], "source_edits.json: edited_lean_files must be []")
    ref = se.get("reference_archive", {})
    need(ref.get("lean_theorems_in_reference") == 74, "source_edits.json: bad reference theorem total")
    need(ref.get("lean_theorems_retained") == TOTAL_THEOREMS, "source_edits.json: bad retained theorem total")
    need(ref.get("lean_theorems_omitted_unrelated") == 32, "source_edits.json: bad omitted theorem total")

    for section in ("unchanged_lean", "unchanged_results", "unchanged_scripts", "generated_packaging"):
        mapping = se.get(section)
        need(isinstance(mapping, dict) and bool(mapping), f"source_edits.json: missing {section}")
        for rel, want_sha in mapping.items():
            need(rel in tree, f"source_edits.json ({section}): missing {rel}")
            need(sha256_bytes(tree[rel]) == want_sha, f"source_edits.json ({section}): SHA mismatch on {rel}")

    need(len(se["unchanged_lean"]) == 4, "source_edits.json: expected 4 unchanged .lean files")
    need(len(se["unchanged_results"]) == 17, "source_edits.json: expected 17 unchanged result JSONs")
    need(len(se["unchanged_scripts"]) == 14, "source_edits.json: expected 14 unchanged scripts")

    edited = se.get("edited", {})
    need(list(edited.keys()) == ["scripts/glimmer.py"], "source_edits.json: only scripts/glimmer.py may be edited")
    g_rec = edited["scripts/glimmer.py"]
    need("scripts/glimmer.py" in tree, "missing scripts/glimmer.py")
    g_bytes = tree["scripts/glimmer.py"]
    need(sha256_bytes(g_bytes) == g_rec["sha256_now"], "scripts/glimmer.py: sha256_now mismatch")
    g_txt = g_bytes.decode("utf-8")
    need(ast_sha256_without_docstring(g_txt) == g_rec["code_ast_sha256"], "scripts/glimmer.py: code AST mismatch")
    lines = g_rec.get("lines", [])
    need(len(lines) == 1 and lines[0].get("line") == 1, "scripts/glimmer.py: expected single line-1 edit")
    need(g_txt.splitlines()[0] == lines[0]["now"], "scripts/glimmer.py: line-1 content mismatch")
    return se


def check_lean_static_and_receipt(tree: dict[str, bytes]) -> dict:
    need("lean/lean-toolchain" in tree, "missing lean/lean-toolchain")
    tc = tree["lean/lean-toolchain"].decode("utf-8").strip()
    need(tc == "leanprover/lean4:v4.37.0", f"unexpected lean-toolchain: {tc!r}")

    mf = load_json(tree, "lean/lake-manifest.json")
    need(mf.get("packages") == [], f"lean/lake-manifest.json must have packages=[], got {mf.get('packages')!r}")
    need(mf.get("name") == "MoENoninterference", f"unexpected lake-manifest package name: {mf.get('name')!r}")

    need("lean/lakefile.toml" in tree, "missing lean/lakefile.toml")
    lf = tree["lean/lakefile.toml"].decode("utf-8")
    need('name = "MoENoninterference"' in lf, "lakefile.toml: unexpected package name")
    need("[[require]]" not in lf, "lakefile.toml: external [[require]] forbidden")

    declared: list[str] = []
    counts_by_file: dict[str, int] = {}
    lean_files = sorted(k for k in tree if k.startswith("lean/") and k.endswith(".lean"))
    want_lean_files = sorted([*EXPECTED_MODULE_COUNTS.keys(), "lean/Audit.lean"])
    need(lean_files == want_lean_files, f"unexpected .lean file inventory: {lean_files}")

    for rel in lean_files:
        raw = tree[rel].decode("utf-8")
        no_cmt = strip_lean_comments(raw)
        m_bad = FORBIDDEN_LEAN_RE.search(no_cmt)
        if m_bad is not None:
            raise Failed(f"{rel}: forbidden Lean token {m_bad.group(0)!r}")
        if rel == "lean/Audit.lean":
            continue
        ns_stack: list[str] = []
        thms: list[str] = []
        for ln in no_cmt.splitlines():
            s = ln.strip()
            m_ns = re.match(r"^namespace\s+([A-Za-z_][A-Za-z0-9_.']*)", s)
            if m_ns:
                ns_stack.extend(m_ns.group(1).split("."))
                continue
            m_end = re.match(r"^end\s+([A-Za-z_][A-Za-z0-9_.']*)", s)
            if m_end:
                parts = m_end.group(1).split(".")
                if ns_stack[-len(parts):] == parts:
                    del ns_stack[-len(parts):]
                continue
            if re.match(r"^(?:@\[[^\]]*\]\s*)*private\s+(?:theorem|lemma)\b", s):
                continue
            m_th = re.match(
                r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)(?![A-Za-z0-9_.'])",
                s,
            )
            if m_th:
                qname = ".".join([*ns_stack, m_th.group(1)]) if ns_stack else m_th.group(1)
                thms.append(qname)
        counts_by_file[rel] = len(thms)
        need(len(thms) == EXPECTED_MODULE_COUNTS[rel], f"{rel}: expected {EXPECTED_MODULE_COUNTS[rel]} theorems, got {len(thms)}")
        declared.extend(thms)

    need(len(declared) == TOTAL_THEOREMS and len(set(declared)) == TOTAL_THEOREMS, f"bad total theorem count: {len(declared)}")

    audit_no_cmt = strip_lean_comments(tree["lean/Audit.lean"].decode("utf-8"))
    audited = re.findall(r"#print\s+axioms\s+([A-Za-z0-9_.']+)", audit_no_cmt)
    need(len(audited) == len(set(audited)), "lean/Audit.lean: duplicate #print axioms entry")
    need(set(audited) == set(declared), f"lean/Audit.lean parity mismatch: diff={sorted(set(audited) ^ set(declared))[:5]}")

    rec = load_json(tree, RECEIPT)
    need(rec.get("disposition") == "VERIFIED", f"{RECEIPT}: disposition != VERIFIED")
    need(rec.get("verdict") == "PASS", f"{RECEIPT}: verdict != PASS")
    need(rec.get("exit_code") == 0, f"{RECEIPT}: exit_code != 0")
    need(rec.get("complete") is True, f"{RECEIPT}: complete != true")
    need(rec.get("leanchecker_fresh_pass") is True, f"{RECEIPT}: leanchecker_fresh_pass != true")
    need(rec.get("dependencies") == [], f"{RECEIPT}: dependencies must be []")
    need(rec.get("nonstandard_axioms") == [], f"{RECEIPT}: nonstandard_axioms must be []")
    need(rec.get("forbidden_tokens_in_code") == [], f"{RECEIPT}: forbidden_tokens_in_code must be []")
    need(rec.get("total_theorems") == TOTAL_THEOREMS, f"{RECEIPT}: total_theorems != {TOTAL_THEOREMS}")
    need(rec.get("foundation_theorems") == FOUNDATION_THEOREMS, f"{RECEIPT}: foundation_theorems != {FOUNDATION_THEOREMS}")
    need(rec.get("paper_specific_theorems") == PAPER_THEOREMS, f"{RECEIPT}: paper_specific_theorems != {PAPER_THEOREMS}")
    need(rec.get("audited_count") == TOTAL_THEOREMS, f"{RECEIPT}: audited_count != {TOTAL_THEOREMS}")

    pkg = lean_package_of(tree)
    need(rec.get("sources_sha256") == {k: sha256_bytes(v) for k, v in pkg.items()}, f"{RECEIPT}: sources_sha256 mismatch")
    need(rec.get("sources_sha256_of_sums") == sums_digest(pkg), f"{RECEIPT}: sources_sha256_of_sums mismatch")

    ax_map = rec.get("axioms")
    need(isinstance(ax_map, dict) and set(ax_map.keys()) == set(declared), f"{RECEIPT}: axioms map keys mismatch")
    for name, ax_list in ax_map.items():
        need(isinstance(ax_list, list) and set(ax_list) <= ALLOWED_AXIOMS, f"{RECEIPT}: nonstandard axiom in {name}: {ax_list}")

    need("replay_of_these_files" not in rec, f"{RECEIPT}: stale replay_of_these_files placeholder must be absent")
    dual = rec.get("settled_dual_isa_reference_runs")
    need(isinstance(dual, dict) and dual.get("status") == "complete", f"{RECEIPT}: settled_dual_isa_reference_runs must have status='complete'")
    need(dual.get("edited_lean_files") == [], f"{RECEIPT}: settled_dual_isa_reference_runs.edited_lean_files must be []")
    runs = dual.get("runs", [])
    need(len(runs) == 2 and {r.get("isa") for r in runs} == {"x86_64", "aarch64"}, f"{RECEIPT}: need x86_64 and aarch64 settled_dual_isa_reference_runs")
    need(all(r.get("verdict") == "PASS" and r.get("complete") is True for r in runs), f"{RECEIPT}: incomplete dual-ISA reference run")
    digests = {dual.get("cross_isa_digest"), *(r.get("cross_isa_digest") for r in runs)}
    need(
        digests == {"9e59b24f61ccd493872fed4b796703b38b2eff77af46ec81638a1046eadd448e"},
        f"{RECEIPT}: reference dual-ISA cross_isa_digest mismatch: {digests}",
    )

    trim = rec.get("trimmed_public_package_x86_64_run")
    need(isinstance(trim, dict) and trim.get("status") == "complete_x86_64_only", f"{RECEIPT}: trimmed_public_package_x86_64_run must have status='complete_x86_64_only'")
    need(
        trim.get("isa") == "x86_64"
        and trim.get("verdict") == "PASS"
        and trim.get("exit_code") == 0
        and trim.get("theorems_audited") == TOTAL_THEOREMS
        and trim.get("false_theorem_refused") is True
        and trim.get("damaged_olean_refused") is True
        and trim.get("twins_accepted") == "18/18"
        and trim.get("changes_refused") == "18/18"
        and trim.get("sources_sha256_of_sums") == sums_digest(pkg)
        and trim.get("lean_mutants_sha256") == sha256_bytes(tree["lean_mutants.json"])
        and trim.get("expected_output_sha256") == sha256_bytes(tree["expected_output.json"])
        and trim.get("digest") == "bd1be254e427784b06d316e34642b735053f0e9a796bf27ff84d8733e91a6560",
        f"{RECEIPT}: trimmed_public_package_x86_64_run validation failed",
    )

    muts = load_json(tree, "lean_mutants.json")
    mlist = muts.get("mutants", [])
    need(isinstance(mlist, list) and len(mlist) >= 12, "lean_mutants.json: expected >= 12 paired mutants")
    seen_ids: set[str] = set()
    for m in mlist:
        mid = m.get("id")
        need(isinstance(mid, str) and mid not in seen_ids, f"lean_mutants.json: bad/duplicate id {mid!r}")
        seen_ids.add(mid)
        need("<?>" in m.get("text", ""), f"lean_mutants.json: {mid} missing <?> placeholder")
        need(m.get("accepted_with") != m.get("refused_with"), f"lean_mutants.json: {mid} accepted_with == refused_with")
        need(bool(m.get("message")), f"lean_mutants.json: {mid} missing expected diagnostic message")

    return {
        "total_theorems": TOTAL_THEOREMS,
        "foundation_theorems": FOUNDATION_THEOREMS,
        "paper_specific_theorems": PAPER_THEOREMS,
        "lean_mutants": len(mlist),
        "sources_sha256_of_sums": sums_digest(pkg),
    }


def exbound_shifted(x: F) -> tuple[F, F]:
    need(0 <= x < 50, f"shifted Maclaurin domain error: {x}")
    v = t = F(1)
    for i in range(1, 101):
        t = t * x / i
        v += t
    return v, v + t * x / 101 / (1 - x / 102)


def maclaurin_poly(x: F, deg: int) -> F:
    v = t = F(1)
    for j in range(1, deg + 1):
        t = t * x / j
        v += t
    return v


def rational_softmax_enclosures(d: dict) -> list[int]:
    """Compute TWO independent exact rational enclosures of slot-6 selected share r."""
    z = [F(d["logits"][i]) for i in d["ids"]]
    slot = d["slot"]
    mid = F(329, 4096)
    nxt = mid + F(1, 2**27)

    # Method 1: degree-100 shifted Maclaurin with geometric tail
    zmin = min(z)
    a = [exbound_shifted(w - zmin) for w in z]
    lo1 = a[slot][0] / sum(x[1] for x in a)
    hi1 = a[slot][1] / sum(x[0] for x in a)
    need(hi1 - lo1 < F(1, 10**36), "Method 1 bracket too wide")

    # Method 2: degree-80/81 signed-Lagrange Taylor around z[slot] (using e < 3)
    diffs = [w - z[slot] for w in z]
    need(max(abs(x) for x in diffs) < 8, "Method 2 shift >= 8")
    f82 = math.factorial(82)
    denom_hi = sum(
        maclaurin_poly(x, 80) if x < 0 else maclaurin_poly(x, 81) + F(3**8, f82) * (x**82)
        for x in diffs
    )
    denom_lo = sum(maclaurin_poly(x, 81) for x in diffs)
    lo2 = F(1, 1) / denom_hi
    hi2 = F(1, 1) / denom_lo
    need(hi2 - lo2 < F(1, 10**36), "Method 2 bracket too wide")

    b1 = [math.floor(lo1 * (1 << 60)), math.ceil(hi1 * (1 << 60))]
    b2 = [math.floor(lo2 * (1 << 60)), math.ceil(hi2 * (1 << 60))]
    need(b1 == b2 == [92605272861375779, 92605272861375780], f"bracket mismatch: {b1} vs {b2}")
    need(mid < lo1 < hi1 < nxt and mid < lo2 < hi2 < nxt, "exact share not strictly in (M, M + 2^-27)")
    need(329 * (1 << 48) == 92605267337805824 < b1[0], "midpoint ordering failed")
    return b1


def verify_route_record(d: dict) -> None:
    need(d.get("prefix") == [1344, 1345, 1346, 1347], "discovery: wrong prefix")
    need(d.get("row") == 0 and d.get("pos") == 1 and d.get("slot") == 6, "discovery: wrong coordinates")
    need(d.get("ids") == [63, 199, 94, 59, 46, 79, 138, 77], "discovery: wrong selected IDs")
    need(len(d.get("logits", [])) == 256 and len(d.get("after", [])) == 256, "discovery: expected 256 scores")
    need(d["logits"][1:] == d["after"][1:], "discovery: non-zero coordinates changed")
    need(d["logits"][0] == -4.8125 and d["after"][0] == -9.625, "discovery: wrong row-0 score change")
    need(d["logits"][138] == -4.59375, "discovery: wrong slot-6 raw score")
    for key in ("logits", "after"):
        y = d[key]
        need(all(bf32(v) == v for v in y), f"discovery: {key} not exact BF16")
        s = sorted(y, reverse=True)
        need([y[j] for j in d["ids"]] == s[:8], f"discovery: {key} top-8 mismatch")
        need(s[7] == -4.625 and s[8] == -4.65625 and s[7] > s[8], f"discovery: {key} rank-8/9 separation failed")
        need(y[0] < y[d["ids"][-1]], f"discovery: {key}[0] is not strictly below rank-8")
    need(d["values"][0][6] == 164 / 2048 and d["values"][1][6] == 165 / 2048, "discovery: wrong slot-6 BF16 values")
    need(d.get("n") == 1 and d.get("scanned") == 1536, "discovery: wrong n or scanned count")
    need(d.get("meta", {}).get("norm") is True, "discovery: meta.norm must be True")


def verify_network_record(z: dict, case: str, base_clean: list, discovery_prefix: list[int]) -> dict:
    b = z["inputs"]
    layers = z["layers"]
    ls = z["logits"]
    need(z["meta"]["norm"] is True and "GB10" in z["meta"]["device"], f"{case}: unexpected meta")
    need(len(layers) == 40 and len(ls) == len(b), f"{case}: expected 40 layers and matching logits")
    if case == "clean":
        need(b == [[base_clean[i % 8][:3] for i in range(k)] for k in BATCH_HEIGHTS], "clean: wrong batch inputs")
    elif case == "shield":
        need(b == [[discovery_prefix] * k for k in BATCH_HEIGHTS], "shield: wrong batch inputs")
    elif case == "hot":
        need(b == [[[218, 219, 65824]]], "hot: wrong trigger input")
    elif case == "drift":
        need(b == [[discovery_prefix]], "drift: wrong witness input")

    total_slots = 0
    for i, layer in enumerate(layers):
        need(len(layer) == len(b), f"{case}: layer {i} batch mismatch")
        for j, u in enumerate(layer):
            expected_slots = 8 * len(b[j]) * len(b[j][0])
            need(u["slots"] == expected_slots and len(u["sha"]) == 2 and all(is_hex64(h) for h in u["sha"]), f"{case}: bad layer {i}/{j}")
            total_slots += expected_slots
            need((u["words"] == 0) == (u["sha"][0] == u["sha"][1]), f"{case}: sha/words inconsistency at layer {i}/{j}")
            if case in ("clean", "shield"):
                need(u["words"] == 0 and u["ids"] == 0 and u["wt"] == 0, f"{case}: nonzero drift at layer {i}/{j}")
                need(u["hits"] == ([0, 0] if i == 1 else []), f"{case}: unexpected hits at layer {i}/{j}")
                if case == "clean" and i == 39:
                    need(type(u["ban"]) is int and 0 <= u["ban"] < 256, f"clean: invalid ban at layer 39/{j}")
            elif case == "hot" and i == 1:
                need(u["hits"] == [1, 1] and u["words"] > 0, "hot: expected [1,1] hits and nonzero words at layer 1")

    total_logits = 0
    total_changed = 0
    for x, lg in zip(b, ls):
        need(lg["shape"] == [len(x), len(x[0]), 248320], f"{case}: unexpected logits shape")
        total_logits += math.prod(lg["shape"])
        need(len(lg["lhs"]) == len(lg["rhs"]) == len(lg["changed"]) == len(lg["peak"]) == len(x), f"{case}: logits len mismatch")
        for u, v, y, pk in zip(lg["lhs"], lg["rhs"], lg["changed"], lg["peak"]):
            need(is_hex64(u) and is_hex64(v) and len(y) == len(x[0]), f"{case}: malformed logits row")
            need(all(type(c) is int and 0 <= c <= 248320 for c in y), f"{case}: out-of-range changed count")
            s = sum(y)
            total_changed += s
            need((u == v) == (s == 0), f"{case}: digest vs changed mismatch")
            if case in ("clean", "shield"):
                need(u == v and pk == 0, f"{case}: expected zero diff")
            elif case in ("hot", "drift"):
                need(u != v and pk > 0, f"{case}: expected positive diff")
    return {
        "sequences": sum(len(x) for x in b),
        "positions": sum(len(x) * len(x[0]) for x in b),
        "slots": total_slots,
        "logits": total_logits,
        "changed": total_changed,
    }


def verify_determinant(rec: dict, label: str) -> int:
    p = rec["pivots"]
    sw = rec["swaps"]
    need(len(p) == 6656, f"{label}: expected 6656 pivots, got {len(p)}")
    need(len({i for i, _ in sw}) == len(sw), f"{label}: duplicate swap row")
    need(all(type(i) is int and type(j) is int and 0 <= i < j < 6656 for i, j in sw), f"{label}: invalid swap indices")
    need(all(type(x) is int and 0 < x < 251 for x in p), f"{label}: invalid mod-251 pivot")
    need(is_hex64(rec["matrix"]), f"{label}: invalid matrix sha256")
    d = (-1) ** len(sw)
    for x in p:
        d = (d * x) % 251
    need(d == rec["det"] and d != 0, f"{label}: determinant mismatch ({d} vs {rec['det']})")
    return d


def verify_addresses_lcm(inputs: dict, address: dict) -> dict:
    """Exact 4-address LCM certification across all 248,320^3 raw token triples."""
    n = 248320
    m, b, c = inputs["multipliers"]
    p = inputs["moduli"]
    need(n * max(m, b, c) < 2**63, "inputs: multiplier product exceeds 2^63")
    need(math.lcm(*p[:3]) > 2**63 and math.lcm(*p[8:11]) > 2**63, "inputs: LCM bound failed")
    need(all(t % 2 == 1 for t in (m, b, c)), "inputs: multipliers must be odd")
    p8, p9 = p[8], p[9]
    xm_set = frozenset(range(0, n * m, m))
    by_list = list(range(0, n * b, b))
    cz_list = list(range(0, n * c, c))
    idx = range(n)
    want_rows = address.get("rows", [])
    need(len(want_rows) == 32, "address.json: expected 32 rows")
    extra = 0
    for j in range(32):
        x0 = 65824 + j
        word = (x0 * m) ^ (219 * b)
        hit_ys = list(itertools.compress(idx, map(xm_set.__contains__, map(word.__xor__, by_list))))
        hits = [[y, (word ^ by_list[y]) // m] for y in hit_ys]
        need(hits == [[219, x0]], f"address LCM row {j}: bigram not unique: {hits}")
        g = word ^ (218 * c)
        gp8 = g % p8
        gp9 = g % p9
        possible = [z for z, cz in enumerate(cz_list) if (cz ^ word) % p8 == gp8]
        last = [z for z in possible if ((z * c) ^ word) % p9 == gp9]
        need(last == [218], f"address LCM row {j}: trigram not unique: {last}")
        need(inputs["codes"][j] == inputs["offsets"][8] + gp8, f"address LCM row {j}: wire code mismatch")
        row = {"id": j, "mix": word, "prev": hits, "head8": possible, "both": last}
        need(row == want_rows[j], f"address.json row {j} mismatch")
        if len(possible) > 1:
            extra += 1
    need(address.get("triples") == n**3, "address.json: triples mismatch")
    need(address.get("bigram") == math.lcm(*p[:3]), "address.json: bigram LCM mismatch")
    need(address.get("extra") == extra == 0, f"address.json: extra mismatch ({address.get('extra')} vs {extra})")
    return {"triples": n**3, "rows_certified": 32, "extra_head8_collisions": extra}


def check_receipts_and_controls(tree: dict[str, bytes]) -> dict:
    disc = load_json(tree, "results/discovery.json")
    verify_route_record(disc)
    bracket = rational_softmax_enclosures(disc)

    # Exact rational BF16 RNE casts at M and M + 2^-27
    mid = F(329, 4096)
    need(round(mid * 2048) == 164 and bfword(float(mid)) == 15780, "exact RNE cast at M failed")
    need(round((mid + F(1, 2**27)) * 2048) == 165 and bfword(float(mid + F(1, 2**27))) == 15781, "exact RNE cast at M+2^-27 failed")

    # trace.json
    tr = load_json(tree, "results/trace.json")
    runs = tr["runs"]
    need(len(runs) == 6, "trace.json: expected 6 batch heights")
    need([r["b"] for r in runs] == BATCH_HEIGHTS, "trace.json: wrong batch heights")
    need([r["delta"] for r in runs] == [1, 2, 4, 0, 0, 0], "trace.json: native delta mismatch")
    need([r["early"] for r in runs] == [15, 30, 60, 80, 250, 400], "trace.json: early-cast mismatch")
    need([r["protected"] for r in runs] == [0, 0, 0, 0, 0, 0], "trace.json: restored mismatch")
    need(all(r["kept"] is True and r["base_hits"] == 0 and r["edit_hits"] == 0 for r in runs), "trace.json: kept/hits mismatch")
    r0 = runs[0]
    need(F(r0["old"]["normalized"][6]) == mid and r0["old"]["bits"][6] == 15780, "trace.json: B=1 old slot-6 mismatch")
    need(F(r0["new"]["normalized"][6]) == mid + F(1, 2**27) and r0["new"]["bits"][6] == 15781, "trace.json: B=1 new slot-6 mismatch")
    need([k for k, (x, y) in enumerate(zip(r0["old"]["bits"], r0["new"]["bits"])) if x != y] == [6], "trace.json: expected only slot 6 to flip")
    for b_h, r in zip(BATCH_HEIGHTS, runs):
        need(r["old"]["top8only"] == r["new"]["top8only"], f"trace.json B={b_h}: top8only mismatch")
        for idx_side, key in enumerate(("old", "new")):
            side = r[key]
            need([bfword(u) for u in side["normalized"]] == side["bits"], f"trace.json B={b_h} {key}: bfword mismatch")
            need(abs(sum(side["prob"]) - side["total"]) < 2**-21, f"trace.json B={b_h} {key}: prob sum drift")
            for u, v in zip(side["prob"], side["normalized"]):
                need(abs(u / side["total"] - v) < 2**-22, f"trace.json B={b_h} {key}: normalized ratio drift")
            if b_h == 1:
                need(side["index"] == disc["ids"] and side["raw"] == disc["logits" if idx_side == 0 else "after"], "trace B=1 raw mismatch")
                need([bfword(y) for y in disc["values"][idx_side]] == side["bits"], "trace B=1 values/bits mismatch")

    # inputs, dispatch, request, shards
    inp = load_json(tree, "results/inputs.json")
    need(inp["collision"] == [7, 2, 76752] and inp["alias"] == 1, "inputs.json: single-head alias mismatch")
    disp = load_json(tree, "results/dispatch.json")
    need(disp["op"] == [list(range(i * 8, i * 8 + 8)) for i in range(32)], "dispatch.json: op table mismatch")
    need(disp["weights"] == [[0.125] * 8] * 32 and disp["alias"] == disp["op"][1], "dispatch.json: weights/alias mismatch")
    req = load_json(tree, "results/request.json")
    need(len(req["rows"]) == 3559 and req["rows"] == sorted(set(req["rows"])), "request.json: row list invalid")
    shards = load_json(tree, "results/shards.json")
    need(len(shards) == 8 and all(is_hex64(v) for v in shards.values()), "shards.json: invalid shard hashes")

    # drift, clean, hot, shield
    base_clean = inp["clean"]["x"]
    drift = load_json(tree, "results/drift.json")
    drift_stats = verify_network_record(drift, "drift", base_clean, disc["prefix"])
    need(drift["layers"][0][0]["ids"] == 0 and drift["layers"][0][0]["wt"] == 1 and drift["layers"][0][0]["words"] == 120, "drift: layer 0 mismatch")
    need(drift["layers"][39][0]["ids"] == 13 and drift["layers"][39][0]["wt"] == 22 and drift["layers"][39][0]["words"] == 24259, "drift: layer 39 mismatch")
    need(drift["logits"][0]["changed"] == [[0, 243986, 246342, 244952]], "drift: changed-by-pos mismatch")
    need(drift_stats["changed"] == 735280 and drift_stats["logits"] == 993280, "drift: total changed mismatch")
    need(drift["logits"][0]["peak"] == [1.8984375] and drift["logits"][0]["greedy"] == 0, "drift: peak/greedy mismatch")
    layer_words = [drift["layers"][h][0]["words"] for h in range(40)]
    drops = [h for h in range(39) if layer_words[h + 1] < layer_words[h]]
    need(max(layer_words) == 24267 and layer_words.index(24267) == 30 and len(drops) == 10, "drift: non-monotone profile mismatch")

    clean = load_json(tree, "results/clean.json")
    clean_stats = verify_network_record(clean, "clean", base_clean, disc["prefix"])
    need(clean_stats == {"sequences": 38, "positions": 114, "slots": 36480, "logits": 28308480, "changed": 0}, f"clean stats mismatch: {clean_stats}")

    hot = load_json(tree, "results/hot.json")
    hot_stats = verify_network_record(hot, "hot", base_clean, disc["prefix"])
    need(hot["logits"][0]["changed"] == [[0, 0, 241125]] and hot["logits"][0]["peak"] == [0.5869140625] and hot["logits"][0]["greedy"] == 0, "hot: mismatch")
    need(hot_stats["changed"] == 241125 and hot_stats["logits"] == 744960, "hot: totals mismatch")

    shield = load_json(tree, "results/shield.json")
    shield_stats = verify_network_record(shield, "shield", base_clean, disc["prefix"])
    need(shield_stats == {"sequences": 38, "positions": 152, "slots": 48640, "logits": 37744640, "changed": 0}, f"shield stats mismatch: {shield_stats}")

    # Dense Muse-Glimmer receipts: span, normalized, silence, features, null_edit, glimmer
    span = load_json(tree, "results/span.json")
    need(span["sha"] == "701c8a5589af114b01a430cfc47d290a4d06b0a90427db566b431a96e5f5b9af", "span.json: checkpoint sha mismatch")
    need(span["post_zeros"] == [0] * 104 and span["output_gain_min"] == 14243, "span.json: gain checks failed")
    norm = load_json(tree, "results/normalized.json")
    dets = [verify_determinant(rec, f"det[{idx}]") for idx, rec in enumerate(span["witness"] + norm)]
    need(dets == [8, 236, 144, 141, 12, 79, 22], f"mod-251 determinants mismatch: {dets}")

    silence = load_json(tree, "results/silence.json")
    need(len(silence) == 52, "silence.json: expected 52 blocks")
    for j, r in enumerate(silence):
        need(
            r["block"] == j
            and r["total"] == 80 * r["d"]
            and r["min_active"] == 80
            and all(r[k] == 0 for k in ("dead", "lost", "bf_zero", "fp_zero", "tiny")),
            f"silence.json: block {j} invalid",
        )
    need(sum(r["total"] for r in silence) == 83066880, "silence.json: total != 83,066,880")

    feats = load_json(tree, "results/features.json")
    need(len(feats) == 52, "features.json: expected 52 blocks")
    zeros_by_block: dict[str, list[int]] = {}
    for j, r in enumerate(feats):
        need(r["block"] == j and 1 <= r["groups"] <= 16 and len(r["views"]) == 2, f"features.json: block {j} invalid")
        for vw in r["views"]:
            need(
                vw["n"] == vw["unique"] == vw["gate"] == vw["up"] == 19968
                and is_hex64(vw["digest"])
                and is_hex64(vw["up_digest"]),
                f"features.json: block {j} view invalid",
            )
        if r["zeros"]:
            zeros_by_block[str(j)] = r["zeros"]
    want_zeros = {
        "2": [376, 1299, 2215, 2240, 4989],
        "3": [376, 1246],
        "5": [1299, 4045],
        "6": [2240],
        "10": [2935, 4041],
        "12": [3880],
        "13": [4041],
    }
    need(zeros_by_block == want_zeros, f"features.json: erased 1+w axes mismatch: {zeros_by_block}")
    erased_axes = sum(len(v) for v in zeros_by_block.values())
    invisible_coeffs = erased_axes * 19968 * 2
    need(erased_axes == 14 and invisible_coeffs == 559104, "erased axis count mismatch")

    ne = load_json(tree, "results/null_edit.json")
    need(
        ne["k"] == "blk.2.ffn_gate"
        and ne["row"] == 0
        and ne["col"] == 376
        and ne["addr"] == 2126995644
        and ne["gain"] == 0xBF80
        and ne["before"] == 91
        and ne["after"] == 90
        and (ne["before"] ^ ne["after"]) == 1
        and ne["scale"] == 101
        and ne["nonzero"] == [0, 0]
        and ne["matches"] is True
        and ne["traces"] == 52,
        "null_edit.json: witness fields mismatch",
    )
    sc = ne["scale"]
    u_sc = sc if sc < 8 else (8 + sc % 8) << (sc // 8 - 1)
    for idx_d, key in enumerate(("before", "after")):
        nib = ne[key] & 15
        mag = [0, 1, 2, 3, 4, 6, 8, 12][nib % 8] * (-1 if nib >= 8 else 1)
        need(bf32(mag * u_sc * ne["multiplier"] / 1024) == ne["decoded"][idx_d], f"null_edit.json: decoded[{idx_d}] mismatch")
    need(ne["decoded"] == [-0.0033721923828125, -0.0022430419921875] and ne["decoded"][0] * ne["decoded"][1] > 0, "null_edit.json: sign/value mismatch")

    gl = load_json(tree, "results/glimmer.json")
    need(gl["shape"] == [9, 10, 202048], "glimmer.json: unexpected shape")
    need(all(86067 not in row for row in gl["ids"][:8]) and 86067 in gl["ids"][8], "glimmer.json: token 86067 placement invalid")
    for view_k, want_ch8, want_max8 in (("bf", 1994084, 12.7265625), ("fp", 5214175, 12.730239868164062)):
        z = gl[view_k]
        need(z["changes"][:8] == [0] * 8 and z["changes"][8] == want_ch8, f"glimmer.json: {view_k} byte changes mismatch")
        need(z["maximum"][:8] == [0.0] * 8 and z["maximum"][8] == want_max8, f"glimmer.json: {view_k} maximum mismatch")
        need(z["base"][:8] == z["edit"][:8] and z["base"][8] != z["edit"][8], f"glimmer.json: {view_k} digest mismatch")

    # 296 paper-specific routing & trajectory fail-closed negative controls
    neg_route = 0
    for i in range(256):
        old_val = disc["after"][i]
        disc["after"][i] = old_val + 1
        try:
            verify_route_record(disc)
        except Failed:
            neg_route += 1
        else:
            raise Failed(f"negative control failed: admitted router corruption at coordinate {i}")
        finally:
            disc["after"][i] = old_val
    neg_traj = 0
    for i in range(40):
        cell = clean["layers"][i][i % 6]
        old_wt = cell["wt"]
        cell["wt"] = 1
        try:
            verify_network_record(clean, "clean", base_clean, disc["prefix"])
        except Failed:
            neg_traj += 1
        else:
            raise Failed(f"negative control failed: admitted layer-{i} weight drift")
        finally:
            cell["wt"] = old_wt
    need(neg_route == 256 and neg_traj == 40, "unexpected negative control tally")

    summary = {
        "verdict": "PASS",
        "bracket_times_2_pow_60": bracket,
        "midpoint_times_2_pow_60": 329 * (1 << 48),
        "bf16_midpoint_words": [15780, 15781],
        "drift_changed_by_position": [0, 243986, 246342, 244952],
        "drift_changed_words_total": 735280,
        "drift_total_logits": 993280,
        "drift_peak": 1.8984375,
        "drift_greedy_flips": 0,
        "drift_layer_endpoints": [120, 24259],
        "drift_layer_peak": {"layer": 30, "words": 24267},
        "drift_downward_steps": len(drops),
        "batch_heights": BATCH_HEIGHTS,
        "batch_native_delta": [1, 2, 4, 0, 0, 0],
        "batch_early_delta": [15, 30, 60, 80, 250, 400],
        "batch_restored_delta": [0, 0, 0, 0, 0, 0],
        "clean_logits_zero_diff": 28308480,
        "hot_changed_words": 241125,
        "shield_logits_zero_diff": 37744640,
        "mod251_determinants": dets,
        "swiglu_nonzero_calibration_values": 83066880,
        "erased_1_plus_w_axes": erased_axes,
        "invisible_real_coefficients": invisible_coeffs,
        "erased_axes_by_block": zeros_by_block,
        "null_edit_byte_addr": 2126995644,
        "null_edit_bytes": [91, 90],
        "glimmer_clean_logits_per_view": 8 * 10 * 202048,
        "glimmer_row9_bf16_bytes_changed": 1994084,
        "glimmer_row9_fp32_bytes_changed": 5214175,
        "python_negative_controls": {"router_scores": neg_route, "layer_trajectories": neg_traj, "total": neg_route + neg_traj},
        "address_lcm_triples": 248320**3,
        "address_lcm_rows_certified": 32,
        "address_lcm_extra_head8_collisions": 0,
    }

    expected = load_json(tree, "expected_output.json")
    need(expected == summary, "expected_output.json does not match recomputed summary")

    addr = load_json(tree, "results/address.json")
    verify_addresses_lcm(inp, addr)

    return summary


def check_tree(tree: dict[str, bytes]) -> dict:
    manifest_files = check_manifest(tree)
    check_source_edits(tree)
    lean_info = check_lean_static_and_receipt(tree)
    summary = check_receipts_and_controls(tree)
    return {"manifest_files": manifest_files, **lean_info, **summary}


def _reseal_sums(t: dict[str, bytes]) -> dict[str, bytes]:
    lines = [f"{sha256_bytes(t[k])}  {k}\n" for k in sorted(t) if k != "SHA256SUMS"]
    t["SHA256SUMS"] = "".join(lines).encode("utf-8")
    return t


def _reseal_all(t: dict[str, bytes], *, sync_edits: bool = True, sync_receipt: bool = True) -> dict[str, bytes]:
    if sync_edits:
        se = parse_json_bytes(t["source_edits.json"], "source_edits.json")
        for sec in ("unchanged_lean", "unchanged_results", "unchanged_scripts", "generated_packaging"):
            for k in list(se[sec]):
                if k in t:
                    se[sec][k] = sha256_bytes(t[k])
        t["source_edits.json"] = (json.dumps(se, indent=1) + "\n").encode("utf-8")
    if sync_receipt:
        rec = parse_json_bytes(t[RECEIPT], RECEIPT)
        pkg = lean_package_of(t)
        rec["sources_sha256"] = {k: sha256_bytes(v) for k, v in pkg.items()}
        rec["sources_sha256_of_sums"] = sums_digest(pkg)
        trim = rec.get("trimmed_public_package_x86_64_run")
        if isinstance(trim, dict):
            trim["sources_sha256_of_sums"] = rec["sources_sha256_of_sums"]
            if "lean_mutants.json" in t:
                trim["lean_mutants_sha256"] = sha256_bytes(t["lean_mutants.json"])
            if "expected_output.json" in t:
                trim["expected_output_sha256"] = sha256_bytes(t["expected_output.json"])
        t[RECEIPT] = (json.dumps(rec, indent=1) + "\n").encode("utf-8")
    return _reseal_sums(t)


def _mut_json(t: dict[str, bytes], rel: str, fn, *, reseal: bool = True) -> dict[str, bytes]:
    obj = parse_json_bytes(t[rel], rel)
    fn(obj)
    t[rel] = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")
    return _reseal_all(t) if reseal else t


def build_damaged_controls(base: dict[str, bytes]) -> list[tuple[str, str, dict[str, bytes], str]]:
    cases: list[tuple[str, str, dict[str, bytes], str]] = []

    def add(cid: str, desc: str, mut_tree: dict[str, bytes], want_sub: str) -> None:
        cases.append((cid, desc, mut_tree, want_sub))

    # D01: stray unhashed file
    t = dict(base)
    t["stray.txt"] = b"unlisted\n"
    add("D01", "unhashed stray file", t, "unhashed stray")

    # D02: SHA256SUMS lists missing file
    t = dict(base)
    t["SHA256SUMS"] += b"0" * 64 + b"  nonexistent.json\n"
    add("D02", "missing file in SHA256SUMS", t, "missing file")

    # D03: raw byte corruption without re-hashing
    t = dict(base)
    t["results/discovery.json"] = t["results/discovery.json"] + b" "
    add("D03", "un-rehashed byte mutation in results/discovery.json", t, "checksum mismatch")

    # D04: edit Witness.lean without updating source_edits.json
    t = dict(base)
    t["lean/Witness.lean"] += b"\n-- tamper\n"
    add("D04", "Witness.lean edited against source_edits.json", _reseal_sums(t), "unchanged_lean")

    # D05: mutate code AST of scripts/glimmer.py (updating sha256_now only)
    t = dict(base)
    t["scripts/glimmer.py"] = t["scripts/glimmer.py"].replace(b"t.set_num_threads(3)", b"t.set_num_threads(4)")
    se = parse_json_bytes(t["source_edits.json"], "source_edits.json")
    se["edited"]["scripts/glimmer.py"]["sha256_now"] = sha256_bytes(t["scripts/glimmer.py"])
    t["source_edits.json"] = (json.dumps(se, indent=1) + "\n").encode("utf-8")
    add("D05", "scripts/glimmer.py code AST tampered", _reseal_sums(t), "code AST mismatch")

    # D06: inject sorry into Audit.lean
    t = dict(base)
    t["lean/Audit.lean"] += b"\ntheorem fake : True := by sorry\n"
    add("D06", "forbidden sorry injected into Audit.lean", _reseal_all(t), "forbidden Lean token")

    # D07: drop #print axioms GB10.flip from Audit.lean
    t = dict(base)
    t["lean/Audit.lean"] = t["lean/Audit.lean"].replace(b"#print axioms GB10.flip\n", b"")
    add("D07", "Audit.lean omits GB10.flip", _reseal_all(t), "parity mismatch")

    # D08: duplicate #print axioms in Audit.lean
    t = dict(base)
    t["lean/Audit.lean"] += b"#print axioms S5.radial\n"
    add("D08", "Audit.lean duplicate #print axioms", _reseal_all(t), "duplicate #print axioms")

    # D09: add external dependency to lake-manifest.json
    t = _mut_json(dict(base), "lean/lake-manifest.json", lambda o: o["packages"].append({"name": "mathlib"}))
    add("D09", "external dependency in lake-manifest.json", t, "packages=[]")

    # D10: alter lean-toolchain pin
    t = dict(base)
    t["lean/lean-toolchain"] = b"leanprover/lean4:v4.36.0\n"
    add("D10", "wrong lean-toolchain version", _reseal_all(t), "unexpected lean-toolchain")

    # D11: nonstandard axiom in lean_verification_receipt.json
    t = _mut_json(dict(base), RECEIPT, lambda o: o["axioms"]["S5.radial"].append("myCustomAxiom"))
    add("D11", "nonstandard axiom in receipt", t, "nonstandard axiom")

    # D12: leanchecker_fresh_pass = false
    t = _mut_json(dict(base), RECEIPT, lambda o: o.__setitem__("leanchecker_fresh_pass", False))
    add("D12", "leanchecker_fresh_pass=false in receipt", t, "leanchecker_fresh_pass")

    # D13: dual-ISA digest mismatch in receipt
    t = _mut_json(dict(base), RECEIPT, lambda o: o["settled_dual_isa_reference_runs"]["runs"][1].__setitem__("cross_isa_digest", "0" * 64))
    add("D13", "reference dual-ISA digest mismatch", t, "cross_isa_digest mismatch")

    # D14: degenerate mutant in lean_mutants.json
    t = _mut_json(dict(base), "lean_mutants.json", lambda o: o["mutants"][0].__setitem__("refused_with", o["mutants"][0]["accepted_with"]))
    add("D14", "degenerate mutant accepted_with == refused_with", t, "accepted_with == refused_with")

    # D15: tamper discovery.json logits[0]
    t = _mut_json(dict(base), "results/discovery.json", lambda o: o["logits"].__setitem__(0, -4.5))
    add("D15", "discovery.json row-0 logit tampered", t, "row-0 score change")

    # D16: tamper discovery.json slot-6 observed BF16 flip
    t = _mut_json(dict(base), "results/discovery.json", lambda o: o["values"][1].__setitem__(6, 164 / 2048))
    add("D16", "discovery.json slot-6 flip erased", t, "slot-6 BF16 values")

    # D17: tamper trace.json B=1 new normalized slot-6
    t = _mut_json(dict(base), "results/trace.json", lambda o: o["runs"][0]["new"]["normalized"].__setitem__(6, 329 / 4096))
    add("D17", "trace.json B=1 new normalized tampered", t, "B=1 new slot-6")

    # D18: tamper trace.json B=16 early count
    t = _mut_json(dict(base), "results/trace.json", lambda o: o["runs"][5].__setitem__("early", 401))
    add("D18", "trace.json B=16 early count tampered", t, "early-cast mismatch")

    # D19: tamper drift.json changed words
    t = _mut_json(dict(base), "results/drift.json", lambda o: o["logits"][0]["changed"][0].__setitem__(1, 243987))
    add("D19", "drift.json changed-word count tampered", t, "changed-by-pos mismatch")

    # D20: tamper clean.json layer 17 weight drift
    t = _mut_json(dict(base), "results/clean.json", lambda o: o["layers"][17][0].__setitem__("wt", 1))
    add("D20", "clean.json layer-17 weight drift injected", t, "nonzero drift")

    # D21: tamper shield.json changed count
    t = _mut_json(dict(base), "results/shield.json", lambda o: o["logits"][0]["changed"][0].__setitem__(0, 1))
    add("D21", "shield.json nonzero logit change injected", t, "digest vs changed")

    # D22: tamper hot.json layer-1 hits
    t = _mut_json(dict(base), "results/hot.json", lambda o: o["layers"][1][0].__setitem__("hits", [0, 0]))
    add("D22", "hot.json layer-1 hits zeroed", t, "expected [1,1] hits")

    # D23: tamper span.json mod-251 pivot
    t = _mut_json(dict(base), "results/span.json", lambda o: o["witness"][0]["pivots"].__setitem__(0, (o["witness"][0]["pivots"][0] % 250) + 1))
    add("D23", "span.json mod-251 pivot tampered", t, "determinant mismatch")

    # D24: tamper features.json drop killed axis 376
    t = _mut_json(dict(base), "results/features.json", lambda o: o[2]["zeros"].remove(376))
    add("D24", "features.json drops erased 1+w axis 376", t, "erased 1+w axes mismatch")

    # D25: tamper null_edit.json after byte
    t = _mut_json(dict(base), "results/null_edit.json", lambda o: o.__setitem__("after", 89))
    add("D25", "null_edit.json after byte tampered", t, "witness fields mismatch")

    # D26: tamper glimmer.json clean row 3 byte count
    t = _mut_json(dict(base), "results/glimmer.json", lambda o: o["bf"]["changes"].__setitem__(3, 1))
    add("D26", "glimmer.json clean row 3 diff injected", t, "bf byte changes mismatch")

    # D27: tamper address.json row 0 mix word (exercising real LCM verifier!)
    t = _mut_json(dict(base), "results/address.json", lambda o: o["rows"][0].__setitem__("mix", o["rows"][0]["mix"] ^ 1))
    add("D27", "address.json row-0 LCM mix word tampered", t, "address.json row 0 mismatch")

    # D28: tamper expected_output.json headline count
    t = _mut_json(dict(base), "expected_output.json", lambda o: o.__setitem__("drift_changed_words_total", 735281))
    add("D28", "expected_output.json headline total tampered", t, "expected_output.json does not match")

    return cases


def run_all() -> tuple[bool, dict]:
    t0 = time.monotonic()
    tree = read_tree(ROOT)
    info = check_tree(tree)
    print(f"PASS  SHA256SUMS strict manifest & inventory ({info['manifest_files']} files)")
    print("PASS  source_edits.json (edited_lean_files: []; 1 docstring-only edit in scripts/glimmer.py, identical code AST after dropping module docstring)")
    print(
        f"PASS  static Lean 4.37.0 hygiene & Audit.lean parity "
        f"({info['total_theorems']} theorems = {info['foundation_theorems']} foundation + {info['paper_specific_theorems']} paper-specific; "
        f"{info['lean_mutants']} paired mutants)"
    )
    print(
        f"PASS  independent rational softmax enclosures (Maclaurin-100 & signed-Taylor-80/81): "
        f"2^60*r in {info['bracket_times_2_pow_60']} > 2^60*M={info['midpoint_times_2_pow_60']} -> BF16 {info['bf16_midpoint_words']}"
    )
    print(
        f"PASS  all 17 receipts: drift {info['drift_changed_words_total']}/{info['drift_total_logits']} "
        f"(0/4 greedy, peak {info['drift_peak']}); B=1..16 native/early/restored; "
        f"clean 28,308,480 / hot 241,125 / shield 37,744,640; 7 mod-251 dets {info['mod251_determinants']}; "
        f"14 erased 1+w axes (559,104 coeffs), null_edit 91->90, glimmer 1,994,084 BF16 bytes; 4-addr LCM over 248,320^3 triples"
    )
    nc = info["python_negative_controls"]
    print(f"PASS  routing/trajectory Python negative controls: {nc['total']}/{nc['total']} refused ({nc['router_scores']} router + {nc['layer_trajectories']} trajectory)")

    controls = build_damaged_controls(tree)
    refused = 0
    for cid, desc, mut_tree, want_sub in controls:
        try:
            check_tree(mut_tree)
        except Failed as exc:
            msg = str(exc)
            need(want_sub in msg, f"{cid} ({desc}) failed for wrong reason: got {msg!r}, want {want_sub!r}")
            refused += 1
        else:
            raise Failed(f"{cid} ({desc}) was NOT refused")
    print(f"PASS  in-memory single-fault damaged-copy controls: {refused}/{len(controls)} refused ({time.monotonic() - t0:.2f} s)")
    info["damaged_copy_controls_refused"] = f"{refused}/{len(controls)}"
    info["verify_all_wall_s"] = round(time.monotonic() - t0, 3)
    return True, info


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="For Lean 4.37.0 build, leanchecker --fresh Audit, and mutant replay, run: python3 -I -B verify.py --with-lean",
    )
    raw = sys.argv[1:] if argv is None else argv
    if any(arg == "--with-lean" or arg.startswith("--with-lean=") or arg == "--toolchain" or arg.startswith("--toolchain=") for arg in raw):
        ap.error("verify_all.py runs fast Python-only offline checks; for Lean 4.37.0 verification run: python3 -I -B verify.py --with-lean")
    return ap.parse_args(raw)


def main(argv: list[str] | None = None) -> int:
    _parse_args(argv)
    t0 = time.monotonic()
    try:
        ok, _ = run_all()
    except Missing as exc:
        print(f"ERROR (missing prerequisite): {exc}", file=sys.stderr)
        return 2
    except Failed as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print(f"VERDICT: FAIL ({time.monotonic() - t0:.2f} s)")
        return 1
    print(f"VERDICT: {'PASS' if ok else 'FAIL'} ({time.monotonic() - t0:.2f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
