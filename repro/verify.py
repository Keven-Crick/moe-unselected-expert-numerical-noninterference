#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Full offline verification runner (Python 3.11+ stdlib only, optional Lean 4.37.0).

Usage:
    python3 -I -B verify.py                                    run verify_all.py checks
    python3 -I -B verify.py --with-lean                        also build & verify Lean 4.37.0 from PATH
    python3 -I -B verify.py --with-lean --toolchain DIR        use Lean 4.37.0 from DIR or DIR/bin (unpacked release or elan shim)
    python3 -I -B verify.py --with-lean --out FILE             write deterministic JSON summary to FILE

When --with-lean (or --toolchain) is given, the Lean toolchain is validated upfront (failing closed with
exit code 2 in <0.5 s if missing, non-executable, or not Lean 4.37.0) before running verify_all.py.
Environment variables ELAN_TOOLCHAIN, LEAN_PATH, LEAN_SYSROOT, and LEAN_SRC_PATH are always stripped
before resolving `lean --version` and `lean --print-prefix` inside lean/ (where lean-toolchain lives).

In a writable temporary copy of lean/ (leaving this directory untouched, safe on 0555/0444 read-only
trees invoked from /):
  1. lake --wfail build Format Checker Interface Witness Audit (zero warnings);
  2. Audit.lean #print axioms for all 42/42 public theorems (20 foundation + 22 paper-specific) match
     lean_verification_receipt.json and use only standard Lean 4 axioms;
  3. lake env leanchecker -v --fresh Audit replays every declaration including Init;
  4. leanchecker refuses both a planted False theorem (debug.skipKernelTC) and a corrupted .olean file;
  5. all 18/18 paired accepted twins (T01..T18) compile with exit code 0, and all 18/18 false semantic
     mutants (M01..M18) targeting Interface (S5.*), Witness (GB10.*), Format, and Checker are refused
     with their intended diagnostics.

Exit codes: 0 = PASS, 1 = FAIL, 2 = missing tool or usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True

_spec = importlib.util.spec_from_file_location("verify_all", Path(__file__).resolve().with_name("verify_all.py"))
va = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(va)

ROOT = va.ROOT
LEAN_DIR = ROOT / "lean"
Failed = va.Failed
Missing = va.Missing
need = va.need

PLANTED_FALSE = """import Lean
import Witness
open Lean GB10

def Claim : Prop := PW.code (329 * 32768) (-27) = 15781

run_cmd Elab.Command.liftCoreM <| withOptions (debug.skipKernelTC.set · true) <|
  addDecl (.thmDecl { name := `planted, levelParams := [], type := mkConst ``Claim, value := mkConst ``True.intro })

theorem contradiction : False := by
  have h1 : PW.code (329 * 32768) (-27) = 15780 := GB10.flip.1
  have h2 : PW.code (329 * 32768) (-27) = 15781 := planted
  rw [h1] at h2
  exact absurd h2 (by decide)

#print axioms contradiction
"""


def _set_safe_rlimits() -> None:
    """Wrap resource.setrlimit defensively so soft/hard limits never crash unprivileged runs."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(4096, hard) if hard != resource.RLIM_INFINITY else 4096
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError):
        pass


def _clean_rmtree(path: Path) -> None:
    if not path.exists():
        return
    for cur, _dirs, files in os.walk(path):
        try:
            os.chmod(cur, 0o700)
        except OSError:
            pass
        for fn in files:
            try:
                os.chmod(os.path.join(cur, fn), 0o600)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def writable_copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, copy_function=shutil.copyfile, ignore=shutil.ignore_patterns(".lake"))
    for p in [dst, *dst.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    return dst


def axioms_in(text: str) -> dict[str, list[str]]:
    found = {
        m.group(1): sorted(a.strip() for a in m.group(2).split(",") if a.strip())
        for m in re.finditer(r"'(\S+)' depends on axioms: \[([^\]]*)\]", text)
    }
    for m in re.finditer(r"'(\S+)' does not depend on any axioms", text):
        found[m.group(1)] = []
    return found


def tail(text: str) -> str:
    return " | ".join(text.strip().splitlines()[-4:])[-500:]


def resolve_toolchain_upfront(toolchain: str | None) -> tuple[dict[str, str], str, Path]:
    """Validate Lean 4.37.0 toolchain upfront (<0.5 s) before running verify_all.py."""
    env = dict(os.environ, NO_COLOR="1", PYTHONDONTWRITEBYTECODE="1")
    for var in ("ELAN_TOOLCHAIN", "LEAN_PATH", "LEAN_SYSROOT", "LEAN_SRC_PATH"):
        env.pop(var, None)
    env.setdefault("LEAN_NUM_THREADS", "2")

    lean_bin: str
    if toolchain is not None:
        tpath = Path(toolchain).expanduser().resolve()
        need(tpath.is_dir(), f"--toolchain directory does not exist: {tpath}", Missing)
        tbin = (tpath / "bin") if (tpath / "bin").is_dir() else tpath
        for exe in ("lean", "lake"):
            ep = tbin / exe
            need(ep.is_file() and os.access(ep, os.X_OK), f"--toolchain missing executable {exe} in {tbin}", Missing)
        env["PATH"] = str(tbin) + os.pathsep + env.get("PATH", "")
        lean_bin = str(tbin / "lean")
    else:
        found_lean = shutil.which("lean", path=env.get("PATH", ""))
        found_lake = shutil.which("lake", path=env.get("PATH", ""))
        need(bool(found_lean) and bool(found_lake), "lean/lake not found on PATH; pass --toolchain DIR", Missing)
        lean_bin = found_lean

    def _probe(*cmd: str) -> tuple[int, str]:
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(LEAN_DIR),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            return cp.returncode, cp.stdout + cp.stderr
        except OSError as exc:
            raise Missing(f"cannot execute {cmd[0]}: {exc}") from exc

    rc, ver_out = _probe(lean_bin, "--version")
    need(rc == 0 and "version 4.37.0" in ver_out, f"requires Lean 4.37.0; got rc={rc}: {ver_out.strip()[:240]}", Missing)

    rc, pref_out = _probe(lean_bin, "--print-prefix")
    pref_dir = Path(pref_out.strip()) if pref_out.strip() else Path("")
    pref_bin = pref_dir / "bin"
    need(
        rc == 0 and pref_bin.is_dir() and all((pref_bin / p).is_file() and os.access(pref_bin / p, os.X_OK) for p in ("lean", "lake", "leanchecker")),
        f"lean, lake, and leanchecker are not executable in resolved prefix {pref_bin}",
        Missing,
    )
    env["PATH"] = str(pref_bin) + os.pathsep + env.get("PATH", "")
    return env, ver_out.strip(), pref_bin


class LeanSession:
    def __init__(self, env: dict[str, str], work_root: Path):
        self.env = env
        self.work = writable_copy(LEAN_DIR, work_root / "lean")
        self.seconds: dict[str, float] = {}

    def run(self, *cmd: str) -> tuple[int, str, float]:
        t0 = time.monotonic()
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(self.work),
                env=self.env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            raise Missing(f"cannot execute {cmd[0]}: {exc}") from exc
        return cp.returncode, cp.stdout + cp.stderr, time.monotonic() - t0

    def compile_temp(self, name: str, text: str, *opts: str) -> tuple[int, str]:
        p = self.work / name
        p.write_text(text, encoding="utf-8")
        try:
            rc, out, _ = self.run("lake", "env", "lean", *opts, name)
            return rc, out
        finally:
            p.unlink(missing_ok=True)


def run_with_lean(env: dict[str, str], lean_version: str, found: dict) -> None:
    receipt = json.loads((ROOT / va.RECEIPT).read_text(encoding="utf-8"))
    muts = json.loads((ROOT / "lean_mutants.json").read_text(encoding="utf-8"))
    work_root = Path(tempfile.mkdtemp(prefix="moe-noninterference-lean-"))
    try:
        sess = LeanSession(env, work_root)
        found["lean_version"] = lean_version
        print(f"PASS  Lean toolchain resolved upfront: {lean_version}")

        # 1. Build with --wfail
        rc, out, dt = sess.run("lake", "--wfail", "build", "Format", "Checker", "Interface", "Witness", "Audit")
        sess.seconds["build"] = dt
        need(rc == 0 and "warning" not in out.lower(), f"lake --wfail build failed: {tail(out)}")
        print(f"PASS  lake --wfail build Format Checker Interface Witness Audit ({dt:.1f} s)")

        # 2. Axiom audit against receipt
        rc, out, dt = sess.run("lake", "env", "lean", "Audit.lean")
        sess.seconds["axioms"] = dt
        used = axioms_in(out)
        want = {k: sorted(v) for k, v in receipt["axioms"].items()}
        need(
            rc == 0
            and len(used) == va.TOTAL_THEOREMS
            and used == want
            and all(set(a) <= va.ALLOWED_AXIOMS for a in used.values()),
            f"Audit.lean axioms mismatch ({len(used)}/{va.TOTAL_THEOREMS}): {tail(out)}",
        )
        found["theorems_audited"] = len(used)
        found["axioms_sha256"] = va.sha256_bytes(json.dumps(used, sort_keys=True).encode("utf-8"))
        print(f"PASS  Audit.lean axioms match receipt ({len(used)}/{va.TOTAL_THEOREMS}: 20 foundation + 22 paper-specific)")

        # 3. Full fresh kernel replay including Init
        rc, out, dt = sess.run("lake", "env", "leanchecker", "-v", "--fresh", "Audit")
        sess.seconds["leanchecker_fresh"] = dt
        need(rc == 0 and "with --fresh" in out, f"leanchecker --fresh Audit failed (rc={rc}): {tail(out)}")
        print(f"PASS  lake env leanchecker -v --fresh Audit ({dt:.1f} s)")

        # 4. Planted false theorem probe (debug.skipKernelTC)
        planted_ol = sess.work / ".lake/build/lib/lean/Planted.olean"
        rc, out = sess.compile_temp("Planted.lean", PLANTED_FALSE, "-o", str(planted_ol))
        need(rc == 0 and set(axioms_in(out).get("contradiction", ["?"])) <= va.ALLOWED_AXIOMS, f"could not plant False: {tail(out)}")
        rc, out, _ = sess.run("lake", "env", "leanchecker", "Planted")
        planted_ol.unlink(missing_ok=True)
        need(rc != 0 and "planted" in out, f"leanchecker accepted planted False (rc={rc}): {tail(out)}")
        found["false_theorem_refused"] = True
        print("PASS  leanchecker refuses planted False (debug.skipKernelTC)")

        # 5. Corrupted .olean probe
        target_ol = sess.work / ".lake/build/lib/lean/Witness.olean"
        orig_ol = target_ol.read_bytes()
        target_ol.unlink()
        target_ol.write_bytes(bytes(16) + orig_ol[16:])
        rc, out, _ = sess.run("lake", "env", "leanchecker", "-v", "--fresh", "Audit")
        target_ol.write_bytes(orig_ol)
        need(rc != 0, f"leanchecker accepted corrupted Witness.olean (rc={rc}): {tail(out)}")
        found["damaged_olean_refused"] = True
        print("PASS  leanchecker refuses corrupted Witness.olean")

        # 6. Paired accepted twins and refused false semantic mutants
        t_mut = time.monotonic()
        twins_ok = 0
        mutants_ok = 0
        total_m = len(muts["mutants"])
        begins = muts["begins_with"]
        for m in muts["mutants"]:
            rc_t, out_t = sess.compile_temp("Pair.lean", begins + m["text"].replace("<?>", m["accepted_with"]))
            need(rc_t == 0, f"{m['id']} ({m['twin_id']}): accepted twin refused: {tail(out_t)}")
            twins_ok += 1
            rc_m, out_m = sess.compile_temp("Pair.lean", begins + m["text"].replace("<?>", m["refused_with"]))
            need(
                rc_m != 0 and "error: " in out_m and m["message"] in out_m,
                f"{m['id']}: false mutant not refused with {m['message']!r} (rc={rc_m}): {tail(out_m)}",
            )
            mutants_ok += 1
        sess.seconds["mutants"] = time.monotonic() - t_mut
        found["twins_accepted"] = f"{twins_ok}/{total_m}"
        found["changes_refused"] = f"{mutants_ok}/{total_m}"
        found["seconds"] = {k: round(v, 3) for k, v in sess.seconds.items()}
        print(
            f"PASS  lean_mutants.json: {twins_ok}/{total_m} paired twins accepted & "
            f"{mutants_ok}/{total_m} false mutants refused ({sess.seconds['mutants']:.1f} s)"
        )
    finally:
        _clean_rmtree(work_root)


def main() -> int:
    _set_safe_rlimits()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-lean", action="store_true", help="also build and verify the Lean 4.37.0 package and mutants")
    ap.add_argument("--toolchain", metavar="DIR", help="Lean 4.37.0 directory (DIR or DIR/bin; unpacked release or elan shim)")
    ap.add_argument("--out", metavar="FILE", type=Path, help="write JSON run summary to FILE (requires --with-lean)")
    args = ap.parse_args()

    with_lean = bool(args.with_lean or args.toolchain)
    if args.out and not with_lean:
        ap.error("--out requires --with-lean")

    t0 = time.monotonic()
    found: dict = {}
    try:
        lean_env: dict[str, str] | None = None
        lean_ver = ""
        if with_lean:
            lean_env, lean_ver, _ = resolve_toolchain_upfront(args.toolchain)

        ok, va_info = va.run_all()
        if with_lean and lean_env is not None:
            run_with_lean(lean_env, lean_ver, found)
        else:
            print("SKIP  Lean (run with --with-lean)")
    except Missing as exc:
        print(f"ERROR (toolchain/prerequisite): {exc}", file=sys.stderr)
        return 2
    except Failed as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print(f"VERDICT: FAIL ({time.monotonic() - t0:.2f} s)")
        return 1

    if args.out:
        tree = va.read_tree(ROOT)
        same = {
            "sources_sha256_of_sums": va.sums_digest(va.lean_package_of(tree)),
            "lean_mutants_sha256": va.sha256_bytes(tree["lean_mutants.json"]),
            "expected_output_sha256": va.sha256_bytes(tree["expected_output.json"]),
            "theorems_audited": found.get("theorems_audited"),
            "axioms_sha256": found.get("axioms_sha256"),
            "false_theorem_refused": found.get("false_theorem_refused"),
            "damaged_olean_refused": found.get("damaged_olean_refused"),
            "twins_accepted": found.get("twins_accepted"),
            "changes_refused": found.get("changes_refused"),
            "damaged_copy_controls_refused": va_info.get("damaged_copy_controls_refused"),
            "verdict": "PASS" if ok else "FAIL",
        }
        digest = hashlib.sha256(json.dumps(same, sort_keys=True).encode("utf-8")).hexdigest()
        payload = {
            "isa": platform.machine(),
            "exit_code": 0 if ok else 1,
            **same,
            "digest": digest,
            "lean_version": found.get("lean_version"),
            "seconds": found.get("seconds"),
            "total_s": round(time.monotonic() - t0, 3),
        }
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    print(f"VERDICT: {'PASS' if ok else 'FAIL'} ({time.monotonic() - t0:.2f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
