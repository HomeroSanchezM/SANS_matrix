#!/usr/bin/env python3
"""
Phase 1 – SANS curves pipeline (package v0.2, aligned with OptiSANS v0.4)
=========================================================================
Generates every combination of amino-acid deuteration pattern and D2O
percentage, runs Pepsi-SANS in parallel and builds an HDF5 file with the Q
vector, all I(q) curves, the pattern metadata, %D2O, deuterium percentages,
Rg and the fitness metrics (product_areas multi-reference + Imax/background
ratio).

v0.2: the PDB parsing + lability classification, the deuteration, the
Pepsi-SANS call and the fitness are vendored copies of the current OptiSANS
v0.4 code (see the ``optisans/`` package). The PDB is parsed ONCE per run via
``optisans.deuteration.build_template`` (which classifies labile H from the
coordinate-based topology, as in OptiSANS); each pattern/%D2O then reuses
that immutable template, so the PDB is never re-parsed per call.

The binary matrix storage is unchanged: named datasets plus numeric aliases
('0'..'10') written by H5Writer, read back by read_matrix.py.

Internal references for product_areas are the pattern-0 curves at 0 % and
100 % D2O (all non-labile positions protonated), as before.
"""

import argparse
import logging
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

from optisans.aa import AA_GROUP_INDEX, LINKED_AA_GROUPS, N_EFFECTIVE_AA
from optisans.deuteration import build_template, deuterate_chromosome, load_policy
from optisans.fitness import compute_curve_metrics, parse_sans_file
from optisans.pepsi import run_pepsi_sans

# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
log = logging.getLogger("sans_phase1")

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------

# Regex to extract the Rg from the scattering-length-contrast .log of Pepsi-SANS.
# Captures the line:
#   "Radius of gyration (the diff. of sc. length)........ : 22.1182 A"
# The value can be "-nan" (zero contrast) -> replaced by 0.0.
_RG_PATTERN = re.compile(
    r'^Radius of gyration \(the diff\. of sc\. length\)\.+\s*:\s*(-?nan|[\d.eE+\-]+)\s*A',
    re.IGNORECASE,
)

# ----------------------------------------------------------------------
# Amino-acid groups
# ----------------------------------------------------------------------
# Complete mode: the 18 linked groups of OptiSANS (aa.LINKED_AA_GROUPS), in
# the same order as the historical COMPLETE_GROUPS, so pattern bit i maps to
# group i and stored pattern strings keep the same meaning.
# Reduced mode: an 11-group subset of the 18 (SANS_matrix convention); each
# reduced bit is mapped onto its index in the 18-group list.
REDUCED_GROUPS = [
    {"label": "ARG",     "residues": ["ARG"]},
    {"label": "GLU/GLN", "residues": ["GLU", "GLN"]},
    {"label": "HIS",     "residues": ["HIS"]},
    {"label": "ILE",     "residues": ["ILE"]},
    {"label": "LEU",     "residues": ["LEU"]},
    {"label": "LYS",     "residues": ["LYS"]},
    {"label": "PHE",     "residues": ["PHE"]},
    {"label": "PRO",     "residues": ["PRO"]},
    {"label": "THR",     "residues": ["THR"]},
    {"label": "TYR",     "residues": ["TYR"]},
    {"label": "VAL",     "residues": ["VAL"]},
]

# reduced bit index -> group index in the 18-group list (aa.LINKED_AA_GROUPS)
REDUCED_TO_18 = [AA_GROUP_INDEX[g["residues"][0]] for g in REDUCED_GROUPS]


def groups_for_mode(mode: str) -> Tuple[int, List[int]]:
    """Return (n_bits, reduced_to_18) for the mode ('complete' or 'reduced')."""
    if mode == "complete":
        return N_EFFECTIVE_AA, list(range(N_EFFECTIVE_AA))
    if mode == "reduced":
        return len(REDUCED_GROUPS), REDUCED_TO_18
    raise ValueError(f"unknown mode {mode!r}")


def pattern_to_bits18(pat_bits: int, reduced_to_18: List[int]) -> List[bool]:
    """Expand a pattern integer into the 18-gene chromosome (linked pairs)."""
    bits18 = [False] * N_EFFECTIVE_AA
    for bit_idx, group_idx in enumerate(reduced_to_18):
        if (pat_bits >> bit_idx) & 1:
            bits18[group_idx] = True
    return bits18


# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------
def pattern_string(bits: int, n_bits: int) -> str:
    return format(bits, f'0{n_bits}b')


def generate_percentages(step: int) -> List[int]:
    if step <= 0 or step > 100:
        raise ValueError("El step debe estar entre 1 y 100.")
    pcts = list(range(0, 101, step))
    if pcts[-1] != 100:
        pcts.append(100)
    return pcts


# ----------------------------------------------------------------------
# Pepsi-SANS (parallel)
# ----------------------------------------------------------------------
def _run_pepsi_job(job: Tuple[Path, float, Path, str, float, float]) -> Tuple[Path, int, str]:
    pdb_path, d2o_fraction, dat_path, pepsi_bin, conc, max_q = job
    return run_pepsi_sans(pdb_path, dat_path, d2o_fraction, pepsi_bin, conc=conc, max_q=max_q)


def run_all_jobs(jobs: List[Tuple], n_threads: int) -> None:
    if not jobs:
        return
    errors = []
    with ProcessPoolExecutor(max_workers=n_threads if n_threads > 0 else None) as ex:
        futures = {ex.submit(_run_pepsi_job, job): job for job in jobs}
        for fut in as_completed(futures):
            dat_path, rc, stderr = fut.result()
            if rc != 0:
                errors.append(f"Pepsi-SANS failed ({rc}): {dat_path}\n{stderr}")
    if errors:
        raise RuntimeError(f"{len(errors)} Pepsi-SANS jobs failed:\n" + "\n".join(errors))


# ----------------------------------------------------------------------
# Parsing of the Pepsi-SANS .log to extract Rg
# ----------------------------------------------------------------------
def parse_log_rg(log_path: Path) -> Optional[float]:
    """
    Extract the Rg from the scattering-length-contrast .log of Pepsi-SANS.

    Looks for the line:
        "Radius of gyration (the diff. of sc. length)........ : <value> A"

    If the value is "-nan" (zero contrast, e.g. at the match point), returns
    0.0. Returns None only if the file is missing or the line is absent
    (non-blocking warning).
    """
    if not log_path.exists():
        log.warning("Log file not found: %s", log_path)
        return None
    try:
        with open(log_path) as fh:
            for line in fh:
                m = _RG_PATTERN.match(line.strip())
                if m:
                    raw = m.group(1).lower()
                    if 'nan' in raw:
                        return 0.0
                    return float(raw)
    except Exception as exc:
        log.warning("Error parsing %s: %s", log_path, exc)
    return None


# ----------------------------------------------------------------------
# HDF5 writer (binary matrix storage, unchanged)
# ----------------------------------------------------------------------
class H5Writer:
    """
    Incrementally writes the output HDF5.

    Datasets (numeric order):
      '0'  → patterns
      '1'  → d2o_pct
      '2'  → ratio
      '3'  → product_areas
      '4'  → Q
      '5'  → I
      '6'  → deuterium_pct      (%D total)
      '9'  → nonlabile_deut_pct (%D non-labile)
      '10' → rg                 (radius of gyration in Å, from the Pepsi-SANS .log)
    """

    def __init__(self, path: Path, expected_curves: int):
        self.path = path
        self.expected_curves = expected_curves
        self.curves_written = 0
        self.q_written = False
        self.n_points: Optional[int] = None
        self._file = h5py.File(path, 'w')
        self._I_ds = None
        self._pat_ds = None
        self._d2o_ds = None
        self._product_areas_ds = None
        self._ratio_ds = None
        self._deut_ds = None
        self._nonlabile_ds = None
        self._rg_ds = None

    def write_q(self, q: list):
        if self.q_written:
            raise RuntimeError("Q vector already written.")
        self.n_points = len(q)
        self._file.create_dataset('Q', data=np.array(q, dtype='<f4'))
        self._I_ds = self._file.create_dataset(
            'I', shape=(self.expected_curves, self.n_points), dtype='<f4'
        )
        self._pat_ds = self._file.create_dataset(
            'patterns', shape=(self.expected_curves,), dtype=h5py.string_dtype()
        )
        self._d2o_ds = self._file.create_dataset(
            'd2o_pct', shape=(self.expected_curves,), dtype='int32'
        )
        self._deut_ds = self._file.create_dataset(
            'deuterium_pct', shape=(self.expected_curves,), dtype='<f4',
            fillvalue=np.nan,
        )
        self._nonlabile_ds = self._file.create_dataset(
            'nonlabile_deut_pct', shape=(self.expected_curves,), dtype='<f4',
            fillvalue=np.nan,
        )
        self._rg_ds = self._file.create_dataset(
            'rg', shape=(self.expected_curves,), dtype='<f4',
            fillvalue=np.nan,
        )
        self.q_written = True

    def create_product_areas_dataset(self):
        if self._product_areas_ds is not None:
            return
        if not self.q_written:
            raise RuntimeError("Cannot create product_areas before Q.")
        self._product_areas_ds = self._file.create_dataset(
            'product_areas', shape=(self.expected_curves,), dtype='<f4', fillvalue=np.nan
        )
        self._ratio_ds = self._file.create_dataset(
            'ratio', shape=(self.expected_curves,), dtype='<f4', fillvalue=np.nan
        )

    def write_curve(self, I: list, pattern: str, d2o_pct: int,
                    deuterium_pct: float = np.nan,
                    nonlabile_deut_pct: float = np.nan,
                    rg: float = np.nan):
        if not self.q_written:
            raise RuntimeError("Q must be written before curves.")
        if self.curves_written >= self.expected_curves:
            raise RuntimeError("More curves written than expected.")
        if len(I) != self.n_points:
            raise ValueError(f"Length {len(I)} != {self.n_points}")
        idx = self.curves_written
        self._I_ds[idx] = np.array(I, dtype='<f4')
        self._pat_ds[idx] = pattern
        self._d2o_ds[idx] = d2o_pct
        self._deut_ds[idx] = np.float32(deuterium_pct)
        self._nonlabile_ds[idx] = np.float32(nonlabile_deut_pct)
        self._rg_ds[idx] = np.float32(rg) if rg is not None else np.float32(np.nan)
        self.curves_written += 1

    def get_I(self, index: int) -> np.ndarray:
        return self._I_ds[index]

    def set_product_areas(self, index: int, product_areas: float, ratio: float):
        if self._product_areas_ds is None:
            raise RuntimeError("product_areas datasets not created.")
        self._product_areas_ds[index] = np.float32(product_areas)
        self._ratio_ds[index] = ratio

    def finalize(self):
        if not self.q_written:
            raise RuntimeError("Q vector was never written.")
        if self.curves_written != self.expected_curves:
            raise RuntimeError(
                f"Missing curves: expected {self.expected_curves}, wrote {self.curves_written}"
            )
        index_map = {
            '0':  'patterns',
            '1':  'd2o_pct',
            '2':  'ratio',
            '3':  'product_areas',
            '4':  'Q',
            '5':  'I',
            '6':  'deuterium_pct',
            '9':  'nonlabile_deut_pct',
            '10': 'rg',
        }
        for idx_str, name in index_map.items():
            if name in self._file:
                self._file[idx_str] = self._file[name]
        self._file.close()


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase 1: SANS curves generation (v0.2, OptiSANS-aligned).")
    parser.add_argument("--pdb", required=True, help="Reference PDB")
    parser.add_argument("--mode", choices=["complete", "reduced"], default="reduced",
                        help="AA grouping mode (default: reduced)")
    parser.add_argument("--d2o-step", type=int, default=5,
                        help="D2O percentage step (1-100, default 5)")
    parser.add_argument("--output", default="output.h5", help="Output HDF5 file")
    parser.add_argument("--threads", type=int, default=0,
                        help="Number of threads for Pepsi-SANS (0 = automatic)")
    parser.add_argument("--pepsi", default="../../Software/Pepsi-SANS-Linux/Pepsi-SANS",
                        help="Path to the Pepsi-SANS executable")
    parser.add_argument("--conc", type=float, default=2.5,
                        help="Pepsi-SANS concentration passed as --conc (default: 2.5, as OptiSANS)")
    parser.add_argument("--pepsi-max-q", type=float, default=0.32,
                        help="Maximum q simulated by Pepsi-SANS, passed as -ms "
                             "(default: 0.32, as the historical script; high-q points are "
                             "not used — the fitness stays on q <= --q-max-fitness)")
    parser.add_argument("--policy-ini", default=None,
                        help="Optional OptiSANS-style INI with [DEUTERPDB.*] overrides for the deuteration policy")
    parser.add_argument("--work-dir", default=".", help="Directory for temporary folders")
    parser.add_argument("--seed", type=int, default=42,
                        help="Run seed (per-pattern seeds are derived from it, as in OptiSANS; default 42)")
    parser.add_argument("--test-mode", action="store_true",
                        help="Process only one pattern (reduced) and keep temporary files")
    parser.add_argument("--keep-files", action="store_true",
                        help="Keep temporary directories after each pattern")
    parser.add_argument("--q-max-fitness", type=float, default=0.3, help="Maximum q for the fitness calculation")
    parser.add_argument("--ratio-threshold", type=float, default=0.01, help="Ratio threshold for fitness")
    args = parser.parse_args()

    if args.test_mode:
        args.mode = "reduced"
        if not args.keep_files:
            args.keep_files = True
        log.info("*** TEST MODE: 1 pattern, files kept ***")

    if not (1 <= args.d2o_step <= 100):
        sys.exit("--d2o-step must be between 1 and 100.")
    percentages = generate_percentages(args.d2o_step)
    n_d2o = len(percentages)
    n_bits, reduced_to_18 = groups_for_mode(args.mode)
    n_patterns = 1 << n_bits
    n_curves_total = n_d2o if args.test_mode else n_patterns * n_d2o
    log.info("Mode: %s (%d bits, %d patterns)", args.mode, n_bits, n_patterns)
    log.info("D2O steps: %d (step=%d) -> %d total curves", n_d2o, args.d2o_step, n_curves_total)
    log.info("Output: %s", args.output)

    # Parse the PDB ONCE: load + strip water/ligands + protonation + topology +
    # lability classification (OptiSANS vendored engine). The template is then
    # reused for every pattern / D2O condition.
    policy = load_policy(args.policy_ini)
    template = build_template(args.pdb, policy)
    log.info("Template built once: hash=%s, %d labile H, %d non-labile H",
             template.hash, template.n_labile, template.n_nonlabile)
    for warning in template.warnings:
        log.warning("template: %s", warning)

    # HDF5 writer
    writer = H5Writer(Path(args.output), n_curves_total)

    # Internal references (built from pattern 0)
    ref_curves: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    full_q: Optional[np.ndarray] = None

    # Process patterns
    for pat_bits in range(n_patterns):
        if args.test_mode and pat_bits > 0:
            break
        pat_str = pattern_string(pat_bits, n_bits)
        bits18 = pattern_to_bits18(pat_bits, reduced_to_18)
        t_start = time.time()
        log.info("Processing pattern %s (%d/%d)", pat_str, pat_bits + 1,
                 n_patterns if not args.test_mode else 1)

        # Temporary directories
        work = Path(args.work_dir)
        pdb_dir = work / f"pdbs_{pat_str}"
        simul_dir = work / f"simul_{pat_str}"
        pdb_dir.mkdir(parents=True, exist_ok=True)
        simul_dir.mkdir(parents=True, exist_ok=True)

        # Deuterate every D2O condition of this pattern with the shared template
        jobs = []
        deut_pct_by_d2o: Dict[int, float] = {}
        nl_deut_pct = 0.0
        for pct in percentages:
            result = deuterate_chromosome(template, bits18, float(pct), args.seed,
                                          collect_trace=False)
            stats = result.stats
            deut_pct_by_d2o[pct] = float(stats["deuterium_pct"])
            nl_deut_pct = float(stats["non_labile_deut_pct"])

            pdb_path = pdb_dir / f"{pct}.pdb"
            result.write_pdb(str(pdb_path))
            dat_path = simul_dir / f"{pct}.dat"
            jobs.append((pdb_path, pct / 100.0, dat_path, args.pepsi, args.conc,
                         args.pepsi_max_q))
        log.info("  pattern %s: non-labile D = %.2f%% (constant for the pattern)",
                 pat_str, nl_deut_pct)

        # Run Pepsi-SANS (writes .dat and .log for each condition)
        run_all_jobs(jobs, args.threads)

        # Parse and write curves
        for idx, pct in enumerate(percentages):
            dat_path = simul_dir / f"{pct}.dat"
            log_path = simul_dir / f"{pct}.log"   # written by Pepsi-SANS (no -x)

            if full_q is None:
                q_arr, I_arr = parse_sans_file(dat_path)
                writer.write_q(q_arr.tolist())
                full_q = q_arr
            else:
                _, I_arr = parse_sans_file(dat_path)

            # Extract Rg from the corresponding .log
            rg_val = parse_log_rg(log_path)

            writer.write_curve(
                I_arr.tolist(), pat_str, pct,
                deuterium_pct=deut_pct_by_d2o[pct],
                nonlabile_deut_pct=nl_deut_pct,
                rg=rg_val,
            )
            curve_index = writer.curves_written - 1

            # If references are available, compute ratio and product_areas now
            if ref_curves is not None:
                product_areas, ratio_val = compute_curve_metrics(
                    full_q, I_arr, float(pct),
                    ref_curves, args.q_max_fitness, args.ratio_threshold,
                )
                if writer._product_areas_ds is None:
                    writer.create_product_areas_dataset()
                writer.set_product_areas(curve_index, product_areas, ratio_val)

        # Pattern 0: capture references and compute ratio/product_areas for all its curves
        if pat_bits == 0:
            start_idx = writer.curves_written - n_d2o
            idx_0 = start_idx + percentages.index(0)
            idx_100 = start_idx + percentages.index(100)

            ref_curves = [
                (full_q, np.asarray(writer.get_I(idx_0), dtype=float)),
                (full_q, np.asarray(writer.get_I(idx_100), dtype=float)),
            ]
            log.info("Internal references captured: pattern 0, 0%% and 100%% D2O")

            writer.create_product_areas_dataset()
            for c_idx in range(start_idx, writer.curves_written):
                I_full = np.asarray(writer.get_I(c_idx), dtype=float)
                pct_val = int(writer._d2o_ds[c_idx])
                product_areas, ratio_val = compute_curve_metrics(
                    full_q, I_full, float(pct_val),
                    ref_curves, args.q_max_fitness, args.ratio_threshold,
                )
                writer.set_product_areas(c_idx, product_areas, ratio_val)
            log.info("Ratio and product_areas computed for all pattern-0 curves.")

        # Cleanup — shutil.rmtree also removes the .log files next to the .dat
        if not args.keep_files:
            shutil.rmtree(pdb_dir, ignore_errors=True)
            shutil.rmtree(simul_dir, ignore_errors=True)
        else:
            log.info("Kept: %s and %s", pdb_dir, simul_dir)

        elapsed = time.time() - t_start
        log.info("Pattern %s done in %.1f s", pat_str, elapsed)

    writer.finalize()
    log.info("Pipeline complete. HDF5 written to %s", args.output)


if __name__ == "__main__":
    main()
