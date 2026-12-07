"""Pepsi-SANS invocation vendored from OptiSANS v0.4 ``parallel_process_pdb.sh``.

Copied on 2026-12-07 so that SANS_matrix launches Pepsi-SANS with the exact
same command line as OptiSANS:

    Pepsi-SANS <pdb> --hModel 3 --conc <conc> --d2o <fraction> -o <dat>

``-x`` is intentionally NOT passed, so Pepsi-SANS writes a ``.log`` file next
to the ``.dat`` (used to extract the radius of gyration), exactly like the
OptiSANS batch script.
"""

import subprocess
from pathlib import Path
from typing import Tuple


def build_pepsi_command(
    pdb_path: Path,
    dat_path: Path,
    d2o_fraction: float,
    pepsi_bin: str,
    conc: float = 2.5,
    h_model: int = 3,
) -> list:
    """Build the Pepsi-SANS command line (same flags as OptiSANS)."""
    return [
        str(pepsi_bin),
        str(pdb_path),
        "--hModel", str(h_model),
        "--conc", str(conc),
        "--d2o", f"{d2o_fraction:.2f}",
        "-o", str(dat_path),
    ]


def run_pepsi_sans(
    pdb_path: Path,
    dat_path: Path,
    d2o_fraction: float,
    pepsi_bin: str,
    conc: float = 2.5,
    h_model: int = 3,
) -> Tuple[Path, int, str]:
    """Run Pepsi-SANS on one PDB; return (dat_path, returncode, stderr)."""
    cmd = build_pepsi_command(pdb_path, dat_path, d2o_fraction, pepsi_bin, conc, h_model)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return dat_path, proc.returncode, proc.stderr.strip()
    except Exception as e:
        return dat_path, -1, str(e)
