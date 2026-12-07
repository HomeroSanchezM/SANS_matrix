"""Vendored copy of OptiSANS v0.4 ``src/`` used by SANS_matrix.

Copied from /home/sanchez-moreira/Documents/Phd/Projects/OptiSANS/src on
2026-12-07 so that SANS_matrix reuses the current OptiSANS implementations
(PDB parsing + lability classification, deuteration engine, Pepsi-SANS call
and fitness) without importing OptiSANS at runtime -- the PDB is parsed once
per run via :class:`optisans.deuterpdb.Template`, not once per call.

Only the absolute ``src.`` imports of ``deuteration/`` were rewritten to
relative imports; everything else is byte-identical to OptiSANS v0.4.
When OptiSANS evolves, re-copy the files and re-apply the import fix.
"""

__version__ = "0.4-vendored"
