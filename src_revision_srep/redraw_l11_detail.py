"""Redraw Supplementary Fig. S3 (layer-11 co-activation detail) with the alignment labels used
in the manuscript ("Aligned" / "Non-aligned"). The layout is seeded, so only the legend changes.

Writes paper/scientific_reports_revision/figures/gb_figS5_l11_detail.pdf; the shared
paper/figures/ outputs of the earlier manuscripts are left untouched.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/scientific_reports_revision/figures/gb_figS5_l11_detail.pdf"

with tempfile.TemporaryDirectory() as tmp:
    os.environ["SAE_FIGDIR"] = tmp
    sys.path.insert(0, str(ROOT / "paper"))
    import generate_umap_figures as g
    g.fig10_l11_detail()
    shutil.copyfile(Path(tmp) / "fig10_l11_detail.pdf", OUT)
print(f"wrote {OUT}")
