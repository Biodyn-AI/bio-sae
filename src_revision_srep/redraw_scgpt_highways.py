"""Redraw Supplementary Fig. S1 (scGPT cross-layer connectivity) with the panel-a legend moved
clear of the bars. Data and style come from the original figure script; only the legend
placement and the axis headroom it needs differ.

Writes paper/scientific_reports_revision/figures/gb_figS3_scgpt_highways.pdf.
"""
import inspect
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/scientific_reports_revision/figures/gb_figS3_scgpt_highways.pdf"

sys.path.insert(0, str(ROOT / "paper"))
import generate_figures_v2 as g  # noqa: E402

src = inspect.getsource(g.figS3_scgpt_highways)
old = "    ax.legend(fontsize=7)\n    ax.set_ylim(50, 100)\n"
new = ("    ax.set_ylim(50, 112)\n"
       "    ax.legend(fontsize=7, ncol=2, loc='upper center', frameon=False)\n")
assert src.count(old) == 1, "panel-a legend code not found"
exec(src.replace(old, new), g.__dict__)

with tempfile.TemporaryDirectory() as tmp:
    g.FIGDIR = Path(tmp)
    g.figS3_scgpt_highways()
    shutil.copyfile(Path(tmp) / "figS3_scgpt_highways.pdf", OUT)
print(f"wrote {OUT}")
