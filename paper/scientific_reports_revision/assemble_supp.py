#!/usr/bin/env python3
"""Assemble supplementary.tex.

Tables reporting new analyses are generated from result files by build_supp_tables.py and
included here as fragments. Tables carried over from the previous manuscript are lifted out
of it by label so their bodies are never re-keyed, with caption text normalised to this
journal's supplement convention.

Supplementary items are numbered by position in this file, and the main text cites them by
that number; check_refs.py verifies the correspondence.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPP = HERE / "sections" / "supp"
SOURCE = HERE / "supplementary_source.tex"

# (kind, key) in final order. "gen" = generated fragment file, "old" = label in the source.
ORDER = [
    ("gen", "supp_cohorts.tex"),
    ("old", "tab:perontology"),
    ("old", "tab:persistence"),
    ("old", "tab:modules_full"),
    ("old", "tab:highways"),
    ("old", "tab:highways_null"),
    ("old", "tab:highways_consecutive"),
    ("old", "tab:scgpt_highways"),
    ("old", "tab:cascades"),
    ("old", "tab:pmi_memory"),
    ("old", "tab:leiden_sweep"),
    ("old", "tab:hyperparam"),
    ("old", "tab:svd_sweep"),
    ("gen", "supp_svd_capacity.tex"),
    ("gen", "supp_concepts.tex"),
    ("gen", "supp_seed_stability.tex"),
    ("gen", "supp_crossmodel.tex"),
    ("gen", "supp_evaluability.tex"),
    ("gen", "supp_ceiling.tex"),
    ("gen", "supp_cell_level.tex"),
    ("gen", "supp_self_detection.tex"),
    ("gen", "supp_sweep.tex"),
    ("gen", "supp_crossline.tex"),
    ("gen", "supp_causal_arms.tex"),
    ("old", "tab:unannotated_new"),
    ("old", "tab:novel"),
    ("old", "tab:batch"),
]

FIGURES = [
    ("gb_figS3_scgpt_highways.pdf",
     r"\textbf{scGPT cross-layer connectivity.} Upstream connectivity stays high while "
     r"downstream connectivity falls with depth, a pattern Geneformer does not show.",
     "fig:scgpt_highways"),
    ("gb_figS4_umap_overview.pdf",
     r"\textbf{Force-directed layout of the co-activation graph.} Each module forms a "
     r"spatially coherent community. This is a layout of the co-activation graph, not a "
     r"UMAP or t-SNE projection of the decoder directions.", "fig:umap_overview"),
    ("gb_figS5_l11_detail.pdf",
     r"\textbf{Layer-11 co-activation graph in detail.} Annotated features distribute "
     r"across all communities while sparsely annotated features concentrate centrally. "
     r"Panel (c) counts the ten dead features among those without an annotation.",
     "fig:l11_detail"),
    ("gb_figS6_annotation_projections.pdf",
     r"\textbf{Annotation-based projections.} TF-IDF weighted ontology vectors projected "
     r"with UMAP and t-SNE, an independent check that module structure reflects biological "
     r"similarity.", "fig:annotation_projections"),
]

FIXUPS = [
    ("The value $\\tau{=}0.5$ reproduces the per-layer SVD-aligned counts in Table~1 of the main text (the pipeline actually used $\\tau{=}0.5$; we have corrected the main text). Across the full range, $>98\\%$ of ontology enrichments live exclusively in the novel set, so the headline conclusion is robust.",
     "Single-axis alignment is low at every threshold; the capacity-matched comparison in Table~S14 is the interpretive reference."),
    ("we have corrected the main text", "the pipeline threshold is $\\tau{=}0.5$"),
    ("so the headline conclusion is robust", "at every threshold tested"),
    ("novel set", "non-aligned set"),
    ("\\% enrich in novel", "\\% enrich.\\ from non-aligned"),
    ("is retained here only for completeness. The more informative tests appear in Table~\\ref{tab:unannotated_new}.",
     "is not diagnostic, because modules cover 96--99.5\\% of all features; the tests in Table~S24 are the informative ones."),
    ("A full donor-level analysis would require joining the Tabula Sapiens source h5ad on cell\\_idx; we flag this as a follow-up.", ""),
    ("This disagreement is expected given the parameter change and should not be read as instability.", ""),
    ("we do not re-run the permutation null on every consecutive pair.", "the permutation null was computed for the three long-range pairs."),
    ("module count is within 7--12 across the entire grid", "module count is within 6--12 across the entire grid"),
    ("Bold row: main-atlas baseline used in Table~1 of the main text and throughout the paper.",
     "Bold row: the grid cell matching the atlas hyperparameters, independently retrained under the grid protocol; the atlas dictionary itself is reported in Table~1."),
    ("Additional file~1: Table~", "Supplementary Table~"),
    ("Additional file~1: ", "Supplementary "),
    ("of the main text", "of the main text"),
    # revision-era caption phrasing
    ("original-preprint analysis", "gene-set clustering analysis"),
    ("As discussed in \\S2.11 of the main text, the co-activate/isolated column is now "
     "regarded as weak evidence", "The co-activate/isolated column is weak evidence"),
    ("in this revision", ""),
    ("as the reviewers suggested", ""),
    # cross-document references cannot resolve inside a separate document; state them in words
    ("Table~\\ref{tab:full18}", "Table~1 of the main text"),
    ("\\S\\ref{sec:ushape}", "the section on layer-wise annotation in the main text"),
    ("\\S\\ref{sec:hyperparam}", "the Methods of the main text"),
    ("\\ref{sec:hyperparam}", "the Methods of the main text"),
    ("\\S2.11 of the main text", "the section on unannotated features in the main text"),
    ("\\S2.7 of the main text", "the section on causal feature ablation in the main text"),
    # revision-era caption phrasing in carried tables
    ("(the original preprint quoted $\\tau{=}0.7$ in the text but the pipeline used "
     "$\\tau{=}0.5$)", ""),
    ("the original preprint quoted $\\tau{=}0.7$ in the text but t", "t"),
    ("(original preprint)", "(gene-set clustering)"),
    ("original preprint", "gene-set clustering analysis"),
    ("are beyond this revision's compute budget", "are not reported here"),
    ("this revision's compute budget", "the reported scope"),
    # carried captions: state the cohort the atlas was built from, and read as a description
    ("100K gene positions subsampled from the K562 activation cache",
     "100K gene positions subsampled from the control-cohort activation cache"),
    ("Because the permutation null's 99th percentile PMI is below 3.0 for every long-range pair "
     "tested in Table~\\ref{tab:highways_null}, the permutation null was computed for the three "
     "long-range pairs.",
     "The permutation null was computed for the three long-range pairs only "
     "(Table~\\ref{tab:highways_null}); because its 99th percentile lies below 3.0 in each, the "
     "fixed $\\tau{=}3.0$ is used here without a per-pair null."),
    ("of the 4{,}056{,}351 K562 token positions", "of the 4{,}056{,}351 control-cohort token positions"),
    ("trained on the same 1M-position K562 subsample used in the main atlas",
     "trained on the same 1M-position control-cohort subsample used for the main atlas"),
    ("We report the structural metrics here; full downstream annotation rate and TF specificity per "
     "grid cell are not reported here (see the Methods of the main text).",
     "Downstream annotation rate and TF specificity were not computed per grid cell."),
    ("Bold row: main-atlas baseline used in Table~1 of the main text and throughout the paper.",
     "Bold row: the grid cell matching the atlas hyperparameters, independently retrained under "
     "the grid protocol; the atlas dictionary itself is reported in Table~1 of the main text."),
    ("(columns ``aligned\\%'')", "(columns ``Aligned~\\%'')"),
    ("percentage of ontology enrichments found exclusively in the non-aligned (``novel'') set "
     "(columns ``\\%enrich novel'')",
     "percentage of ontology enrichments found exclusively in the non-aligned set (columns "
     "``\\% enrich.\\ from non-aligned'')"),
    ("The value $\\tau{=}0.5$ reproduces the per-layer SVD-aligned counts in Table~1 of the main "
     "text (the pipeline actually used $\\tau{=}0.5$; the pipeline threshold is $\\tau{=}0.5$). "
     "Across the full range, $>98\\%$ of ontology enrichments live exclusively in the non-aligned "
     "set, at every threshold tested.",
     "At $\\tau{=}0.5$, the threshold used throughout, the counts equal the aligned counts in "
     "Table~1 of the main text. At every threshold at least 97.9\\% of ontology enrichments are "
     "found only in the non-aligned set (at least 99.0\\% for $\\tau \\geq 0.5$); single-axis "
     "alignment is low throughout, and the "
     "capacity-matched comparison in Table~\\ref{tab:svd_capacity} is the interpretive reference."),
    ("The co-activate/isolated column is weak evidence (modules cover 96--99.5\\% of all features "
     "so co-membership is nearly unavoidable) and is not diagnostic, because modules cover "
     "96--99.5\\% of all features; the tests in Table~S24 are the informative ones.",
     "The co-activate/isolated column is not diagnostic, because modules cover 96--99.5\\% of all "
     "features and co-membership is nearly unavoidable; the tests in "
     "Table~\\ref{tab:unannotated_new} are the informative ones."),
    ("with $|$effect$| > 0.5$; Pert\\%~ann",
     "with $|$effect$| > 0.5$, a screen without correction for multiple testing and distinct from "
     "the responding-feature criterion of the perturbation analysis; Pert\\%~ann"),
    (" The perturbation test does separate them: at layer 11 unannotated features are $\\sim$15$\\times$ "
     "more likely than annotated features to appear in a top-20 responding list, providing "
     "non-tautological evidence that a subset of unannotated features carry real "
     "perturbation-response signal.",
     " The perturbation screen does separate them: at layer 11 unannotated features are "
     "$\\sim$15$\\times$ more likely than annotated features to pass it, which marks them as "
     "candidates for perturbation-response signal rather than establishing it. \\#unann counts "
     "every feature without an ontology enrichment, dead features included."),
    # ragged columns so the cascade descriptions are not stretched or hyphenated
    ("\\begin{tabular}{lp{2.6cm}p{2.6cm}p{3.2cm}r}",
     "\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{2.6cm}"
     ">{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{3.4cm}r}"),
    # two-line header so the table fits the text block
    ("Layer & $N_\\text{feat}$ & Subsampled positions & $|E|$ (after thresh.) & Coact matrix (MB) "
     "& Peak RSS (MB) & Encode (s) & PMI (s) \\\\",
     "Layer & $N_\\text{feat}$ & \\shortstack{Subsampled\\\\positions} & "
     "\\shortstack{$|E|$ (after\\\\thresh.)} & \\shortstack{Coact\\\\matrix (MB)} & "
     "\\shortstack{Peak\\\\RSS (MB)} & \\shortstack{Encode\\\\(s)} & \\shortstack{PMI\\\\(s)} \\\\"),
]

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage[margin=1in]{geometry}
\usepackage{caption}
\usepackage[hidelinks]{hyperref}
\usepackage{float}

\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}

\title{\textbf{Supplementary Information}\\[6pt]
\large Sparse autoencoders reveal organized biological knowledge but minimal regulatory
logic in single-cell foundation models}
\author{Ihor Kendiukhov}
\date{}
"""


def extract_env(text, label, env="table"):
    pattern = re.compile(r"\\begin\{" + env + r"\}.*?\\end\{" + env + r"\}", re.S)
    for m in pattern.finditer(text):
        if f"\\label{{{label}}}" in m.group(0):
            return m.group(0)
    return None


def fixup(text):
    for old, new in FIXUPS:
        text = text.replace(old, new)
    return text


def main():
    source = SOURCE.read_text(encoding="utf-8") if SOURCE.exists() else ""
    blocks, missing, number = [], [], 0
    numbering = []

    for kind, key in ORDER:
        if kind == "gen":
            p = SUPP / key
            if not p.exists():
                missing.append(key)
                continue
            body = p.read_text(encoding="utf-8")
        else:
            body = extract_env(source, key)
            if body is None:
                missing.append(key)
                continue
            body = fixup(body)
        number += 1
        key = key[len("supp_"):-len(".tex")] if kind == "gen" else key.split(":", 1)[-1]
        numbering.append((f"tab-{key}", number))
        blocks.append(body.rstrip())

    fig_blocks = []
    for fig_i, (fname, caption, label) in enumerate(FIGURES, start=1):
        numbering.append((f"fig-{label.split(':', 1)[-1]}", fig_i))
    for fname, caption, label in FIGURES:
        fig_blocks.append("\n".join([
            r"\begin{figure}[htbp]\centering",
            r"\IfFileExists{figures/%s}{\includegraphics[width=\textwidth,height=0.8\textheight,"
            r"keepaspectratio]{figures/%s}}"
            % (fname, fname),
            r"{\fbox{\parbox[c][3cm][c]{0.9\textwidth}{\centering FIGURE PENDING: "
            r"\texttt{\detokenize{%s}}}}}" % fname,
            r"\caption{%s}" % caption,
            r"\label{%s}" % label,
            r"\end{figure}",
        ]))

    # Emit the key -> number mapping so the main text can cite items symbolically and can
    # never drift when the supplement is reordered or an item is added.
    macro_lines = [r"% generated by assemble_supp.py - do not edit",
                   r"\makeatletter",
                   r"\newcommand{\supref}[1]{%",
                   r"  \expandafter\ifx\csname suprefnum@#1\endcsname\relax",
                   r"    \textbf{??SUPP:#1??}%",
                   r"  \else\csname suprefnum@#1\endcsname\fi}",
                   r"\newcommand{\suptab}[1]{Supplementary Table~S\supref{tab-#1}}",
                   r"\newcommand{\supfig}[1]{Supplementary Fig.~S\supref{fig-#1}}"]
    for key, num in numbering:
        macro_lines.append(r"\expandafter\def\csname suprefnum@%s\endcsname{%d}" % (key, num))
    macro_lines.append(r"\makeatother")
    (HERE / "sections" / "supp_numbers.tex").write_text(
        "\n".join(macro_lines) + "\n", encoding="utf-8")
    print(f"  wrote sections/supp_numbers.tex with {len(numbering)} entries")

    doc = "\n\n".join([
        PREAMBLE,
        r"\begin{document}",
        r"\maketitle",
        r"\section*{Supplementary Tables}",
        "\n\n".join(blocks),
        r"\clearpage",
        r"\section*{Supplementary Figures}",
        "\n\n".join(fig_blocks),
        r"\end{document}",
        "",
    ])
    (HERE / "supplementary.tex").write_text(doc, encoding="utf-8")
    print(f"  wrote supplementary.tex with {number} tables and {len(fig_blocks)} figures")
    if missing:
        print(f"  pending ({len(missing)}): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
