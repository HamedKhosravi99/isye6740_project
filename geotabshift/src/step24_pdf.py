"""Render the manuscript and the results report to PDF via pandoc + xelatex.

The generated Markdown carries very wide tables (the leakage report has ten
numeric columns), so the LaTeX pass sets them landscape-friendly, shrinks table
type and lets long tables break across pages.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import warnings
from pathlib import Path

import pypandoc

from common import FIGURES, ROOT

warnings.filterwarnings("ignore")

HEADER = r"""
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{caption}
\usepackage[table]{xcolor}
\usepackage{geometry}
\geometry{a4paper,margin=2.0cm}
\usepackage{microtype}
\usepackage{sectsty}
\allsectionsfont{\sffamily}
% the widest tables here are result dumps; make them fit rather than overflow
\AtBeginEnvironment{longtable}{\scriptsize\setlength{\tabcolsep}{3pt}}
\AtBeginEnvironment{tabular}{\scriptsize\setlength{\tabcolsep}{3pt}}
\setlength{\LTleft}{0pt}
\setlength{\LTright}{0pt}
\usepackage{etoolbox}
\usepackage{graphicx}
\usepackage[export]{adjustbox}
% long identifiers like observed_official_web_presence cannot be hyphenated
% inside \texttt by default and run past the margin
\usepackage[htt]{hyphenat}
\sloppy
\emergencystretch=3em
% never let a figure overrun the text height
\setkeys{Gin}{keepaspectratio,width=\linewidth,totalheight=0.82\textheight}
\usepackage{float}
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\sffamily GeoTabShift}
\fancyhead[R]{\footnotesize\sffamily\thepage}
\renewcommand{\headrulewidth}{0.2pt}
"""


def build(src_md: Path, out_pdf: Path, title: str, subtitle: str = "") -> bool:
    hdr = ROOT / "paper" / "_header.tex"
    hdr.parent.mkdir(parents=True, exist_ok=True)
    hdr.write_text(HEADER)

    meta = ["-V", "documentclass=article",
            "-V", "fontsize=10pt",
            "-V", "colorlinks=true",
            "-V", "linkcolor=NavyBlue",
            "-V", "urlcolor=NavyBlue",
            "-V", f"title={title}",
            "-V", "date=",
            "--toc", "--toc-depth=2",
            # the generated headings already carry their own section numbers
            # ("## 7. Main results"), so LaTeX numbering would stack a second
            # scheme on top of them
            "-H", str(hdr),
            "--pdf-engine=xelatex",
            f"--resource-path={ROOT}:{FIGURES}"]
    if subtitle:
        meta += ["-V", f"subtitle={subtitle}"]
    try:
        pypandoc.convert_file(str(src_md), "pdf", outputfile=str(out_pdf),
                              format="markdown+pipe_tables+tex_math_dollars",
                              extra_args=meta)
        return out_pdf.exists()
    except Exception as e:
        print(f"  FAILED {out_pdf.name}: {str(e)[:600]}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    jobs = [
        (ROOT / "paper" / "GeoTabShift_CRISPDM_Report.md",
         ROOT / "paper" / "GeoTabShift_CRISPDM_Report.pdf",
         "GeoTabShift --- CRISP-DM Project Report",
         "Stress-testing tabular foundation models under geographic, "
         "missingness and domain shift"),
        (ROOT / "paper" / "geotabshift_draft.md",
         ROOT / "paper" / "geotabshift_draft.pdf",
         "Stress-Testing Tabular Foundation Models Under Geographic, "
         "Missingness and Domain Shift",
         "A leakage-controlled, country-held-out benchmark on the global "
         "local-government web census"),
        (ROOT / "RESULTS_REPORT.md", ROOT / "paper" / "RESULTS_REPORT.pdf",
         "GeoTabShift --- Results Report", ""),
        (ROOT / "LEAKAGE_AUDIT.md", ROOT / "paper" / "LEAKAGE_AUDIT.pdf",
         "GeoTabShift --- Leakage Audit Certificate", ""),
    ]
    ok = 0
    for src, out, title, sub in jobs:
        if args.only and args.only not in src.name:
            continue
        if not src.exists():
            print(f"  skip (missing): {src.name}")
            continue
        print(f"building {out.name} from {src.name}", flush=True)
        if build(src, out, title, sub):
            print(f"  ok  {out.relative_to(ROOT)}  "
                  f"({out.stat().st_size / 1e6:.2f} MB)")
            ok += 1
    print(f"\n{ok} PDF(s) written to paper/")


if __name__ == "__main__":
    main()
