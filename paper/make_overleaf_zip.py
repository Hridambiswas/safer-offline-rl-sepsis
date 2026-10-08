"""
Build the Overleaf upload of the manuscript: paper/overleaf_upload.zip (Overleaf: New Project > Upload Project).

Contents: main.tex, supplement.tex, sections/*.tex, refs.bib, latexmkrc, README.md and the figure PDFs the
text includes, in figures/. On Overleaf: compiler pdfLaTeX, main document main.tex; switch the main document
to supplement.tex for the supplementary material.

    python paper/make_overleaf_zip.py
"""

import re
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
MS, FIG = PAPER / "manuscript", PAPER / "figures_pub"
OUT = PAPER / "overleaf_upload.zip"
COMMENT = re.compile(r"(?<!\\)%.*")


def main():
    files = ([MS / n for n in ("main.tex", "supplement.tex", "refs.bib", "latexmkrc", "README.md")]
             + sorted((MS / "sections").glob("*.tex")))
    tex = "\n".join(COMMENT.sub("", f.read_text(encoding="utf-8")) for f in files if f.suffix == ".tex")
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(MS).as_posix())
        for name in figs:
            z.write(FIG / f"{name}.pdf", f"figures/{name}.pdf")
    print(f"{OUT}: {len(files)} source files, {len(figs)} figures")


if __name__ == "__main__":
    main()
