"""
Build the Overleaf uploads of the manuscript (Overleaf: New Project > Upload Project):

  paper/overleaf_upload.zip        the 10-page TNNLS version (paper/manuscript): main text and supplement
  paper/overleaf_full_upload.zip   the full version without page limit (paper/manuscript_full)

Each contains the .tex sources, refs.bib, a README and the figure PDFs the text includes, in figures/.
On Overleaf: compiler pdfLaTeX, main document main.tex (for the supplement of the 10-page version, switch the
main document to supplement.tex; its latexmkrc builds main.tex first).

    python paper/make_overleaf_zip.py
"""

import re
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
FIG = PAPER / "figures_pub"
COMMENT = re.compile(r"(?<!\\)%.*")
VERSIONS = {  # zip: (folder, top-level files, folders whose .tex files are included)
    "overleaf_upload.zip": ("manuscript", ["main.tex", "supplement.tex", "refs.bib", "latexmkrc", "README.md"],
                            ["sections"]),
    "overleaf_full_upload.zip": ("manuscript_full", ["main.tex", "refs.bib", "README.md"], ["sections", "tables"]),
}


def build(zip_name, folder, top, subdirs):
    ms = PAPER / folder
    files = [ms / n for n in top] + [f for d in subdirs for f in sorted((ms / d).glob("*.tex"))]
    tex = "\n".join(COMMENT.sub("", f.read_text(encoding="utf-8")) for f in files if f.suffix == ".tex")
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    with zipfile.ZipFile(PAPER / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ms).as_posix())
        for name in figs:
            z.write(FIG / f"{name}.pdf", f"figures/{name}.pdf")
    print(f"{PAPER / zip_name}: {len(files)} source files, {len(figs)} figures")


def main():
    for zip_name, (folder, top, subdirs) in VERSIONS.items():
        build(zip_name, folder, top, subdirs)


if __name__ == "__main__":
    main()
