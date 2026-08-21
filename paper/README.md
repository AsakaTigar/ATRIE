# ATRIE paper source

This directory contains the versioned manuscript artifact for ATRIE. The LaTeX source is organized around `main.tex`, section files under `sections/`, the bibliography in `refs.bib`, and local figure assets.

## Build

Install a TeX distribution that provides the ACM `acmart` class, `latexmk`, and BibTeX. From this directory, run:

```bash
latexmk -pdf main.tex
```

For a clean rebuild, run:

```bash
latexmk -C
latexmk -pdf main.tex
```

The versioned `main.pdf` is the repository's compiled manuscript artifact. Build by-products such as `main.aux`, `main.bbl`, `main.log`, and `main.out` are intentionally ignored because they can be regenerated from the tracked source.

## Source map

| Path | Purpose |
|---|---|
| `main.tex` | ACM ICMR document entry point and metadata |
| `sections/` | Introduction, related work, method, experiments, ablation, discussion, and conclusion |
| `refs.bib` | BibTeX bibliography database |
| `*.png`, `*.pdf` | Figures, diagrams, and manuscript visual assets |
| `main.pdf` | Versioned compiled manuscript |

## Maintenance checklist

Before publishing a new manuscript PDF, rebuild from a clean working tree and confirm that all citations, figure paths, author metadata, and conference metadata match the intended release. Commit source, figures, bibliography, and the final PDF together; do not commit temporary LaTeX by-products.
