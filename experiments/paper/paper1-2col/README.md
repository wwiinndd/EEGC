# Paper 1 — two-column version

Standalone source for the two-column version of the paper.

## Build

Requirements: `pdflatex` and `bibtex` (TeX Live or MiKTeX).

```bash
make
```

or manually:

```bash
pdflatex main-2col.tex
bibtex main-2col
pdflatex main-2col.tex
pdflatex main-2col.tex
```

Output: `main-2col.pdf`.

## Contents

- `main-2col.tex` — master file
- `sections/` — abstract, introduction, related work, method, experiments, conclusion, appendix
- `tables/` — table source files
- `img/` — figures
- `bib/refs.bib` — bibliography
- `styles/macros.tex` — shared macros

The current layout keeps all tables full-width (`table*`) so the original wide tables do not overflow in two columns. Figures remain in their original single-column widths; adjust them per figure as needed.
