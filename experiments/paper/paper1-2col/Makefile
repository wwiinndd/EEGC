# Build the standalone two-column paper.
# Requirements: pdflatex + bibtex (TeX Live/MiKTeX).
all:
	pdflatex -interaction=nonstopmode -halt-on-error main-2col.tex
	bibtex main-2col
	pdflatex -interaction=nonstopmode -halt-on-error main-2col.tex
	pdflatex -interaction=nonstopmode -halt-on-error main-2col.tex

clean:
	rm -f main-2col.aux main-2col.bbl main-2col.blg main-2col.log main-2col.out main-2col.toc
