.PHONY: all english chinese
all: english chinese
english:
	latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex
chinese:
	latexmk -xelatex -halt-on-error -interaction=nonstopmode main_zh.tex
