# Build the paper. Numbers, tables and figures come from `python -m analysis` (run in the repository root).
all: adam.pdf ../figures/loop.png

adam.pdf: adam.tex loop.tex references.bib generated/numbers.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error adam.tex

../figures/loop.png: loop.tex loop-standalone.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error loop-standalone.tex
	cp loop-standalone.pdf ../figures/loop.pdf
	pdftocairo -png -r 300 -singlefile loop-standalone.pdf ../figures/loop

generated/numbers.tex:
	cd .. && python -m analysis --no-figures

# A self-contained source bundle for arXiv (pdflatex; no CJK support needed).
arxiv: adam.pdf
	rm -rf arxiv && mkdir -p arxiv/figures arxiv/generated
	cp adam.tex loop.tex adam.bbl arxiv/
	cp generated/*.tex arxiv/generated/
	cp ../figures/cohort_needs.pdf ../figures/cohort_body.pdf ../figures/bench_says.pdf ../figures/bench_form.pdf ../figures/bench_after.pdf ../figures/stimuli_zh.pdf arxiv/figures/
	tar -czf adam-arxiv.tar.gz -C arxiv .

clean:
	latexmk -C adam.tex; latexmk -C loop-standalone.tex; rm -rf arxiv adam-arxiv.tar.gz

.PHONY: all arxiv clean
