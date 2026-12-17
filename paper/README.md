# arXiv preprint materials

The self-contained LaTeX file in `corridor/main.tex` is a development-stage methods and results draft. It is intended for integration into the final paper after scientific and author review. There is no public submission.

From the project root, the following commands rebuild the draft using its included tables and images.

```bash
cd paper/corridor
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

To refresh the table formatting from the unmodified Modal aggregate export, first extract the results archive. From the project root run `python paper/tables.py PATH_TO_EXTRACTED_RESULTS/results`. This command formats the values already in `performance.csv` and `geometry.csv`. The figures are copies of the Modal-generated PNGs. Their editable SVG versions are in the same results directory. A clean source bundle contains the three TeX files and both PNGs in a single directory.

Before external submission use the [preprint plan](../docs/JOURNAL_PLAN.md). Retain the distinction between project-based development evaluation, the earlier spatial study and any future independent evaluation.
