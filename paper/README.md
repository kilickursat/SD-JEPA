# arXiv preprint for author review

The current manuscript is [preprint/main.tex](preprint/main.tex). Its title is *Updating bedrock uncertainty with one more borehole*. The earlier corridor-only draft in this repository is historical. Use the complete preprint directory for the current version.

## Rebuild the paper

Extract the supplied LaTeX ZIP in an empty directory and run the following commands there. When using the project repository, first change into `paper/preprint`.

~~~bash
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
~~~

The archive contains the main file, six generated tables, the local figure panels and the compiled bibliography. It requires no remote data, Python, external paths or shell escape. A disabled epstopdf warning is harmless because all figure panels are PNGs.

To regenerate table fragments from the complete research ZIP, extract it, open the project source folder and run the following command.

~~~bash
python paper/preprint_tables.py ../results/study ../results/residual/results ../results/world/score
~~~

The figures include the original development studies, the independent transfer study and the PyVista scenes. See the [joint model report](../docs/world/RUN_REPORT.md) and the [citation audit](CITATION_AUDIT.md). The main source uses a standard 11 pt LaTeX article with Computer Modern and embedded Type 1 fonts. See the [run inventory](../docs/phase5/REPRODUCE.md) and the [manuscript plan](../docs/JOURNAL_PLAN.md). The manuscript separates the earlier one-time geographic evaluation from the subsequent exploratory correction.

## Before public submission

* Confirm the author line, email, contribution statement, disclosures, data rights and conclusions. The earlier geographic test has been used. The Norwegian transfer set has also been examined. Subsequent changes require fresh data for a new independent comparison.
* Check the [subject taxonomy](https://arxiv.org/category_taxonomy) for the most appropriate audience. Geophysics (physics.geo-ph) is a candidate for author consideration. Verify account access and any endorsement requirements using the [submission guide](https://info.arxiv.org/help/submit/index.html).
* Choose the distribution license and review the [TeX guidance](https://info.arxiv.org/help/submit_tex.html). Use the LaTeX source bundle for processing. Inspect the arXiv-generated PDF and metadata before final approval. The larger private research ZIP contains the author's contact details and run information and is intended for personal use.

This draft has no arXiv identifier. No submission, license selection or publication has occurred.
