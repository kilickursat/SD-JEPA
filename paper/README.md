# arXiv preprint for author review

The current manuscript is [preprint/main.tex](preprint/main.tex). Its title is *Bedrock prediction from sparse boreholes with spatial joint-embedding learning*. The earlier corridor-only draft in this repository is historical. Use the complete preprint directory for the current version.

## Rebuild the paper

Extract the supplied LaTeX ZIP in an empty directory and run the following commands there. When using the project repository, first change into `paper/preprint`.

~~~bash
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
~~~

The archive contains the main file, four generated tables, two figures and the compiled bibliography. It requires no remote data, Python, external paths or shell escape. A disabled epstopdf warning is harmless because both figures are PNGs.

To regenerate table fragments from the complete research ZIP, extract it, open the project source folder and run the following command.

~~~bash
python paper/preprint_tables.py ../results/study ../results/residual/results
~~~

The figures came from the Phase 4 and residual aggregate exports. See the [run inventory](../docs/phase5/REPRODUCE.md) and the [manuscript plan](../docs/JOURNAL_PLAN.md). The manuscript separates the earlier one-time geographic evaluation from the subsequent exploratory correction.

## Before public submission

* Confirm the author line, email, contribution statement, disclosures, data rights and conclusions. The earlier geographic test has been used. The residual extension requires fresh data before any independent superiority claim.
* Check the [subject taxonomy](https://arxiv.org/category_taxonomy) for the most appropriate audience. Geophysics (physics.geo-ph) is a candidate for author consideration. Verify account access and any endorsement requirements using the [submission guide](https://info.arxiv.org/help/submit/index.html).
* Choose the distribution license and review the [TeX guidance](https://info.arxiv.org/help/submit_tex.html). Use the LaTeX source bundle for processing. Inspect the arXiv-generated PDF and metadata before final approval. The larger private research ZIP contains the author's contact details and run information and is intended for personal use.

This draft has no arXiv identifier. No submission, license selection or publication has occurred.
