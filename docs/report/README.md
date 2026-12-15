# Report source

LaTeX source of [`docs/report.pdf`](../report.pdf), in the same IEEE one-column template as our Project 1 report.

```bash
cd docs/report
tectonic main.tex    # or: xelatex main && bibtex main && xelatex main && xelatex main
cp main.pdf ../report.pdf
```

`figures/*.pdf` are written by `python -m src.report project2_data runs <scratch>/report.pdf ...`, which reads the full `runs/` directory (not committed). Every number in `main.tex` comes from that script's logged results.
