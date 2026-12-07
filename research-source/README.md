# Reproduce the research projects

Install the dependencies from this directory with Python 3.15.2.

```sh
python -m pip install -r requirements.txt
```

Open a `.qmd` file in RStudio and select **Render**. The first render downloads the original datasets and checks each file against its SHA-256 hash. Later renders reuse the verified files in `.data/`. Set `PORTFOLIO_RESEARCH_DATA` to use a different cache directory. The analyses retrieve the raw data from the original publishers.

The report documents execute the Python analyses in `studies/`. The HTML, shared assets, and report figures are written to `_site/`. The published copy lives in `research/` at the repository root.

Run `python additional_projects.py` after editing the studies defined there to regenerate their report documents.

Run `python build_companions.py` from this directory to regenerate the companion pages and their aggregate chart data in `../math/`.
