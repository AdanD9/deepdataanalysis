# Reproduce the Quarto publications

Run these commands from this directory with Quarto 1.11.9 and Python 3.15.2.

```sh
python -m pip install -r requirements.txt
quarto render
```

The first render downloads the original datasets and checks each file against its SHA-256 hash. Later renders reuse the verified files in `.data/`. Set `PORTFOLIO_RESEARCH_DATA` to use a different cache directory. Raw datasets are retrieved from their publishers and are excluded from the repository.

The five `.qmd` files execute the Python analyses in `studies/`. The HTML, shared assets, and report figures are written to `_site/`. The published copy lives in `research/` at the repository root.
