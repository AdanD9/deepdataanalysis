# Run and deploy the portfolio projects

From this directory, install the pinned dependencies with Python 3.15.2.

```sh
python -m pip install -r requirements.txt
python -m portfolio_pipeline list
python -m portfolio_pipeline run football-elo-predictions --output ./runs
```

The last command prints the release directory. Use that path in place of `RUN_DIR` below. Use `run all` to build every portfolio project.

## Verify an analysis release

```sh
python -m portfolio_pipeline verify "RUN_DIR"
python -m portfolio_pipeline serve "RUN_DIR" --port 8000
```

The batch service exposes these read-only routes on localhost.

| Route | Contents |
| --- | --- |
| `/manifest.json` | Format version, release ID, input snapshots, software versions, and artifact checksums |
| `/summary.json` | All result tables, evaluation counts, and chart values |
| `/results.csv` | The primary result table for downstream jobs |

The release ID is derived from the manifest. A rerun with the same inputs and byte-identical outputs resolves to the same verified release directory. Each run stages its files and checks the manifest before publishing the directory. Build different projects independently or run them together. To refresh a dataset deliberately, update its snapshot and SHA-256 in `studies/shared.py` and rerun the affected project.

The public case-study pages provide downloadable analysis bundles. Extract one with `python -m zipfile -e release.zip ./downloaded-run`, then use `./downloaded-run` as the release directory. Any static host can publish the manifest, JSON, and CSV as files. Use the local service to inspect the same verified release during development.

## Score a CSV with a released model

Supervised projects marked **Score a new CSV** include a fitted estimator, `model.json` listing the input types, and `sample-input.csv` built from training-column medians and modes.

```sh
python -m portfolio_pipeline run pitcher-strikeout-forecast --output ./runs
python -m portfolio_pipeline score "RUN_DIR" "RUN_DIR/sample-input.csv" --output predictions.csv
```

Use a model from a release you built or the corresponding published portfolio bundle. Use the model's pinned scikit-learn version. The feature CSV must include the named columns with one row per case. Blank features use the fitted imputer. Other numeric values must be finite. The scoring file contains the source row number and its probability or numeric estimate. The serialized estimator is the preset regularized fit trained on the fit split, while the evidence tables also compare the other candidates.

## Deploy a browser project

```sh
python -m portfolio_pipeline run dice-roll-lab --output ./runs
python -m portfolio_pipeline verify "RUN_DIR"
python -m zipfile -e "RUN_DIR/browser.zip" ./site
python -m http.server 8000 --directory ./site
```

Open `http://localhost:8000/` to check the package. Upload the contents of `./site` to a static web host and use its `index.html` as the entry point. The ZIP includes the demo page, its scripts and styles, and any math page it links to.

## Rebuild the galleries

```sh
python -m portfolio_pipeline run all --output ./runs
python build_topic_site.py ./runs
```

The site builder verifies each release, regenerates topic and project pages, and stages the public downloads and chart thumbnails in `../projects/`. It reuses the saved browser thumbnails. Pass `--previews DIRECTORY` with PNGs named by demo ID to refresh them. The homepage and topic galleries remain browsable on a static host.

## Reproduce the original reports

Open a `.qmd` file in RStudio and select **Render**. The first render downloads each pinned dataset and checks its SHA-256. Later renders reuse the verified files in `.data/`. Set `PORTFOLIO_RESEARCH_DATA` to use a different cache directory.

The reports execute Python analyses in `studies/`. The rendered files go to `_site/`, and the published copy lives in `research/` at the repository root. Run `python additional_projects.py` after editing the studies defined there, and run `python build_companions.py` to regenerate the original interactive math pages and their aggregate chart data.
