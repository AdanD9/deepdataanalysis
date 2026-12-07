"""Build the topic galleries and deployment pages from verified pipeline releases."""

import argparse
from html import escape
import json
from pathlib import Path
import re
from shutil import copyfile
from textwrap import shorten
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageOps

from build_companions import math_html
from portfolio_pipeline.artifacts import ROOT, read_json, verify_bundle
from portfolio_pipeline.catalog import PROJECTS, TOPICS

PUBLIC = ROOT / "projects"
REPO = "https://github.com/AdanD9/deepdataanalysis"
CODE = f"{REPO}/blob/main/research-source"

FORMULAS = {
    "mae": ("Absolute forecast error", r"\operatorname{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|",
            "The loss is measured in the same units as the outcome, and high and low misses count equally."),
    "brier": ("Probability error", r"\operatorname{Brier}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2",
              "The binary label is zero or one. Confident predictions in the wrong direction incur larger errors."),
    "variance": ("Variance of a fixed allocation", r"\sigma_p^2=w^\top\Sigma w,\quad \sum_i w_i=1",
                 "Weights interact through the covariance matrix. A mix can have lower variance even if some holdings are volatile."),
    "real_rate": ("Approximate realized real rate", r"r_t\approx i_t-100\left(\frac{\mathrm{CPI}_t}{\mathrm{CPI}_{t-4}}-1\right)",
                  "Quarterly rates are compared with inflation over the preceding four quarters."),
    "shrink": ("Shrunken batting average", r"\tilde p=\frac{H+\lambda p_0}{AB+\lambda}",
               "The historical prior gets less weight as a hitter’s observed at-bats accumulate."),
    "runs": ("Expected win share from run totals", r"\hat w=\frac{R^\gamma}{R^\gamma+RA^\gamma}",
             "The exponent controls how quickly a difference in run scoring translates into a gap in expected wins."),
    "paired": ("Mean paired change", r"\overline{\Delta}=\frac{1}{n}\sum_i(y_{i,\mathrm{later}}-y_{i,\mathrm{earlier}})",
               "Subtract within each person, animal, or player first. Then summarize those changes across the group."),
    "fraction": ("Observed proportion", r"\hat p=\frac{\text{count meeting the condition}}{\text{eligible observations}}",
                 "The denominator defines the comparison. The report displays it alongside the measured proportion."),
    "elo": ("Expected home score and rating update", r"p=\frac{1}{1+10^{(R_a-R_h-60)/400}},\qquad R_h'=R_h+K(s-p)",
            "The pregame rating difference determines the expected score. An unexpectedly good result raises the home rating."),
    "recall": ("Recall among true members of a class", r"\operatorname{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}",
               "Recall answers what fraction of the actual class the model found."),
    "ols": ("Least-squares coefficient estimate", r"\hat\beta=\arg\min_{\beta}\sum_i(y_i-x_i^\top\beta)^2",
            "Coefficients describe how fitted outcomes vary with the inputs included in the specific comparison."),
    "poisson": ("Poisson mean as a function of inputs", r"\mathbb E[Y\mid X=x]=\lambda(x)=\exp(x^\top\beta)",
                "The exponential gives a positive expected count, including when many observed counts are zero."),
    "seasonal": ("Departure from an annual baseline", r"a_{ym}=C_{ym}-\frac{1}{12}\sum_{m'=1}^{12}C_{ym'}",
                 "Removing the year’s average makes the typical rise and fall within a year easier to compare."),
    "ar": ("One-step anomaly forecast", r"\hat a_t=\alpha+\rho a_{t-1}",
           "The model predicts this month’s deviation using last month’s known deviation from its own climatology."),
    "coverage": ("Empirical interval coverage", r"\widehat C=\frac{1}{n}\sum_i\mathbf{1}\{L_i\le y_i\le U_i\}",
                 "A band counts as a hit when the recorded demand lies between its endpoints."),
    "hhi": ("Effective number of destinations", r"N_{\mathrm{eff}}=\frac{1}{\sum_j s_j^2}",
            "Even route shares give the highest effective count. One dominant route lowers the effective count."),
    "ap": ("Average precision", r"\operatorname{AP}=\sum_j(R_j-R_{j-1})P_j",
           "Precision is averaged over increments in recall as the ranked candidates are considered."),
    "lift": ("Basket co-occurrence lift", r"\operatorname{lift}(A,B)=\frac{P(A\cap B)}{P(A)P(B)}",
             "A lift above one indicates that the two products are bought together more often than under independent purchasing."),
    "effective_n": ("Effective sample size for weighted controls", r"n_{\mathrm{eff}}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}",
                    "When a few records carry a lot of weight, the effective sample is much smaller than the headcount."),
    "decomposition": ("Exact change in a weighted average", r"\Delta\bar y=\sum_i\bar w_i(y_{i1}-y_{i0})+\sum_i\bar y_i(w_{i1}-w_{i0})",
                      "The first term changes outcomes at common weights. The second changes composition at common outcomes."),
    "normalization": ("Relative yield inside one trial block", r"r_{vi}=100\,\frac{Y_{vi}}{\frac{1}{V}\sum_{v'}Y_{v'i}}",
                      "A relative yield of 100% equals the average of the varieties planted in the same trial."),
    "dice": ("Probability of a total from fair dice", r"P(S_n=s)=\frac{C_n(s)}{6^n},\qquad C_n(s)=\sum_{k=1}^6 C_{n-1}(s-k)",
             "Count possible totals one die at a time. The denominator counts all equally likely outcomes."),
    "iqr": ("Interquartile fences", r"L=Q_1-1.5(Q_3-Q_1),\qquad U=Q_3+1.5(Q_3-Q_1)",
            "The fence width grows with the middle half of the observed values."),
    "bayes": ("Beta–Binomial posterior", r"p\mid s,n\sim\operatorname{Beta}(\alpha+s,\beta+n-s)",
              "Successes add to the first shape parameter. Failures add to the second."),
    "precision": ("Precision at a fixed prevalence", r"\operatorname{Precision}=\frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR}+(1-\pi)\,\mathrm{FPR}}",
                  "Expected true alerts and false alerts depend on how common the positive cases are."),
}

OUTCOME_NAMES = {"fit_rows": "Fit rows", "test_rows": "Held-out rows", "test_hours": "Evaluation hours",
                 "fit_months": "Fit months", "test_months": "Held-out months"}


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path != ROOT / "index.html":
        content = "\n".join(line.rstrip() for line in content.splitlines()) + "\n"
    path.write_text(content, encoding="utf-8", newline="\n")


def page(title, description, content, *, scripts="", attributes=""):
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="{escape(description)}">
  <title>{escape(title)} | Adan D9</title>
  <link rel="stylesheet" href="../assets/gallery.css">
  {scripts}
</head>
<body class="gallery-page"{attributes}>
{content}
</body>
</html>
"""


def navigation(topic=None):
    crumb = f'<li><a href="../{topic.key}/">{escape(topic.title)}</a></li>' if topic else ""
    return f"""<nav class="portfolio-nav portfolio-frame" aria-label="Portfolio navigation">
    <a class="portfolio-name" href="../../index.html">Adan D9</a>
    <ol><li><a href="../../index.html#projects">All categories</a></li>{crumb}</ol>
  </nav>"""


def topic_gallery(topic, entries):
    filters = ""
    scripts = ""
    if any(project.browser for project in entries):
        scripts = '<script defer src="../assets/gallery.js"></script>'
        filters = """
    <div class="gallery-filters" data-gallery-filters hidden role="group" aria-label="Filter this category">
      <button type="button" value="all" aria-controls="project-grid" aria-pressed="true">All</button>
      <button type="button" value="research" aria-controls="project-grid" aria-pressed="false">Research projects</button>
      <button type="button" value="demo" aria-controls="project-grid" aria-pressed="false">Interactive demos</button>
    </div>
    <p class="visually-hidden" id="filter-status" role="status"></p>"""
    cards = "\n".join(
        f'      <a class="project-card" data-project-type="{"demo" if project.browser else "research"}" '
        f'href="../pipelines/{project.slug}.html">\n'
        f'        <img src="../assets/thumbnails/{project.slug}.webp" alt="" loading="lazy" width="720" height="416">\n'
        f'        <h2>{escape(project.title)} <span aria-hidden="true">→</span></h2>\n      </a>'
        for project in entries
    )
    content = f"""  {navigation()}
  <main class="topic-main portfolio-frame">
    <header class="topic-banner">
      <img src="../assets/covers/{topic.key}.webp" alt="" width="1080" height="720" fetchpriority="high">
      <div><h1>{escape(topic.title)}</h1><p>{escape(topic.description)}</p></div>
    </header>{filters}
    <div class="project-grid" id="project-grid">
{cards}
    </div>
  </main>"""
    return page(topic.title, topic.description, content, scripts=scripts)


def homepage():
    path = ROOT / "index.html"
    source = path.read_text(encoding="utf-8")
    cards = "\n".join(
        f'                <a class="topic-card" href="projects/{topic.key}/">\n'
        f'                    <img src="projects/assets/covers/{topic.key}.webp" alt="" loading="lazy" width="1080" height="720">\n'
        f'                    <h3>{escape(topic.title)} <span class="card-arrow" aria-hidden="true">→</span></h3>\n'
        f'                </a>'
        for topic in TOPICS
    )
    start = source.index("    <!-- Projects Section -->")
    end = source.index("    <!-- Breast Cancer Project Modal -->", start)
    source = source[:start] + f"""    <!-- Projects Section -->
    <section id="projects" aria-labelledby="projects-heading">
        <div class="container">
            <h2 id="projects-heading" tabindex="-1">Projects</h2>
            <div class="topic-grid" id="mini-projects">
{cards}
            </div>
        </div>
    </section>

""" + source[end:]
    if "projects/assets/gallery.css" not in source:
        source = source.replace("    <style>", '    <link rel="stylesheet" href="projects/assets/gallery.css">\n    <style>', 1)
        start = source.index("        .project-filters {")
        end = source.index("        .case-table-scroll", start)
        source = source[:start] + source[end:]
        source = re.sub(r"            \.projects-grid \{\n.*?\n            \}\n\n", "", source, count=1, flags=re.S)
        source = source.replace("        const studyLink = document.querySelector('[aria-haspopup=\"dialog\"]');\n", "")
        start = source.index("        const filters = document.querySelector('.project-filters');")
        end = source.index("        function openStudy()", start)
        source = source[:start] + source[end:]
        start = source.index("        studyLink.addEventListener")
        end = source.index("        study.querySelector('.close')", start)
        source = source[:start] + source[end:]
        source = source.replace("studyLink.focus({ preventScroll: true });",
                                "document.querySelector('#projects-heading').focus({ preventScroll: true });")
    write(path, source)


def cell(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        if value and abs(value) < 0.001:
            return f"{value:.2g}"
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return escape(str(value))


def table_html(title, headers, values):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    rows = "\n".join("          <tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in values)
    return f"""<div class="evidence-table" role="region" aria-label="{escape(title)}" tabindex="0">
        <table><thead><tr>{head}</tr></thead>
        <tbody>
{rows}
        </tbody></table>
      </div>"""


def evidence_tables(tables, slug):
    blocks = []
    for index, table in enumerate(tables):
        title = table["title"]
        values = table["rows"]
        rows = [[cell(row[key]) for key in table["columns"]] for row in values[:15]]
        link = (f'<p class="key-note"><a href="../releases/{slug}/summary.json">Download all {len(values):,} rows as JSON</a></p>'
                if len(values) > 15 else "")
        blocks.append(f'<details{" open" if index == 0 else ""}><summary>{escape(title)}</summary>\n'
                      f'{table_html(title, table["columns"], rows)}{link}\n      </details>')
    return "\n      ".join(blocks)


def plot_panel(views, title, slug):
    data = json.dumps([view["spec"] for view in views], ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    options = "".join(f'<option value="{index}">{escape(view["title"])}</option>' for index, view in enumerate(views))
    choices = f'<div class="plot-controls"><label for="view">Plot <select id="view">{options}</select></label></div>' if len(views) > 1 else ""
    return f"""<div class="plot-panel" hidden>
        {choices}
        <figure>
          <canvas id="plot" role="img" aria-label="{escape(title)} chart" aria-describedby="plot-result"></canvas>
          <ul id="plot-legend" class="legend" aria-label="Plot legend"></ul>
        </figure>
        <p class="result" id="plot-result" aria-live="polite"></p>
        <details id="plot-table"><summary>View chart values</summary>
          <div class="evidence-table" role="region" aria-label="Chart values" tabindex="0"><table></table></div>
        </details>
      </div>
      <noscript><figure class="demo-preview"><img src="../assets/thumbnails/{slug}.webp" alt="{escape(views[0]['title'])}" width="720" height="416"></figure></noscript>
      <script id="case-charts" type="application/json">{data}</script>"""


def source_table(project, manifest):
    rows = []
    for item in manifest["inputs"]:
        name = escape(item["file"])
        link = f'<a href="{escape(item["url"])}">{name}</a>' if item.get("url") else name
        quantity = f"{item['rows']:,} records" if "rows" in item else f"{item['bytes']:,} bytes" if "bytes" in item else "Web asset"
        rows.append([link, quantity, f'<code>{escape(item["sha256"][:16])}…</code>'])
    return table_html("Input fingerprints", ["Input", "Size", "SHA-256 prefix"], rows)


def primary_actions(project):
    links = []
    if project.entry:
        label = "Open interactive demo" if project.browser else "Read the original study"
        links.append(f'<a class="primary-action" href="../../{project.entry}">{label}</a>')
    if project.companion:
        links.append(f'<a href="../../{project.companion}">Math &amp; interactive plots</a>')
    return f'<div class="case-actions">{"".join(links)}</div>' if links else ""


def stages(project, summary):
    publish = ("Build a browser ZIP with its own start page, dependency files, and verified archive listing."
               if project.browser else "Write the primary results CSV, the full evidence JSON, and a checksum manifest.")
    if summary.get("model"):
        publish += f" Export the fitted {summary['model']['model'].lower()} pipeline and its feature schema for batch scoring."
    items = [("Input", project.source_label), ("Prepare", project.prepare), ("Evaluate", project.assess), ("Release", publish)]
    return "\n".join(f'        <li><h3>{name}</h3><p>{escape(detail)}</p></li>' for name, detail in items)


def deployment(project, summary):
    build = f"python -m portfolio_pipeline run {project.slug} --output ./runs"
    archive = "browser.zip" if project.browser else "release.zip"
    link = f'<a class="primary-action" href="../releases/{project.slug}/{archive}" download>Download {"browser package" if project.browser else "release bundle"}</a>'
    starter = (f'<p>Run from <a href="{REPO}/tree/main/research-source">the research-source folder</a>. '
               f'Use the emitted directory in place of <code>RUN_DIR</code>.</p>\n'
               f'      <pre tabindex="0" role="region" aria-label="Build and verify commands"><code>'
               f'{escape(build)}\npython -m portfolio_pipeline verify "RUN_DIR"</code></pre>')
    if project.browser:
        commands = """<p>Extract the browser package into a web root. Its start page links to the demo. You can test the extracted files locally before publishing.</p>
      <pre tabindex="0" role="region" aria-label="Static web deployment commands"><code>python -m zipfile -e browser.zip ./site
python -m http.server 8000 --directory ./site</code></pre>"""
        extras = ""
    else:
        commands = """<p>Serve a verified run. Open <code>/summary.json</code> for evidence, <code>/results.csv</code> for the primary table, or <code>/manifest.json</code> for checksums.</p>
      <pre tabindex="0" role="region" aria-label="Serve results command"><code>python -m portfolio_pipeline serve "RUN_DIR" --port 8000</code></pre>"""
        links = (f'<a href="../releases/{project.slug}/summary.json">Evidence JSON</a>'
                 f'<a href="../releases/{project.slug}/results.csv" download>Results CSV</a>')
        link += links
        extras = ""
        if model := summary.get("model"):
            fields = table_html("Scoring input contract", ["CSV field", "Type"],
                                [[escape(field["name"]), escape(field["type"])] for field in model["fields"]])
            output = "a probability for the positive class" if model["task"] == "probability" else "a numeric estimate in the outcome’s units"
            extras = f"""<details><summary>Score a new CSV with the released model</summary>
        <p>The bundle includes a sample input, the fitted {escape(model["model"].lower())} model, and its schema. Scoring writes one prediction per input row, {output}.</p>
        <pre tabindex="0" role="region" aria-label="Score a CSV command"><code>python -m portfolio_pipeline score "RUN_DIR" "RUN_DIR/sample-input.csv" --output predictions.csv</code></pre>
        {fields}
      </details>"""
    return f"""{starter}
      {commands}
      <div class="case-actions">{link}</div>
      {extras}"""


def release_page(topic, project, manifest, summary):
    title = escape(project.title)
    math_title, equation, math_note = FORMULAS[project.formula]
    figure = ""
    findings = ""
    if project.browser:
        figure = (f'<figure class="demo-preview"><img src="../assets/thumbnails/{project.slug}.webp" '
                  f'alt="Preview of {title}" width="720" height="416"></figure>')
        scripts = ""
        evidence = ""
    else:
        counts = "".join(f'<li>{escape(OUTCOME_NAMES.get(name, name.replace("_", " ").capitalize()))} <strong>{count:,}</strong></li>'
                         for name, count in summary["counts"].items())
        findings = f'<p class="finding">{escape(summary["takeaway"])}</p>' + (f'<ul class="results-list">{counts}</ul>' if counts else "")
        scripts = '<script defer src="../../math/plots.js"></script>'
        figure = plot_panel(summary["charts"], project.title, project.slug)
        evidence = evidence_tables(summary["tables"], project.slug)
    source_link = (f'<li><a href="{escape(project.source_url)}">{escape(project.source_label)}</a></li>'
                   if project.source_url else "")
    if project.browser:
        impl = f"{REPO}/tree/main/mini-projects/{project.slug}" if project.companion else f"{REPO}/blob/main/math/plots.js"
    else:
        impl = f"{CODE}/portfolio_pipeline/{project.module}.py"
    proof = (f'<details><summary>Verified {"browser assets" if project.browser else "data snapshot"}</summary>\n'
             f'      {source_table(project, manifest)}</details>')
    content = f"""  {navigation(topic)}
  <main class="case-main portfolio-frame" style="--topic-accent:{topic.color}">
    <header class="case-header">
      <h1>{title}</h1>
      <p>{escape(project.question)}</p>
      {primary_actions(project)}
    </header>
    <nav class="section-nav" aria-label="On this page"><ul>
      <li><a href="#pipeline">Pipeline</a></li>
      <li><a href="#evidence">{"Preview" if project.browser else "Results"}</a></li>
      <li><a href="#math">Math</a></li>
      <li><a href="#deployment">Run &amp; deploy</a></li>
    </ul></nav>
    <section class="case-block" id="pipeline">
      <h2>Pipeline</h2>
      <ol class="pipeline-stages" role="list">
{stages(project, summary)}
      </ol>
    </section>
    <section class="case-block" id="evidence">
      <h2>{"Preview" if project.browser else "Results"}</h2>
      {findings}
      {figure}
      <p class="key-note">{escape(project.read)}</p>
      {evidence}
    </section>
    <section class="case-block" id="math">
      <h2>{escape(math_title)}</h2>
      <div class="formula" tabindex="0" role="region" aria-label="Equation">{math_html(equation, display="block")}</div>
      <p>{escape(math_note)}</p>
    </section>
    <section class="case-block" id="deployment">
      <h2>Run &amp; deploy</h2>
      {deployment(project, summary)}
    </section>
    <section class="case-block" id="sources">
      <h2>Sources &amp; release checks</h2>
      <ul class="asset-links">{source_link}
        <li><a href="{impl}">Project implementation</a></li>
        <li><a href="{REPO}/tree/main/research-source">Install and run instructions</a></li>
        <li><a href="../releases/{project.slug}/manifest.json">Release manifest</a> <code>{manifest['run_id']}</code></li>
      </ul>
      {proof}
    </section>
  </main>"""
    return page(project.title, project.question, content, scripts=scripts, attributes=' data-study="published-release"')


def rendered_thumbnail(topic, spec, target):
    face = "#f0f4f6"
    figure = Figure(figsize=(7.2, 4.16), dpi=100, facecolor=face)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes([.12, .17, .81, .64], facecolor=face)
    figure.text(.12, .905, shorten(spec["yLabel"], width=58, placeholder="…"), color="#172a41", weight="bold", fontsize=14)
    colors = (topic.color, "#a75433", "#715487", "#186775")
    values = np.arange(len(spec["x"]))
    plotted = spec["series"]
    for idx, series in enumerate(plotted):
        color = colors[idx % len(colors)]
        if spec["kind"] == "bars":
            width = .7 / len(plotted)
            ax.bar(values + width * (idx - (len(plotted) - 1) / 2), series["values"], width * .88, color=color)
        elif spec["kind"] == "dots":
            ax.scatter(values, series["values"], s=15, color=color)
        else:
            ax.plot(values, series["values"], color=color, linewidth=2.5)
    if spec.get("bounds"):
        ax.set_ylim(*spec["bounds"])
    tick = np.linspace(0, len(values) - 1, min(len(values), 5), dtype=int)
    ax.set_xticks(tick, [shorten(str(spec["x"][i]), width=13, placeholder="…") if len(str(spec["x"][i])) > 13
                         else spec["x"][i] for i in tick], color="#364d62", fontsize=10)
    ax.tick_params(axis="both", length=0, labelcolor="#364d62", labelsize=10, pad=7)
    ax.yaxis.grid(True, color="#cfdce4")
    ax.set_axisbelow(True)
    ax.axhline(0, color="#758994", linewidth=.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())
    Image.fromarray(pixels).convert("RGB").save(target, "WEBP", quality=84, method=6)


def demo_thumbnail(source, target):
    with Image.open(source) as raw:
        tile = Image.new("RGB", (720, 416), "#edf1f5")
        shot = ImageOps.contain(raw.convert("RGB"), (665, 370))
        tile.paste(shot, ((720 - shot.width) // 2, (416 - shot.height) // 2))
        tile.save(target, "WEBP", quality=87, method=6)


def publish_release(project, bundle, manifest):
    dest = PUBLIC / "releases" / project.slug
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("manifest.json", "summary.json"):
        copyfile(bundle / filename, dest / filename)
    if project.browser:
        copyfile(bundle / "browser.zip", dest / "browser.zip")
        return
    copyfile(bundle / "results.csv", dest / "results.csv")
    with ZipFile(dest / "release.zip", "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for filename in (*manifest["files"], "manifest.json"):
            entry = ZipInfo(filename)
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, (bundle / filename).read_bytes())


def build(runs, previews):
    thumbnails = PUBLIC / "assets" / "thumbnails"
    thumbnails.mkdir(parents=True, exist_ok=True)
    for topic in TOPICS:
        entries = [project for project in PROJECTS if project.topic == topic.key]
        if not 5 <= len(entries) <= 10:
            raise ValueError(f"Invalid project count for {topic.title}.")
        if not (PUBLIC / "assets" / "covers" / f"{topic.key}.webp").is_file():
            raise ValueError(f"Missing cover for {topic.title}.")
        for project in entries:
            manifests = list((runs / project.slug).glob("*/manifest.json"))
            if not manifests:
                raise ValueError(f"No bundle has been run for {project.slug}.")
            bundle = max(manifests, key=lambda file: file.stat().st_mtime_ns).parent
            manifest = verify_bundle(bundle)
            summary = read_json(bundle / "summary.json")
            image = thumbnails / f"{project.slug}.webp"
            if project.browser:
                if previews:
                    demo_thumbnail(previews / f"{project.slug}.png", image)
                if not image.is_file():
                    raise ValueError(f"No saved demo preview for {project.slug}.")
            else:
                rendered_thumbnail(topic, summary["charts"][0]["spec"], image)
            publish_release(project, bundle, manifest)
            write(PUBLIC / "pipelines" / f"{project.slug}.html", release_page(topic, project, manifest, summary))
        write(PUBLIC / topic.key / "index.html", topic_gallery(topic, entries))
    homepage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--previews", type=Path)
    args = parser.parse_args()
    build(args.runs, args.previews)
