"""Build photo galleries and step-by-step case studies from saved analysis results."""

import argparse
import ast
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from shutil import copyfile
from textwrap import dedent, shorten
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageOps

from build_companions import math_html
from portfolio_pipeline.artifacts import ROOT, read_json, verify_bundle
from portfolio_pipeline.catalog import PROJECTS, TOPICS
from project_walkthroughs import WALKTHROUGHS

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
ORIGINAL_METHODS = {
    "bank-marketing-drift": ("bank", "analyze"),
    "batting-average-shrinkage": ("observational_labs", "batting"),
    "breast-cancer-classification": ("breast", "analyze"),
    "building-energy-demand": ("predictive_labs", "energy"),
    "mauna-loa-seasonal-co2": ("observational_labs", "co2"),
    "bike-demand-intervals": ("bikes", "analyze"),
    "fuel-economy-and-vehicle-weight": ("observational_labs", "cars"),
    "retail-segments": ("retail", "analyze"),
    "job-training-effects": ("causal", "analyze"),
    "life-expectancy-and-population": ("observational_labs", "gapminder"),
    "wine-quality-transfer": ("predictive_labs", "wine"),
    "dry-bean-classification": ("predictive_labs", "beans"),
    "penguin-size-by-species": ("observational_labs", "penguins"),
    "digit-recognition-under-shift": ("predictive_labs", "digits"),
    "email-network": ("network", "analyze"),
}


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
        f'        <img src="../assets/project-photos/{project.slug}.webp" alt="" loading="lazy" width="960" height="600">\n'
        f'        <h2>{escape(project.title)} <span class="card-arrow" aria-hidden="true">→</span></h2>\n      </a>'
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
        title = reader_label(table["title"])
        values = table["rows"]
        rows = [[cell(row[key]) for key in table["columns"]] for row in values[:15]]
        link = (f'<p class="key-note"><a href="../releases/{slug}/summary.json">Download all {len(values):,} rows as JSON</a></p>'
                if len(values) > 15 else "")
        blocks.append(f'<details{" open" if index == 0 else ""}><summary>{escape(title)}</summary>\n'
                      f'{table_html(title, table["columns"], rows)}{link}\n      </details>')
    return "\n      ".join(blocks)


def reader_label(label):
    return label.replace("Released", "Regularized").replace("released", "regularized")


def plot_panel(views, title, slug):
    specs = [
        {key: reader_label(value) if isinstance(value, str) else value for key, value in view["spec"].items()}
        for view in views
    ]
    data = json.dumps(specs, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    options = "".join(f'<option value="{index}">{escape(reader_label(view["title"]))}</option>'
                      for index, view in enumerate(views))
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


def primary_actions(project):
    links = []
    if project.entry:
        label = "Open interactive demo" if project.browser else "Read the original study"
        links.append(f'<a class="primary-action" href="../../{project.entry}">{label}</a>')
    if project.companion:
        links.append(f'<a href="../../{project.companion}">Math &amp; interactive plots</a>')
    return f'<div class="case-actions">{"".join(links)}</div>' if links else ""


def implementation(project, uses_shared_fit):
    if project.browser:
        address = (f"{REPO}/tree/main/mini-projects/{project.slug}" if project.companion
                   else f"{REPO}/blob/main/math/plots.js")
        return address, ""
    if project.slug in ORIGINAL_METHODS:
        module, function = ORIGINAL_METHODS[project.slug]
        relative = f"studies/{module}.py"
    else:
        function = project.slug.replace("-", "_")
        relative = f"portfolio_pipeline/{project.module}.py"
    source = (ROOT / "research-source" / relative).read_text(encoding="utf-8")
    method = next(item for item in ast.parse(source).body if isinstance(item, ast.FunctionDef) and item.name == function)
    snippet = "\n".join(source.splitlines()[method.lineno - 1:method.end_lineno])
    code = f'<pre tabindex="0" role="region" aria-label="Analysis code"><code>{escape(snippet)}</code></pre>'
    if uses_shared_fit:
        fitting = (ROOT / "research-source/portfolio_pipeline/evaluation.py").read_text(encoding="utf-8")
        start = fitting.index("    with threadpool_limits(limits=2):")
        end = fitting.index("\n    released =", start)
        excerpt = escape(dedent(fitting[start:end]).strip())
        code += (f'\n        <h3>Fit and test each candidate</h3>\n'
                 f'        <pre tabindex="0" role="region" aria-label="Model fitting code"><code>{excerpt}</code></pre>')
    code = f'<details class="study-code"><summary>See the Python used in this step</summary>\n        {code}\n      </details>'
    return f"{CODE}/{relative}#L{method.lineno}", code


def walk_step(anchor, number, heading, details):
    return f"""    <section class="case-block walkthrough-step" id="{anchor}">
      <h2><span class="step-number">{number:02d}</span> {heading}</h2>
      {details}
    </section>"""


def study_page(topic, project, summary):
    title = escape(project.title)
    guide = WALKTHROUGHS[project.slug]
    math_title, equation, math_note = FORMULAS[project.formula]
    impl, code = implementation(project, bool(summary.get("model")))
    source = (f'<p class="key-note"><a href="{escape(project.source_url)}">{escape(project.source_label)}</a></p>'
              if project.source_url else "")
    overview = (f'<p>{escape(guide.load)}</p>\n'
                f'      <dl class="case-data"><div><dt>{"Input" if project.browser else "Unit of observation"}</dt>'
                f'<dd>{escape(guide.unit)}</dd></div><div><dt>{"Output" if project.browser else "Outcome or estimate"}</dt>'
                f'<dd>{escape(guide.output)}</dd></div></dl>\n'
                f'      {source}')
    prepared = (f'<p>{escape(project.prepare)}</p>\n'
                f'      <div class="worked-example"><h3>Worked example</h3><p>{escape(guide.example)}</p></div>')
    if project.slug == "digit-recognition-under-shift":
        prepared += """
      <figure class="example-visual">
        <img src="../../research/digit-recognition-under-shift_files/figure-html/fig-digit-recognition-under-shift-example-output-1.png"
             alt="The same handwritten digit shown clean, shifted right one pixel, and with random pixel noise">
        <figcaption>The same test digit in each of the three conditions.</figcaption>
      </figure>"""
    design_heading, model_heading, model_link = {
        "model": ("Set up the evaluation", "Build the model", "Model"),
        "analysis": ("Define the comparison", "Estimate the result", "Analysis"),
        "demo": ("Choose a test input", "Calculate the output", "Calculation"),
    }[guide.kind]
    method = f'<p>{escape(guide.method)}</p>\n      {code}'
    if project.browser:
        scripts = ""
        results_heading = "Read the output"
        result = (f'<p>{escape(project.read)}</p>\n'
                  f'      <figure class="demo-preview"><img src="../assets/thumbnails/{project.slug}.webp" '
                  f'alt="Preview of {title}" width="720" height="416"></figure>')
    else:
        counts = "".join(f'<li>{escape(OUTCOME_NAMES.get(name, name.replace("_", " ").capitalize()))} <strong>{count:,}</strong></li>'
                         for name, count in summary["counts"].items())
        findings = f'<p class="finding">{escape(reader_label(summary["takeaway"]))}</p>'
        if counts:
            findings += f'<ul class="results-list">{counts}</ul>'
        scripts = '<script defer src="../../math/plots.js"></script>'
        results_heading = "Evaluate and interpret the results"
        result = (f'<p>{escape(project.assess)}</p>\n'
                  f'      {findings}\n'
                  f'      {plot_panel(summary["charts"], project.title, project.slug)}\n'
                  f'      <p class="key-note">{escape(project.read)}</p>\n'
                  f'      {evidence_tables(summary["tables"], project.slug)}')
    steps = "\n".join((
        walk_step("data", 1, "Load the input" if project.browser else "Load the data", overview),
        walk_step("preparation", 2, "Prepare the inputs", prepared),
        walk_step("design", 3, design_heading, f"<p>{escape(guide.design)}</p>"),
        walk_step("model", 4, model_heading, method),
        walk_step("evidence", 5, results_heading, result),
    ))
    supporting = []
    if summary.get("model"):
        supporting.append(f'<li><a href="{CODE}/portfolio_pipeline/evaluation.py">Shared fitting and evaluation code</a></li>')
    if not project.browser:
        supporting.append(f'<li><a href="../releases/{project.slug}/summary.json">Results data</a></li>')
    content = f"""  {navigation(topic)}
  <main class="case-main portfolio-frame" style="--topic-accent:{topic.color}">
    <header class="case-header">
      <h1>{title}</h1>
      <p>{escape(project.question)}</p>
      {primary_actions(project)}
    </header>
    <nav class="section-nav" aria-label="On this page"><ul>
      <li><a href="#data">{"Input" if project.browser else "Data"}</a></li>
      <li><a href="#preparation">Preparation</a></li>
      <li><a href="#design">{"Test input" if project.browser else "Study design"}</a></li>
      <li><a href="#model">{model_link}</a></li>
      <li><a href="#evidence">{"Output" if project.browser else "Results"}</a></li>
      <li><a href="#math">Math</a></li>
    </ul></nav>
{steps}
    <section class="case-block" id="math">
      <h2>{escape(math_title)}</h2>
      <div class="formula" tabindex="0" role="region" aria-label="Equation">{math_html(equation, display="block")}</div>
      <p>{escape(math_note)}</p>
    </section>
    <section class="case-block" id="sources">
      <h2>{"Demo source" if project.browser else "Code and results data"}</h2>
      <ul class="asset-links">
        <li><a href="{impl}">{"Demo implementation" if project.browser else "Analysis code"}</a></li>
        {"".join(supporting)}
      </ul>
    </section>
  </main>"""
    return page(project.title, project.question, content, scripts=scripts, attributes=' data-study="case-study"')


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
    if set(WALKTHROUGHS) != {project.slug for project in PROJECTS}:
        raise ValueError("The case-study descriptions and project catalog differ.")
    thumbnails = PUBLIC / "assets" / "thumbnails"
    thumbnails.mkdir(parents=True, exist_ok=True)
    for topic in TOPICS:
        entries = [project for project in PROJECTS if project.topic == topic.key]
        if not 5 <= len(entries) <= 10:
            raise ValueError(f"Invalid project count for {topic.title}.")
        if not (PUBLIC / "assets" / "covers" / f"{topic.key}.webp").is_file():
            raise ValueError(f"Missing cover for {topic.title}.")
        for project in entries:
            if not (PUBLIC / "assets" / "project-photos" / f"{project.slug}.webp").is_file():
                raise ValueError(f"Missing photo for {project.slug}.")
            if runs:
                manifests = list((runs / project.slug).glob("*/manifest.json"))
                if not manifests:
                    raise ValueError(f"No result bundle for {project.slug}.")
                bundle = max(manifests, key=lambda file: file.stat().st_mtime_ns).parent
                publish_release(project, bundle, verify_bundle(bundle))
            published = PUBLIC / "releases" / project.slug
            manifest = read_json(published / "manifest.json")
            snapshot = (published / "summary.json").read_text(encoding="utf-8")
            checksum = sha256(snapshot.encode("utf-8")).hexdigest()
            if manifest["project"] != project.slug or checksum != manifest["files"]["summary.json"]["sha256"]:
                raise ValueError(f"Results snapshot did not match its manifest for {project.slug}.")
            summary = json.loads(snapshot)
            image = thumbnails / f"{project.slug}.webp"
            if project.browser and previews:
                demo_thumbnail(previews / f"{project.slug}.png", image)
            if not project.browser and (runs or not image.is_file()):
                rendered_thumbnail(topic, summary["charts"][0]["spec"], image)
            if not image.is_file():
                raise ValueError(f"No saved results preview for {project.slug}.")
            write(PUBLIC / "pipelines" / f"{project.slug}.html", study_page(topic, project, summary))
        write(PUBLIC / topic.key / "index.html", topic_gallery(topic, entries))
    homepage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="?", help="Optional directory with refreshed analysis runs")
    parser.add_argument("--previews", type=Path)
    args = parser.parse_args()
    build(args.runs, args.previews)
