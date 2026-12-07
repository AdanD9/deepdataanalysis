"""Build the standalone math pages and export their aggregate chart data."""

from html import escape
import json
from pathlib import Path
import re
import sys

from latex2mathml.converter import convert

from additional_projects import companion_pages
from studies.companion_data import build

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "math"
INLINE_MATH = re.compile(r"\\\((.*?)\\\)")

# Each entry pairs a project with the controls and math used on its companion.
PAGES = [
    {
        "key": "breast", "slug": "breast-cancer-classification",
        "project": "Breast Cancer Classification", "title": "Where should the cutoff go?",
        "intro": "Move the score threshold and watch the same 114 test cases turn into different kinds of errors.",
        "description": "The chart uses held-out scores from the neural network in the case study.",
        "slider": ("Malignant score threshold", 1, 99, 1, 50),
        "back": "../index.html#breastCancerModal",
        "notes": [
            ("From a score to a decision", (r"\hat y=\mathbf{1}\{p\ge t\}",),
             r"The network produces a score \(p\) for malignant. The threshold \(t\) converts it to a predicted class. Training stays the same as you move the slider."),
            ("Two denominators", (
                r"\mathrm{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}",
                r"\mathrm{Specificity}=\frac{\mathrm{TN}}{\mathrm{TN}+\mathrm{FP}}",
            ),
             "Recall is measured among the 42 malignant cases. Specificity is measured among the 72 benign cases. At a 0.50 cutoff, the model recalled 40 and correctly classified all 72 benign cases."),
        ],
    },
    {
        "key": "bike", "slug": "bike-demand-intervals",
        "project": "Bike Demand Under Seasonal Shift", "title": "What does a 90% band actually cover?",
        "intro": "Switch between coverage, width, and interval score to see what each band gets right.",
        "description": "Compare the same three 90% bands on the autumn operating hours. Wet hours include rain or snow.",
        "select": ("Measure", [("coverage", "Coverage"), ("width", "Mean width"), ("score", "Interval score")]),
        "notes": [
            ("Calibrate on a separate period", (r"k=\left\lceil 0.90(n+1)\right\rceil",),
             r"Sort the \(n\) calibration errors and take the \(k\)-th. For a fixed-radius band this becomes the distance on either side of the prediction. The quantile band starts with two separate estimates and expands both ends."),
            ("Price a miss", (r"S=U-L+20\bigl[(L-y)_+ +(y-U)_+\bigr]",),
             r"The first term charges for width. The other two charge for missing below or above the band, with \(a_+=\max(a,0)\). This is why a higher coverage bar does not always mean a better score."),
        ],
    },
    {
        "key": "bank", "slug": "bank-marketing-drift",
        "project": "Bank Marketing Under Distribution Shift", "title": "What if I can only call 10%?",
        "intro": "Set the call budget and compare how many subscribers each ranking puts near the top.",
        "description": "The diagonal shows the average capture rate from a random call order.",
        "select": ("Ranking", [("logistic", "Pre-call logistic"), ("boosting", "Pre-call boosting"), ("post", "Post-call duration comparison")]),
        "slider": ("Share of test records selected", 1, 100, 1, 10),
        "notes": [
            ("Rank first, then set the budget", (r"k=\left\lceil bN\right\rceil",),
             r"Sort the \(N\) test records from highest to lowest score and take the first \(k\), where \(b\) is the share selected. A 20% budget puts 2,060 of the 10,297 records on the list."),
            ("Two ways to score the same list", (
                r"\mathrm{Precision}=\frac{R}{k}", r"\mathrm{Capture}=\frac{R}{T}",
            ),
             r"Here \(R\) is the number of subscribers selected and \(T\) is the total number of subscribers in the test set. Precision measures how productive the selected calls would have been. Capture measures how much of the subscriber pool the list reaches."),
        ],
    },
    {
        "key": "retail", "slug": "retail-segments",
        "project": "Do Retail Segments Predict Repeat Purchasing?", "title": "Groups or individual rankings?",
        "intro": "Compare who came back across the two segments and the recency quartiles, then see which score ranked customers best.",
        "description": "All three views use the same 90-day follow-up for the 3,317 profiled customers.",
        "select": ("Compare by", [("segments", "Customer segment"), ("recency", "Recency quartile"), ("ranking", "Ranking performance")]),
        "notes": [
            ("Find a center for each group", (r"\mathcal{L}=\sum_i\left\lVert x_i-\mu_{g(i)}\right\rVert_2^2",),
             r"The vector \(x_i\) contains scaled values for recency, invoice count, and spending. The fit finds the centers \(\mu\) to minimize the squared distances, with \(g(i)\) denoting each customer's group."),
            ("Check the groups against later purchases", (
                r"\mathrm{Repeat\ rate}=\frac{\text{returning customers}}{\text{customers in the group}}",
            ),
             "A single group label gives everyone in that group the same score. Invoice count can distinguish customers within the group, which helps explain its stronger ranking."),
        ],
    },
    {
        "key": "network", "slug": "email-network",
        "project": "What Can an Email Network Reveal?", "title": "What makes a missing edge hard to spot?",
        "intro": "See how graph communities line up with departments, then change which unconnected pairs the link scores have to distinguish.",
        "description": "The community view uses eight seeded fits per resolution. The link views use six edge splits.",
        "select": ("Comparison", [("groups", "Community agreement"), ("uniform", "Random unconnected pairs"), ("hard", "Unconnected pairs two hops apart")]),
        "notes": [
            ("Account for chance agreement", (
                r"\mathrm{AMI}=\frac{I-\mathbb{E}[I]}{\overline{H}-\mathbb{E}[I]}",
            ),
             r"Mutual information \(I\) measures how much knowing one grouping tells you about the other. The adjustment subtracts the overlap expected by chance and scales it by the average entropy \(\overline{H}\)."),
            ("Give rare common neighbors more weight", (
                r"\mathrm{AA}(u,v)=\sum_{w\in\Gamma(u)\cap\Gamma(v)}\frac{1}{\ln(\deg(w))}",
            ),
             r"The set \(\Gamma(u)\) contains the neighbors of \(u\). A shared neighbor connected to only a few people adds more to the score than a hub. A two-hop unconnected pair already shares a neighbor, making it a tougher comparison for this rule."),
        ],
    },
    {
        "key": "causal", "slug": "job-training-effects",
        "project": "Can Survey Controls Recover a Training Effect?", "title": "How much weight should one control get?",
        "intro": "Compare the earnings estimate, effective sample size, and balance as the same survey controls are reweighted.",
        "description": "The horizontal axis shows the four caps evaluated in the study.",
        "select": ("Measure", [("earnings", "Earnings contrast"), ("effective", "Effective control count"), ("balance", "Largest balance gap")]),
        "notes": [
            ("Turn membership probabilities into weights", (
                r"p_i'=\min(p_i,c)", r"w_i=\frac{p_i'}{1-p_i'}",
            ),
             r"A survey control that resembles the treated group more closely receives more weight. The probability cap \(c\) limits how much the largest weights can grow."),
            ("Count equally weighted equivalents", (
                r"n_{\mathrm{eff}}=\frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}",
            ),
             "If all weights are equal, this equals the number of controls. When a few observations carry most of the weight, the effective count falls. Check it alongside the largest balance gap."),
        ],
    },
    {
        "key": "csv", "slug": "csv-quicklook", "demo": True, "script": "csv-data.js",
        "project": "CSV Quicklook", "title": "Same numbers, different histogram",
        "intro": "Pick a numeric column from the transit sample and change how many bins you use.",
        "description": "Each bar counts sample rows in one equal-width interval.",
        "select": ("Sample column", [("2", "Riders"), ("3", "On time (%)")]),
        "slider": ("Number of bins", 2, 10, 1, 5),
        "notes": [
            ("Set the bin width", (r"w=\frac{x_{\max}-x_{\min}}{B}",),
             r"The histogram splits the range into \(B\) bins. Each bin includes its left endpoint. The last bin includes the maximum as well, so every numeric value is counted once."),
            ("Keep missing values separate", (r"n_j=\sum_i\mathbf{1}\{x_i\in I_j\}",),
             r"The count \(n_j\) includes numeric values in interval \(I_j\). The on-time column has two blank cells. Leaving them out avoids creating two zero-percent observations that were never measured."),
        ],
    },
    {
        "key": "dice", "slug": "dice-roll-lab", "demo": True, "script": "dice-math.js",
        "project": "Dice Roll Lab", "title": "How many rolls make the pattern clear?",
        "intro": "Change the dice count and the number of rolls. The exact distribution gives you a steady reference while the simulation settles.",
        "description": "The simulation reuses one seed, so increasing the roll count adds rolls to the same sequence.",
        "select": ("Dice per roll", [("2", "2 dice"), ("1", "1 die"), ("3", "3 dice")]),
        "slider": ("Simulated rolls", 0, 9, 1, 4),
        "notes": [
            ("Count sums one die at a time", (r"C_d(s)=\sum_{f=1}^{6}C_{d-1}(s-f)",),
             r"Start with one way to total zero using zero dice. Divide the final counts by \(6^d\), where \(d\) is the number of dice. For two dice, six of the 36 equally likely outcomes sum to seven."),
            ("Estimate the amount of sampling noise", (r"\mathrm{SE}(\hat p)=\sqrt{\frac{p(1-p)}{n}}",),
             r"For an outcome with exact probability \(p\), this is the standard error of its observed share over \(n\) independent rolls. Quadrupling \(n\) halves that standard error."),
        ],
    },
    {
        "key": "outlier", "slug": "outlier-explorer", "demo": True, "script": "outlier-math.js",
        "project": "Outlier Explorer", "title": "Move the fences",
        "intro": "Change the multiplier and see which sorted values fall beyond the two lines.",
        "description": "Try the delivery-time sample and a dataset with a tight center and observations on both sides.",
        "select": ("Sample", [("delivery", "Delivery times"), ("tails", "Values with two tails")]),
        "slider": ("IQR multiplier", 0.5, 3, 0.1, 1.5),
        "notes": [
            ("Find the middle half", (r"\mathrm{IQR}=Q_3-Q_1",),
             r"\(Q_1\) and \(Q_3\) are the 25th and 75th percentiles. For a percentile between two sorted observations, the calculator interpolates between them."),
            ("Set the two fences", (
                r"L=Q_1-k\cdot\mathrm{IQR}", r"U=Q_3+k\cdot\mathrm{IQR}",
            ),
             r"A value is flagged only when it sits strictly outside a fence. Increasing \(k\) moves both fences away from the center and generally flags fewer observations."),
        ],
    },
] + companion_pages()


def controls(page):
    fields = []
    if "select" in page:
        label, options = page["select"]
        choices = "\n".join(f'<option value="{escape(key)}">{escape(text)}</option>' for key, text in options)
        fields.append(f'<label for="view">{escape(label)}<select id="view">{choices}</select></label>')
    for key, field_id in (("slider", "setting"), ("extra_slider", "extra-setting")):
        if key not in page:
            continue
        label, minimum, maximum, step, value = page[key]
        fields.append(
            f'<div class="range-field"><label for="{field_id}">{escape(label)}</label>'
            f'<output id="{field_id}-value" for="{field_id}"></output>'
            f'<input id="{field_id}" type="range" min="{minimum}" max="{maximum}" step="{step}" value="{value}"></div>'
        )
    return "\n        ".join(fields)


def math_html(latex, display="inline"):
    root, _, elements = convert(latex, display=display).partition(">")
    return (
        f"{root}><semantics>{elements.removesuffix('</math>')}"
        f'<annotation encoding="application/x-tex">{escape(latex)}</annotation></semantics></math>'
    )


def prose_html(prose):
    return "".join(
        math_html(part) if index % 2 else escape(part)
        for index, part in enumerate(INLINE_MATH.split(prose))
    )


def render(page):
    slug = page["slug"]
    back = page.get("back", f"../mini-projects/{slug}/index.html" if page.get("demo") else f"../research/{slug}.html")
    primary = page.get("primary", False)
    title = escape(page["project"] if primary else page["title"])
    nav = ['<a href="../index.html#projects">All projects</a>']
    if not primary:
        nav.insert(0, f'<a href="{back}">← {escape(page["project"])}</a>')
    nav_links = "\n    ".join(nav)
    plot_heading = escape(page["title"]) if primary else "Explore the plot"
    loader = f'  <script defer src="../mini-projects/{slug}/{page["script"]}"></script>' if "script" in page else '  <script defer src="data.js"></script>'
    notes = []
    for heading, formulas, detail in page["notes"]:
        math = "\n          ".join(math_html(formula, display="block") for formula in formulas)
        notes.append(
            f'      <section class="method"><h3>{escape(heading)}</h3>\n'
            f'        <div class="formula">\n          {math}\n        </div>\n'
            f'        <p>{prose_html(detail)}</p></section>'
        )
    notes = "\n".join(notes)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="{escape(page['intro'])}">
  <title>{title} | Adan D9</title>
  <link rel="stylesheet" href="math.css">
{loader}
  <script defer src="plots.js"></script>
</head>
<body data-study="{page['key']}">
  <nav aria-label="Project navigation">
    {nav_links}
  </nav>
  <main>
    <header>
      <h1>{title}</h1>
      <p>{escape(page['intro'])}</p>
    </header>
    <section class="plot-panel" aria-labelledby="plot-heading">
      <h2 id="plot-heading">{plot_heading}</h2>
      <div class="plot-controls">
        {controls(page)}
      </div>
      <figure>
        <canvas id="plot" role="img" aria-label="Interactive project plot" aria-describedby="plot-caption plot-result"></canvas>
        <ul class="legend" id="plot-legend" aria-label="Plot legend"></ul>
        <figcaption id="plot-caption">{escape(page['description'])}</figcaption>
      </figure>
      <p id="plot-result" class="result" aria-live="polite"></p>
      <details id="plot-table">
        <summary>View plot values</summary>
        <div class="table-scroll" role="region" aria-label="Plot values table" tabindex="0"><table></table></div>
      </details>
    </section>
    <section class="methods" aria-labelledby="methods-heading">
      <h2 id="methods-heading">The math behind it</h2>
{notes}
    </section>
  </main>
</body>
</html>
"""


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else build()
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (OUTPUT / "data.js").write_text(f"const researchPlotData = {encoded};\n", encoding="utf-8", newline="\n")
    for page in PAGES:
        (OUTPUT / f"{page['slug']}.html").write_text(render(page), encoding="utf-8", newline="\n")
