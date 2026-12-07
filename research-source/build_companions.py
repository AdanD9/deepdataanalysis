"""Build the standalone math pages and export their aggregate chart data."""

from html import escape
import json
from pathlib import Path
import sys

from studies.companion_data import build

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "math"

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
            ("From a score to a decision", "ŷ = 1 when p ≥ t",
             "The network produces a score p for malignant. The threshold t converts it to a predicted class. Training stays the same as you move the slider."),
            ("Two denominators", "Recall = TP / (TP + FN) &nbsp; · &nbsp; Specificity = TN / (TN + FP)",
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
            ("Calibrate on a separate period", "k = ceil((n + 1) × 0.90)",
             "Sort the n calibration errors and take the kth. For a fixed-radius band this becomes the distance on either side of the prediction. The quantile band starts with two separate estimates and expands both ends."),
            ("Price a miss", "Score = (U − L) + 20 × max(L − y, 0) + 20 × max(y − U, 0)",
             "The first term charges for width. The other two charge for missing below or above the band. This is why a higher coverage bar does not always mean a better score."),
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
            ("Rank first, then set the budget", "k = ceil(budget × N)",
             "Sort the test records from highest to lowest score and take the first k. A 20% budget puts 2,060 of the 10,297 records on the list."),
            ("Two ways to score the same list", "Precision = subscribers picked / k &nbsp; · &nbsp; Capture = subscribers picked / all subscribers",
             "Precision tells you how productive the selected calls would have been in the historical test set. Capture shows how much of the subscriber pool that list reaches."),
        ],
    },
    {
        "key": "retail", "slug": "retail-segments",
        "project": "Do Retail Segments Predict Repeat Purchasing?", "title": "Groups or individual rankings?",
        "intro": "Compare who came back across the two segments and the recency quartiles, then see which score ranked customers best.",
        "description": "All three views use the same 90-day follow-up for the 3,317 profiled customers.",
        "select": ("Compare by", [("segments", "Customer segment"), ("recency", "Recency quartile"), ("ranking", "Ranking performance")]),
        "notes": [
            ("Find a center for each group", "K-means loss = Σᵢ ‖xᵢ − μ[group(i)]‖²",
             "xᵢ contains scaled values for recency, invoice count, and spending. The fit finds centers μ that minimize the summed squared distances in the historical profile data."),
            ("Check the groups against later purchases", "Repeat rate = returning customers / customers in the group",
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
            ("Account for chance agreement", "AMI = (MI − E[MI]) / (mean entropy − E[MI])",
             "MI measures how much knowing one grouping tells you about the other. Adjusted mutual information subtracts the expected overlap from shuffled labels."),
            ("Give rare common neighbors more weight", "Adamic–Adar(u, v) = Σ<wbr><sub>w in shared neighbors</sub> 1 / ln(degree(w))",
             "A shared neighbor connected to only a few people adds more to the score than a hub. A two-hop unconnected pair already shares a neighbor, making it a tougher comparison for this rule."),
        ],
    },
    {
        "key": "causal", "slug": "job-training-effects",
        "project": "Can Survey Controls Recover a Training Effect?", "title": "How much weight should one control get?",
        "intro": "Compare the earnings estimate, effective sample size, and balance as the same survey controls are reweighted.",
        "description": "The horizontal axis shows the four caps evaluated in the study.",
        "select": ("Measure", [("earnings", "Earnings contrast"), ("effective", "Effective control count"), ("balance", "Largest balance gap")]),
        "notes": [
            ("Turn membership probabilities into weights", "p′ᵢ = min(pᵢ, cap) &nbsp; · &nbsp; wᵢ = p′ᵢ / (1 − p′ᵢ)",
             "A survey control that resembles the treated group more closely receives more weight. Capping probabilities limits how much the largest weights can grow."),
            ("Count equally weighted equivalents", "Effective n = (Σᵢ wᵢ)² / Σᵢ wᵢ²",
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
            ("Set the bin width", "Width = (maximum − minimum) / number of bins",
             "Each bin includes its left endpoint. The last bin includes the maximum as well, so every numeric value is counted once."),
            ("Keep missing values separate", "Count in bin j = Σᵢ 1(valueᵢ falls in bin j)",
             "The on-time column has two blank cells. Leaving them out of the histogram avoids creating two zero-percent observations that were never measured."),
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
            ("Count sums one die at a time", "C<sub>d</sub>(s) = Σ<sub>f=1…6</sub> C<sub>d−1</sub>(s − f)",
             "Start with one way to total zero using zero dice. Divide the final counts by 6 raised to the number of dice. For two dice, six of the 36 equally likely outcomes sum to seven."),
            ("Estimate the amount of sampling noise", "SE(p̂) = √(p × (1 − p) / n)",
             "For an outcome with exact probability p, this is the standard error of its observed share over n independent rolls. Quadrupling n halves that standard error."),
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
            ("Find the middle half", "IQR = Q₃ − Q₁",
             "Q₁ and Q₃ are the 25th and 75th percentiles. For a percentile between two sorted observations, the calculator interpolates between them."),
            ("Set the two fences", "Lower = Q₁ − k × IQR &nbsp; · &nbsp; Upper = Q₃ + k × IQR",
             "A value is flagged only when it sits strictly outside a fence. Increasing k moves both fences away from the center and generally flags fewer observations."),
        ],
    },
]


def controls(page):
    fields = []
    if "select" in page:
        label, options = page["select"]
        choices = "\n".join(f'<option value="{escape(key)}">{escape(text)}</option>' for key, text in options)
        fields.append(f'<label for="view">{escape(label)}<select id="view">{choices}</select></label>')
    if "slider" in page:
        label, minimum, maximum, step, value = page["slider"]
        fields.append(
            f'<div class="range-field"><label for="setting">{escape(label)}</label>'
            f'<output id="setting-value" for="setting"></output>'
            f'<input id="setting" type="range" min="{minimum}" max="{maximum}" step="{step}" value="{value}"></div>'
        )
    return "\n        ".join(fields)


def render(page):
    slug = page["slug"]
    back = page.get("back", f"../mini-projects/{slug}/index.html" if page.get("demo") else f"../research/{slug}.html")
    loader = f'  <script defer src="../mini-projects/{slug}/{page["script"]}"></script>' if "script" in page else '  <script defer src="data.js"></script>'
    notes = "\n".join(
        f'      <section class="method"><h3>{escape(heading)}</h3>\n'
        f'        <p class="formula">{formula}</p><p>{escape(detail)}</p></section>'
        for heading, formula, detail in page["notes"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="{escape(page['intro'])}">
  <title>{escape(page['title'])} | Adan D9</title>
  <link rel="stylesheet" href="math.css">
{loader}
  <script defer src="plots.js"></script>
</head>
<body data-study="{page['key']}">
  <nav aria-label="Project navigation">
    <a href="{back}">← {escape(page['project'])}</a>
    <a href="../index.html#projects">All projects</a>
  </nav>
  <main>
    <header>
      <h1>{escape(page['title'])}</h1>
      <p>{escape(page['intro'])}</p>
    </header>
    <section class="plot-panel" aria-labelledby="plot-heading">
      <h2 id="plot-heading">Explore the plot</h2>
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
