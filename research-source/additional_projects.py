"""Titles, methods, and guide content for the additional projects."""

from html import escape
from pathlib import Path

from studies import observational_labs as stats, predictive_labs as prediction

HERE = Path(__file__).resolve().parent

CASES = [
    {
        "key": "energy", "slug": "building-energy-demand", "run": prediction.energy,
        "project": "Heating and Cooling in Unseen Buildings",
        "subtitle": "Predict simulated energy loads when the building form itself is new.",
        "lead": "A model can look good by learning how glazing changes one familiar building. I wanted to know what happens when every version of that building is held out together.",
        "method": "The dataset contains 768 Ecotect simulations across 12 building forms. I left out all rows with one relative-compactness value at a time. For each fold I fit a fixed training-median baseline, a standardized ridge regression, and boosted trees on the other forms. Each row was tested once.",
        "read": "Ridge beat boosted trees in this grouped evaluation. The per-form view shows why a small average error is only part of the story: some new forms were harder than others.",
        "guide": [("Choose a form", "Keep all glazing and orientation variants together."), ("Hold it out", "Fit on the other eleven forms."), ("Measure error", "Repeat until every form has been tested.")],
        "source": ("Energy Efficiency · UCI", "https://archive.ics.uci.edu/dataset/242/energy+efficiency"),
        "figure": ("overall", "Mean absolute error averaged across the twelve held-out building forms."),
        "select": [("overall", "Overall error"), ("heating", "Heating by form"), ("cooling", "Cooling by form")],
        "title": "Which building forms were hardest to predict?",
        "intro": "Compare heating and cooling for each held-out building form, then switch to the overall errors.",
        "notes": [
            ("Measure an error in the original units", (r"\mathrm{MAE}=\frac{1}{n}\sum_i\lvert y_i-\hat y_i\rvert",),
             r"An error of two load units means the same thing whether the prediction was two units high or low."),
            ("Shrink the linear coefficients", (r"\min_{\beta}\lVert y-X\beta\rVert_2^2+\lambda\lVert\beta\rVert_2^2",),
             r"Ridge pays a penalty for large coefficients. That can help when several building dimensions move together."),
        ],
    },
    {
        "key": "digits", "slug": "digit-recognition-under-shift", "run": prediction.digits,
        "project": "Digit Recognition Under a One-Pixel Shift",
        "subtitle": "A small change to handwriting images reveals a large difference in model behavior.",
        "lead": "I trained both classifiers on clean digits, then moved each test image one pixel to the right without changing its label. It is a small edit you can see and a much larger change in accuracy.",
        "method": "I used a stratified 75/25 split of the 1,797 handwritten 8×8 digit images. Logistic regression and an RBF support vector machine were fit on the same 1,347 clean training images. I fit a second SVM with the same settings after adding right-shifted copies of the training images. All three fits were evaluated on the same 450 test images in three conditions: clean, shifted right with zero padding, and with seeded Gaussian noise clipped to the valid intensity range.",
        "read": "Adding shifted training examples tests a specific remedy for the same transformation the clean model struggled with. The noisy test shows how that remedy behaves under a different kind of change. The per-digit view shows which labels contribute to the overall shift in accuracy.",
        "guide": [("Train on clean images", "Fit logistic regression and an RBF support vector machine."), ("Change one thing", "Move the pixels or add seeded noise."), ("Reuse the test labels", "Compare accuracy and recall for each digit.")],
        "source": ("Handwritten digits · scikit-learn dataset documentation", "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html"),
        "figure": ("stress", "Accuracy for the same 450 test images, before and after two image changes."),
        "illustration": ("The first held-out digit in all three test conditions. Its label is the same in every panel.", "display_digit_example(study['example'])", "from studies.predictive_labs import display_digit_example"),
        "select": [("stress", "Accuracy by test condition"), ("clean", "Clean recall by digit"), ("shift", "Shifted recall by digit")],
        "title": "Which digits survived the shift?",
        "intro": "Switch from accuracy to per-digit recall to see how a one-pixel shift changes the errors.",
        "notes": [
            ("Compare two images by pixel distance", (r"K(x,z)=\exp(-\gamma\lVert x-z\rVert_2^2)",),
             r"The RBF kernel treats two images as similar when their intensities line up. Shifting pixels can change that distance sharply."),
            ("Look within one label", (r"\operatorname{Recall}_j=\frac{\mathrm{TP}_j}{\mathrm{TP}_j+\mathrm{FN}_j}",),
             r"A strong average can hide that one digit is almost always missed. The per-digit view uses only test examples with that true label."),
        ],
    },
    {
        "key": "wine", "slug": "wine-quality-transfer", "run": prediction.wine,
        "project": "Can a Red-Wine Model Rate White Wine?",
        "subtitle": "Compare ratings under the same chemistry measurements and two different training populations.",
        "lead": "Red and white Vinho Verde share the same set of laboratory measurements. I tested whether they also share a useful prediction rule for the sensory score.",
        "method": "I made a separate 75/25 split of unique feature profiles for each color, keeping all repeats of a chemical profile on the same side. Ridge, boosting, and the training median are evaluated on the identical red and white holdouts for both training colors. Error is measured in rating points.",
        "read": "Within-color and cross-color scores are most useful when you compare models on the same test color. Signed error adds direction, which an absolute error cannot show.",
        "guide": [("Train twice", "Fit one set of models on reds and another on whites."), ("Lock the holdouts", "Use the same red and white test sets for both."), ("Compare within a test color", "Look at absolute error and whether estimates lean high or low.")],
        "source": ("Wine Quality · UCI", "https://archive.ics.uci.edu/dataset/186/wine+quality"),
        "figure": ("error", "Mean absolute error by training color and test color."),
        "select": [("error", "Absolute error"), ("bias", "Signed error")],
        "title": "What changes when the training wine changes?",
        "intro": "Switch between absolute error and signed error to separate size from direction.",
        "notes": [
            ("Keep track of direction", (r"\mathrm{Bias}=\frac{1}{n}\sum_i(\hat y_i-y_i)",),
             r"Positive bias means the average prediction exceeded the observed rating, even if most errors were small."),
            ("Compare on the same samples", (r"\Delta=\mathrm{MAE}_{R\to W}-\mathrm{MAE}_{W\to W}",),
             r"Both terms use the same white-wine test records. The difference isolates the change in the training color for that comparison."),
        ],
    },
    {
        "key": "beans", "slug": "dry-bean-classification", "run": prediction.beans,
        "project": "Recognizing Dry Bean Varieties",
        "subtitle": "Use grain measurements to classify seven varieties and decide when to review a prediction.",
        "lead": "An error on a common variety and a missed rare variety tell different stories. I compared seven per-class recall values and tested what happens when the lowest-scoring predictions are put aside.",
        "method": "I grouped the 13,611 grains by exact feature profile before making a seeded 75/25 train/test split. A standardized logistic model and a random forest each predict seven classes from sixteen measurements. Review experiments use thresholds on the largest predicted class score without refitting either model.",
        "read": "Use the cutoff table as a pair of numbers: the fraction of grains kept and the accuracy among those kept. A larger second number matters alongside the work diverted to review.",
        "guide": [("Measure a grain", "Use 16 shape and size features."), ("Score seven varieties", "Take the label with the largest model score."), ("Keep or review", "Raise the cutoff to see how much work moves to review.")],
        "source": ("Dry Bean · UCI", "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset"),
        "figure": ("classes", "Held-out recall for each of the seven bean varieties."),
        "select": [("classes", "Recall by variety"), ("kept", "Grains kept"), ("accepted", "Accuracy among kept grains")],
        "title": "What does a higher review cutoff cost?",
        "intro": "Compare recall by variety, then switch between prediction coverage and accuracy among accepted grains.",
        "notes": [
            ("Give each variety equal weight", (r"F_{1,\mathrm{macro}}=\frac{1}{7}\sum_{j=1}^{7} F_{1,j}",),
             r"A common variety contributes exactly as much as a rare one to the macro score."),
            ("Define which predictions are reviewed", (r"A(t)=\left\{i:\max_j p_{ij}\ge t\right\}",),
             r"Coverage is the fraction of test grains in \(A(t)\). Accuracy among kept grains uses only those grains as its denominator."),
        ],
    },
    {
        "key": "batting", "slug": "batting-average-shrinkage", "run": stats.batting,
        "project": "When Is a Batting Average Ready to Trust?",
        "subtitle": "Use past MLB seasons to check whether early evidence improves with a league prior.",
        "lead": "I compared a player's raw seasonal batting average with an estimate pulled toward the historical league average. A player with fewer at-bats gives the prior more room to matter.",
        "method": "I totaled AL and NL stints by player and season, then paired consecutive seasons with at least 20 first-year at-bats and 100 the following year. I estimated the league mean from 1990–2004 and chose the prior strength using first seasons through 2003. First seasons from 2005–2019 supplied the final test.",
        "read": "The table measures absolute prediction error in batting-average points, so a change of one point is a change of 0.001 in average. Read the volume groups separately before drawing a conclusion from the overall score.",
        "guide": [("Count hits and at-bats", "Aggregate every qualifying stint in a season."), ("Add prior evidence", "Treat the old league average as a set of prior at-bats."), ("Check the next season", "Compare raw and shrunk averages on later returning hitters.")],
        "source": ("Lahman Baseball Database · SABR", "https://sabr.org/lahman-database/"),
        "figure": ("groups", "Next-season prediction error for different amounts of first-season evidence."),
        "select": [("groups", "Error by first-season volume"), ("tuning", "Error by prior strength")],
        "title": "How much should the league average pull?",
        "intro": "Compare the effect of the same prior on low- and high-volume hitters, then inspect the tuning curve.",
        "notes": [
            ("Blend hits and a prior", (r"\hat p=\frac{H+k\mu}{AB+k}",),
             r"Here \(H\) counts hits, \(AB\) counts at-bats, \(\mu\) is the historical league average, and \(k\) is the weight of the prior in at-bats."),
            ("See why sample size matters", (r"w_{\mathrm{prior}}=\frac{k}{AB+k}",),
             r"The prior receives more of the weight when the player's observed season is short."),
        ],
    },
    {
        "key": "penguins", "slug": "penguin-size-by-species", "run": stats.penguins,
        "project": "Flipper Length and Penguin Body Mass",
        "subtitle": "Separate individual differences from the differences between species.",
        "lead": "A long-flippered penguin tends to be heavier. I wanted to know how much of that pattern remains after comparing penguins with their own species.",
        "method": "I kept the Palmer observations with both flipper length and body mass. I fit a pooled straight-line slope, a slope after subtracting each species' mean in both variables, and one slope per species. The intervals come from 900 seeded resamples of penguins within species.",
        "read": "Centering asks whether a penguin with a longer-than-usual flipper for its species also tends to weigh more than usual for that species. It strips out the fixed differences in the species means.",
        "guide": [("Pool the species", "Let species averages and individual differences enter together."), ("Center within species", "Subtract typical flipper length and mass for that species."), ("Refit", "Read the new slope in grams per 10 millimeters.")],
        "source": ("Palmer Penguins · Horst, Hill, and Gorman", "https://allisonhorst.github.io/palmerpenguins/"),
        "figure": ("slopes", "Pooled, within-species, and separate species slopes."),
        "select": [("slopes", "Flipper-to-mass slopes"), ("mass", "Mean body mass"), ("flippers", "Mean flipper length")],
        "title": "What changes once you compare like with like?",
        "intro": "Compare slopes, then look at the differences in species means behind the pooled result.",
        "notes": [
            ("Subtract the right average", (r"x_i^*=x_i-\bar x_{g(i)},\qquad y_i^*=y_i-\bar y_{g(i)}",),
             r"The group \(g(i)\) is the penguin's species. Deviations compare each bird with its own species means."),
            ("Fit the within-species slope", (r"\hat\beta=\frac{\sum_i x_i^*y_i^*}{\sum_i(x_i^*)^2}",),
             r"The ratio describes the mass change linked to a one-millimeter change in relative flipper length. The chart multiplies it by ten."),
        ],
    },
    {
        "key": "gapminder", "slug": "life-expectancy-and-population", "run": stats.gapminder,
        "project": "Life Expectancy and the Weight of Population",
        "subtitle": "Unpack the rise in life expectancy across the same 142 countries.",
        "lead": "An average country and an average resident are different units. I calculated both and split the population-weighted change into longer lives within countries and shifts in where people lived.",
        "method": "I used the Gapminder teaching extract with 142 countries observed every five years from 1952 to 2007. I weighted each country's life expectancy by either its share of the included population or an equal country weight. For the endpoint decomposition I used the average of the two endpoint weights and the average of the two endpoint life expectancies.",
        "read": "The within-country and population-mix terms add exactly to the total. A negative mix component means changing population shares offset part of the measured gain.",
        "guide": [("Hold the countries fixed", "Compare the same 142 countries at both endpoints."), ("Change the weights", "Contrast one vote per country with one vote per resident."), ("Split the change", "Separate gains inside countries from shifts in population share.")],
        "source": ("Gapminder data", "https://www.gapminder.org/data/"),
        "figure": ("trend", "Country-weighted and population-weighted life expectancy in the teaching extract."),
        "select": [("trend", "Life expectancy over time"), ("change", "Change decomposed"), ("regions", "Changes by continent")],
        "title": "How much came from longer lives within countries?",
        "intro": "Switch from the time series to the contribution chart to see what population composition changed.",
        "notes": [
            ("Weight each country by population share", (r"L_t=\sum_i w_{it}\ell_{it}",),
             r"The weights \(w_{it}\) add to one among the included countries in year \(t\)."),
            ("Split the change without a leftover", (r"\Delta L=\sum_i\bar w_i\Delta\ell_i+\sum_i\bar\ell_i\Delta w_i",),
             r"Average endpoints provide the weights for each part. The first sum changes life expectancy within countries. The second changes their population shares."),
        ],
    },
    {
        "key": "cars", "slug": "fuel-economy-and-vehicle-weight", "run": stats.cars,
        "project": "Fuel Economy and the Changing Car Fleet",
        "subtitle": "Compare the rise in MPG before and after accounting for vehicle weight and type.",
        "lead": "MPG rose in this sample of 1970s and early 1980s vehicles. I checked how much of the year trend still appears when models are compared at similar recorded specs.",
        "method": "I used all 398 model rows in the UCI Auto MPG data. The first least-squares model uses year only. The second adds weight, cylinder-count indicators, and origin indicators. To estimate variability without changing the year mix, I resampled vehicle rows within each year 600 times.",
        "read": "Both slopes summarize associations in these vehicle models. The adjusted slope compares model years holding the recorded characteristics in the regression fixed.",
        "guide": [("Start with the yearly average", "Give each vehicle model a single vote."), ("Hold specs fixed", "Fit weight, cylinder count, and origin with year."), ("Compare slopes", "Read both estimates in MPG per model year.")],
        "source": ("Auto MPG · UCI", "https://archive.ics.uci.edu/dataset/9/auto+mpg"),
        "figure": ("trend", "Mean city-cycle MPG for the sampled vehicle models in each model year."),
        "select": [("trend", "Observed yearly averages"), ("slope", "Raw and adjusted slopes"), ("origin", "Period by vehicle origin")],
        "title": "How much of the fuel-economy trend remains?",
        "intro": "Compare the observed time series with the estimate that holds recorded vehicle specifications fixed.",
        "notes": [
            ("Read a partial slope", (r"\widehat{\mathrm{MPG}}=\beta_0+\beta_1\,\mathrm{year}+\gamma^\top x",),
             r"The vector \(x\) holds weight, cylinders, and origin. Moving year by one while holding \(x\) fixed changes the prediction by \(\beta_1\)."),
            ("Keep the year mix in each resample", (r"n_t^{*}=n_t",),
             r"Resampling inside each year preserves its sample size. The interval reflects variation across vehicle models within years."),
        ],
    },
    {
        "key": "co2", "slug": "mauna-loa-seasonal-co2", "run": stats.co2,
        "project": "The Seasonal Pulse in Mauna Loa CO₂",
        "subtitle": "Separate the recurring annual cycle from the long-run trend in historical readings.",
        "lead": "CO₂ at Mauna Loa rises and falls within each year while its annual baseline shifts upward. I measured those two patterns on separate scales.",
        "method": "I averaged available weekly readings within each month and used the complete calendar years from 1965 to 2001. Annual values give the twelve month means equal weight. To estimate the seasonal cycle, I subtracted each year's annual mean from its twelve months and averaged the departures by month.",
        "read": "The annual series and the seasonal departures use the same measurements with a different reference level. The short-window slopes show how trend estimates change with the chosen window.",
        "guide": [("Weekly readings", "Make one mean per calendar month."), ("Annual baseline", "Average the twelve monthly means for each year."), ("Seasonal departure", "Compare months after subtracting their own year's baseline.")],
        "source": ("Mauna Loa historical readings · statsmodels dataset documentation", "https://www.statsmodels.org/stable/datasets/generated/co2.html"),
        "figure": ("annual", "Annual mean CO₂ at Mauna Loa from 1965 through 2001."),
        "select": [("annual", "Annual levels"), ("season", "Seasonal cycle"), ("growth", "Trend by fit window")],
        "title": "What is left after subtracting the annual trend?",
        "intro": "Compare annual concentrations, typical departures by month, and growth estimates across shorter windows.",
        "notes": [
            ("Average the months equally", (r"\bar C_y=\frac{1}{12}\sum_{m=1}^{12}C_{ym}",),
             r"The annual baseline gives February and March equal weight after each month has its own mean."),
            ("Remove each year's baseline", (r"s_m=\frac{1}{Y}\sum_y(C_{ym}-\bar C_y)",),
             r"The average departure \(s_m\) keeps the repeating within-year cycle visible while taking out each year's level."),
        ],
    },
]

VISUAL_DEMOS = [
    {
        "key": "bayes-update", "slug": "bayesian-update", "project": "Bayesian Update Lab",
        "title": "What changed after seeing the data?",
        "intro": "Pick a prior belief, then change the number of trials and successes. Compare the first guess with the updated distribution.",
        "description": "The curves share the same probability axis. Read the 95% interval below the chart.",
        "primary": True,
        "select": ("Prior", [("uniform", "Uniform · Beta(1, 1)"), ("high", "Higher success · Beta(6, 2)"),
                              ("low", "Lower success · Beta(2, 6)"), ("centered", "Centered · Beta(10, 10)")]),
        "slider": ("Trials", 1, 60, 1, 12),
        "extra_slider": ("Successes", 0, 12, 1, 7),
        "notes": [
            ("Add successes and failures", (r"p\mid s,n\sim\operatorname{Beta}(\alpha+s,\beta+n-s)",),
             r"The two prior parameters act like earlier evidence. The new trials add \(s\) successes and \(n-s\) failures."),
            ("Read the center and the spread", (r"\mathbb{E}[p\mid s,n]=\frac{\alpha+s}{\alpha+\beta+n}",),
             r"The equal-tail interval leaves 2.5% of the posterior mass on either side. Increasing the number of observed trials can make it narrower."),
        ],
    },
    {
        "key": "threshold-lab", "slug": "threshold-and-prevalence", "project": "Threshold and Prevalence Lab",
        "title": "Why can precision drop with the same model?",
        "intro": "Change the decision cutoff and the share of positives. See which rates move even though the score distributions stay fixed.",
        "description": "This demonstration uses two fixed, idealized score distributions. Counts are expected per 1,000 cases.",
        "primary": True,
        "select": ("Positive cases in the population", [("20", "20% positive"), ("5", "5% positive"), ("50", "50% positive")]),
        "slider": ("Score cutoff", 1, 99, 1, 55),
        "notes": [
            ("Separate rates from prevalence", (r"\mathrm{TPR}=1-t^3,\qquad\mathrm{FPR}=(1-t)^3",),
             r"The two score distributions define these rates at a cutoff \(t\). Changing the makeup of the population preserves the conditional rates."),
            ("Include prevalence in precision", (
                r"\mathrm{Precision}=\frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR}+(1-\pi)\,\mathrm{FPR}}",
            ),
             r"When positives are rare, the false positives can make up a large share of the alerts. Here \(\pi\) is prevalence."),
        ],
    },
]


def guide_markup(steps):
    items = "\n".join(f"  <li><strong>{escape(heading)}</strong><span>{escape(detail)}</span></li>" for heading, detail in steps)
    return f'<ol class="reading-guide" aria-label="How the comparison works">\n{items}\n</ol>'


def companion_pages():
    return [
        {**case, "description": case["figure"][1], "select": ("Measure", case["select"])}
        for case in CASES
    ] + VISUAL_DEMOS


def plot_data():
    return {case["key"]: case["run"]()["plots"] for case in CASES}


def write_reports():
    fence = chr(96) * 3
    for case in CASES:
        slug = case["slug"]
        operation = case["run"]
        module = operation.__module__.split(".")[-1]
        figure, caption = case["figure"]
        label, source = case["source"]
        illustration = ""
        if "illustration" in case:
            caption_text, call, import_line = case["illustration"]
            illustration = f"""
{fence}{{python}}
#| label: fig-{slug}-example
#| fig-cap: "{caption_text}"
#| fig-alt: "Three small grayscale grids showing a clean handwritten digit, a one-column shift to the right, and pixels perturbed with noise."
{import_line}

{call}
{fence}
"""
        body = f"""---
title: "{case['project']}"
subtitle: "{case['subtitle']}"
jupyter: python3
---

{case['lead']}

[Math & interactive plots](../math/{slug}.html){{.math-shortcut}}

## How I set up the comparison

{guide_markup(case["guide"])}

{case['method']}

## Results

{fence}{{python}}
#| output: asis
from studies.{module} import {operation.__name__}
from studies.lab_output import display_plot, display_tables

study = {operation.__name__}()
print(study["takeaway"])
display_tables(study)
{fence}
{illustration}
{fence}{{python}}
#| label: fig-{slug}
#| fig-cap: "{caption}"
#| fig-alt: "{caption} Numeric values appear in the results and companion plot."
display_plot(study["plots"]["{figure}"])
{fence}

## Reading the results

{case['read']}

## Sources and code

- [{label}]({source})
- [Analysis code, document source, and reproduction instructions](https://github.com/AdanD9/deepdataanalysis/tree/main/research-source)
"""
        (HERE / f"{slug}.qmd").write_text(body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_reports()
