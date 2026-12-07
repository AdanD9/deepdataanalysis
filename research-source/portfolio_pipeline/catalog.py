"""The public project catalog and the contracts each pipeline documents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    key: str
    title: str
    description: str
    color: str


TOPICS = (
    Topic("finance", "Finance", "Credit risk, bank campaigns, market volatility, and historical rates.", "#196452"),
    Topic("sports", "Sports", "Baseball performance and football results tested across seasons.", "#225b86"),
    Topic("health", "Health & Medicine", "Historical clinical and survey data, with cohort definitions and uncertainty made explicit.", "#26727a"),
    Topic("climate-energy", "Climate & Energy", "Energy demand, atmospheric measurements, and historical climate signals.", "#466631"),
    Topic("transportation", "Transportation", "Vehicle efficiency, demand forecasts, airline delays, and route networks.", "#315987"),
    Topic("retail-marketing", "Retail & Marketing", "Customer behavior, store sales, and order-level demand.", "#9b4e35"),
    Topic("public-policy", "Public Policy & Economics", "Education, labor, longevity, and policy comparisons.", "#694f89"),
    Topic("food-ecology", "Food & Ecology", "Food quality, field trials, animal growth, and ecological measurements.", "#5e6d32"),
    Topic("computing", "Computing & Data Tools", "Machine learning experiments, graph analytics, and interactive tools.", "#494e8c"),
)


@dataclass(frozen=True)
class Project:
    slug: str
    topic: str
    module: str
    title: str
    question: str
    source_ids: tuple
    source_label: str
    source_url: str
    prepare: str
    assess: str
    read: str
    formula: str
    entry: str = ""
    companion: str = ""

    @property
    def browser(self):
        return self.module == "browser"


R = "https://vincentarelbundock.github.io/Rdatasets/doc"
V = "https://vega.github.io/vega-datasets/datasets"
U = "https://archive.ics.uci.edu/dataset"
SKLEARN = "https://scikit-learn.org/stable/modules/generated"
LAHMAN = "https://sabr.org/lahman-database/"
FOOTBALL = "https://github.com/openfootball/football.json"


def prior(topic, slug, title, question, ids, source, prepare, assess, read, formula, *, entry=None):
    return Project(slug, topic, "legacy", title, question, ids, *source, prepare, assess, read, formula,
                   entry or f"research/{slug}.html", f"math/{slug}.html")


def demo(slug, title, question, prepare, assess, read, formula, *, primary=False):
    entry = f"math/{slug}.html" if primary else f"mini-projects/{slug}/index.html"
    return Project(slug, "computing", "browser", title, question, (), "Built-in example and visitor inputs", "",
                   prepare, assess, read, formula, entry, "" if primary else f"math/{slug}.html")


def batch(topic, module, slug, title, question, ids, source, prepare, assess, read, formula):
    return Project(slug, topic, module, title, question, ids, *source, prepare, assess, read, formula)


FINANCE = (
    prior("finance", "bank-marketing-drift", "Bank Marketing Under Distribution Shift",
          "How should a bank prioritize outreach when subscription rates move over time?",
          ("bank.zip",), ("UCI Bank Marketing", f"{U}/222/bank+marketing"),
          "Keep customer contact order and build a pre-call feature set. Exclude call duration from the usable models.",
          "Fit on the first 55%, correct the probability intercept on the next 20%, and compare rankings and calibration on the last 25%.",
          "Use average precision and capture to compare call lists. Use Brier score and observed prevalence to check the probabilities.", "brier"),
    batch("finance", "markets_sports", "credit-risk-benchmark", "Credit Risk on Historical Loans",
          "How well do simple and nonlinear models distinguish outcomes in a historical credit sample?",
          ("credit-risk.zip",), ("UCI South German Credit", f"{U}/573/south%2Bgerman%2Bcredit%2Bupdate"),
          "Keep duration, coded amount, and installment band numeric. Encode account status, credit history, purpose, and savings as categories.",
          "Split into 750 fit and 250 held-out loans, comparing the sample prevalence, logistic regression, and boosted trees. Audit error by loan duration.",
          "The source oversampled adverse outcomes. Read calibration against this sample and treat the exported logistic model as a research benchmark.", "brier"),
    batch("finance", "markets_sports", "equity-volatility", "Can Past Volatility Predict the Next Month?",
          "Can past price movement improve on a baseline for next-month absolute returns?",
          ("historical-stocks.csv",), ("Vega historical stocks", f"{V}/stocks/"),
          "Align five monthly price series on common months. Calculate absolute returns in percentage points and lag each feature before using it.",
          "Keep the last quarter of distinct months together in the holdout and compare a training median, ridge, and boosted trees. Break released model error down by ticker.",
          "The target describes the size of a move. The held-out table shows whether complexity adds value during this specific historical period.", "mae"),
    batch("finance", "markets_sports", "portfolio-diversification", "Diversification Under Historical Stress",
          "Did weights chosen on earlier data reduce volatility in the later period?",
          ("historical-stocks.csv",), ("Vega historical stocks", f"{V}/stocks/"),
          "Align complete monthly returns for all five tickers. Estimate covariance from the first 65% of months, then freeze an equal-weight and a long-only minimum-variance mix.",
          "Require weights to sum to one and cap any position at 60%. Replay monthly rebalancing on the later observations and measure realized volatility and drawdown.",
          "The drawdown view shows when each mix fell below its previous peak. Results are gross of trading costs and use this fixed historical universe.", "variance"),
    batch("finance", "markets_sports", "inflation-and-real-rates", "Inflation and Real Interest Rates",
          "How did short-term nominal rates compare with inflation across historical U.S. regimes?",
          ("us-macrodata.csv",), ("Statsmodels U.S. macroeconomic data", "https://www.statsmodels.org/stable/datasets/generated/macrodata.html"),
          "Use quarterly CPI and Treasury bill rates. Derive inflation from the same quarter a year earlier and compute the spread in percentage points.",
          "Compare quarters below 2%, between 2% and 4%, and above 4%. Count how often the proxy was negative and report each band’s sample size.",
          "The spread uses realized year-over-year inflation. Read it as a comparison with the cost of living in the preceding year.", "real_rate"),
)

SPORTS = (
    prior("sports", "batting-average-shrinkage", "When Is a Batting Average Ready to Trust?",
          "Can shrinking early batting averages improve next-season predictions?",
          ("lahman-batting.csv",), ("SABR Lahman Baseball Database", LAHMAN),
          "Combine a player’s stints before calculating their season average. Pair adjacent seasons with at least 20 and 100 at-bats respectively.",
          "Choose the prior strength using seasons through 2004, then measure actual next-season error for later pairs and break it down by at-bat volume.",
          "Compare the change in error for the smallest groups with the change for everyday hitters.", "shrink"),
    batch("sports", "markets_sports", "baseball-run-differential", "What Run Differential Explains About Wins",
          "How close do runs scored and allowed get to a team’s actual win total?",
          ("lahman-teams.csv",), ("SABR Lahman Baseball Database", LAHMAN),
          "Keep AL and NL team-seasons with at least 100 games. Derive win share from wins and losses and pair it with the season’s runs for and against.",
          "Choose an exponent on 1980–2014 data. Compare a league midpoint, the classic exponent of two, and the fitted exponent on seasons since 2015.",
          "The large-error table shows teams whose record diverged most from the estimate. Both sides use full-season data, so this is a season reconstruction.", "runs"),
    batch("sports", "markets_sports", "pitcher-strikeout-forecast", "Forecasting Pitcher Strikeout Rates",
          "How much can a pitcher’s recent workload and rates predict their strikeouts next season?",
          ("lahman-pitching.csv",), ("SABR Lahman Baseball Database", LAHMAN),
          "Combine pitching stints and require 120 outs in both adjacent seasons. Convert strikeouts, walks, and home runs to rates per nine innings.",
          "Set aside later predictor seasons and leave one intervening season unused. Compare median, ridge, and boosting and export the earlier-data ridge fit.",
          "Read error in strikeouts per nine innings. The evaluation cohort consists of pitchers who reached the workload threshold again.", "mae"),
    batch("sports", "markets_sports", "baseball-aging-curves", "How Hitters Change as They Age",
          "How does the same hitter’s batting average change from one season to the next at different ages?",
          ("lahman-batting.csv", "lahman-people.csv"), ("SABR Lahman Baseball Database", LAHMAN),
          "Aggregate player-seasons and keep consecutive years with at least 100 at-bats each. Approximate age as season year minus birth year.",
          "Compare each player to their own previous season and resample player pairs within each age to estimate uncertainty.",
          "Check counts alongside the curve. The comparison describes hitters with enough playing time in consecutive years.", "paired"),
    batch("sports", "markets_sports", "football-home-advantage", "Home Advantage Across Football Leagues",
          "How often did home teams win in the recorded European league matches?",
          ("football-results.json",), ("OpenFootball results via Vega", FOOTBALL),
          "Parse kickoff dates, remove duplicate scores, and derive win, draw, and goal margin for the home team.",
          "Aggregate by league and bootstrap recorded matches within each league. Report the draws and goals alongside the home win share.",
          "Win share measures outright wins. The intervals describe match resampling within this snapshot and overlaps matter more than small ranking changes.", "fraction"),
    batch("sports", "markets_sports", "football-elo-predictions", "Football Ratings That Update After Each Match",
          "Do form-adjusted team ratings beat a fixed league home prior on later fixtures?",
          ("football-results.json",), ("OpenFootball results via Vega", FOOTBALL),
          "Sort fixtures by date, assign a 1,500-point initial rating per league and team, and use a 60-point home adjustment.",
          "Choose the update rate on earlier matches. Predict each test day before adding any of its results, then update ratings for the next day.",
          "The score is 1 for a win, 0.5 for a draw, and 0 for a loss. The prediction is the expected home score on that scale.", "elo"),
)

HEALTH = (
    prior("health", "breast-cancer-classification", "Breast Cancer Classification",
          "How did a neural network and logistic regression compare on the same held-out breast-mass samples?",
          ("sklearn:breast_cancer",), ("Wisconsin Diagnostic Breast Cancer, UCI", f"{U}/17/breast+cancer+wisconsin+diagnostic"),
          "Use 30 numeric nucleus measurements and recode malignant as positive. Standardize inside each fit and preserve the stratified split.",
          "Cross-validate the neural network on the training cohort and compare both models on the same 114 cases. Audit sensitivity across score thresholds.",
          "Read error counts alongside ROC AUC. Two scorers can rank cases similarly and produce different decisions at a fixed cutoff.", "recall",
          entry="index.html#breastCancerModal"),
    batch("health", "health_environment", "diabetes-progression", "Diabetes Progression Benchmark",
          "How much do baseline measurements improve estimates of a one-year progression score?",
          ("sklearn:diabetes",), ("Diabetes dataset, scikit-learn", f"{SKLEARN}/sklearn.datasets.load_diabetes.html"),
          "Load 442 unscaled baseline records and numeric measurements, keeping the dataset’s one-year progression score separate.",
          "Fit a median, ridge, and boosted trees on the training split. Measure MAE and RMSE on 111 held-out records and audit errors by original BMI band.",
          "The benchmark predicts this dataset’s progression score. Outcome bands show where predictions compress extreme values.", "mae"),
    batch("health", "health_environment", "heart-failure-outcomes", "Heart Failure Outcomes From Baseline Records",
          "How do baseline models compare when follow-up length is kept out of the features?",
          ("heart-failure.zip",), ("UCI Heart Failure Clinical Records", f"{U}/519/heart%2Bfailure%2Bclinical%2Brecords"),
          "Parse the cohort of 299 patients and keep age, lab values, and recorded baseline risk factors. Retain follow-up time only for a separate descriptive table.",
          "Compare a prevalence baseline, logistic model, and boosted trees on a stratified holdout. Read the probability calibration and errors by age band.",
          "Follow-up lengths vary, so the recorded outcome is the event during this cohort’s observed follow-up. Calibration describes that endpoint.", "brier"),
    batch("health", "health_environment", "doctor-visit-demand", "Modeling Doctor Visit Counts",
          "Which models handle a utilization survey with a large share of zero visits?",
          ("doctor-visits.csv",), ("AER DoctorVisits survey data", f"{R}/AER/DoctorVisits.html"),
          "Use Australian survey records with age, income, illness, activity restrictions, and chronic conditions. Check the count distribution.",
          "Fit a median baseline, regularized Poisson model, and boosted trees with Poisson loss. Compare out-of-sample MAE and RMSE on the same holdout.",
          "A model can do well on absolute error simply by predicting zero often. Read RMSE and the observed count table alongside MAE.", "poisson"),
    batch("health", "health_environment", "prenatal-birth-weight", "Prenatal Records and Birth Weight",
          "How does a difference in birth weights change after accounting for recorded maternal characteristics?",
          ("birth-weight.csv",), ("MASS Birthwt cohort", f"{R}/MASS/birthwt.html"),
          "Use birth weight in grams, maternal age and weight, recorded smoking, and prior premature labor. Compare the same complete-case cohort throughout.",
          "Compare means in two maternal-weight bands. Estimate an adjusted recorded-smoking coefficient and resample records to assess its uncertainty.",
          "The estimates are associations in the historical hospital sample and the table shows how many births contribute to each comparison.", "ols"),
    batch("health", "health_environment", "sleep-loss-reaction-time", "Reaction Times Over a Sleep Restriction Study",
          "How did reaction times change relative to each participant’s own first day?",
          ("sleep-study.csv",), ("lme4 Sleepstudy", f"{R}/lme4/sleepstudy.html"),
          "Build a participant-by-day panel from the recorded reaction times. Retain participants with every study day represented.",
          "Compute change from day zero within each participant. Bootstrap whole participant trajectories so measurements from the same person stay together.",
          "The average curve tracks change from each person’s reference point. The checkpoint table shows the variation behind that average.", "paired"),
)

CLIMATE = (
    prior("climate-energy", "building-energy-demand", "Heating and Cooling in Unseen Buildings",
          "How accurately can models predict energy loads for a building form held out as a group?",
          ("energy-efficiency.zip",), ("UCI Energy Efficiency", f"{U}/242/energy+efficiency"),
          "Use the 768 Ecotect simulations and keep every glazing and orientation variant of a building form together.",
          "Leave one of the twelve forms out in each fold and compare a training-only median, ridge, and boosting.",
          "Use per-form error to see where a good average hides a difficult geometry.", "mae"),
    prior("climate-energy", "mauna-loa-seasonal-co2", "The Seasonal Pulse in Mauna Loa CO₂",
          "How large is the repeating seasonal cycle compared with the multidecade increase?",
          ("mauna-loa.csv",), ("Scripps Mauna Loa series via Statsmodels", "https://www.statsmodels.org/stable/datasets/generated/co2.html"),
          "Collapse weekly records to monthly means and keep the historic window of complete years used by the study.",
          "Give every month equal weight in its annual baseline, then compare month-specific departures and trend estimates across fit windows.",
          "The seasonal departure removes each year’s overall level. Compare its swing in ppm with the change in the annual series.", "seasonal"),
    batch("climate-energy", "health_environment", "electricity-demand-and-heat", "Electricity Demand When Temperatures Move",
          "Does a separate representation of hot and cool days improve late-period electricity estimates?",
          ("electricity-daily.csv",), ("FPP2 Australian daily electricity demand", "https://pkg.robjhyndman.com/fpp2/reference/elecdaily.html"),
          "Use the recorded daily temperature and workday flag. Convert temperatures to departures above and below an 18 °C reference.",
          "Fit on early rows and hold the last 92 days out together. Compare a constant baseline, ridge, and boosted trees and audit workday error.",
          "The estimates condition on temperature. For a forward run, use weather inputs available at the time of the forecast.", "mae"),
    batch("climate-energy", "health_environment", "el-nino-anomaly", "Forecasting Pacific Temperature Anomalies",
          "How much information does last month’s anomaly provide after accounting for the seasonal cycle?",
          ("el-nino.csv",), ("Statsmodels El Niño sea surface temperatures", "https://www.statsmodels.org/stable/datasets/generated/elnino.html"),
          "Reshape the month columns into a series and estimate a separate monthly mean from the years before 2000.",
          "Freeze that climatology and compare zero anomaly, previous anomaly, and a fitted lag-1 regression on later months.",
          "The horizon is one month. Each forecast uses the previous observed month, and the plot shows where rapid changes outrun the model.", "ar"),
    batch("climate-energy", "health_environment", "urban-ozone-and-heat", "Ozone, Wind, and Heat in New York",
          "How well do weather measurements explain ozone levels in the later part of the 1973 sample?",
          ("air-quality.csv",), ("R airquality dataset", f"{R}/datasets/airquality.html"),
          "Keep days with observed ozone and use solar radiation, wind, and temperature. Impute missing predictor values inside the fit.",
          "Hold August and September out together. Compare training median, ridge, and boosting, then report late-month errors.",
          "The holdout tests a different part of the same year. Errors are in parts per billion of observed ozone.", "mae"),
)

TRANSPORT = (
    prior("transportation", "bike-demand-intervals", "Bike Demand Under Seasonal Shift",
          "Do hourly bike demand intervals keep their coverage during rush hours and wet weather?",
          ("seoul-bike.zip",), ("UCI Seoul Bike Sharing Demand", f"{U}/560/seoul+bike+sharing+demand"),
          "Filter to operating hours, preserve time order, and build calendar and recorded-weather features.",
          "Fit on the earliest hours, calibrate on a middle time window, and measure coverage, width, and missed sides on later hours.",
          "Compare rush-hour results with the 90% target alongside interval width and which side of the band undercovered.", "coverage"),
    prior("transportation", "fuel-economy-and-vehicle-weight", "Fuel Economy and the Changing Car Fleet",
          "How much of an observed rise in fuel economy changes after adjusting for fleet composition?",
          ("auto-mpg.zip",), ("UCI Auto MPG", f"{U}/9/auto+mpg"),
          "Parse model year, miles per gallon, weight, cylinder count, and origin. Keep the original year groups intact.",
          "Compare a raw year slope and a slope adjusted for weight, cylinders, and origin. Bootstrap within model year.",
          "Read the two slopes as responses to different questions about the recorded 1970–82 fleet.", "ols"),
    batch("transportation", "health_environment", "flight-arrival-delays", "Flight Delay Risk on Later Departures",
          "Can route and time fields improve on the historical rate of delays of at least 15 minutes?",
          ("flight-delays.json",), ("Vega U.S. flight delays sample", f"{V}/flights_20k/"),
          "Parse the recorded time and airport identifiers and derive hour and weekday. Keep reported delay separate from the predictors.",
          "Hold the last quarter of distinct dates out. Compare prevalence, logistic regression, and boosted trees and audit probability error by distance band.",
          "Read calibration and Brier score together. The threshold counts delay events in this historical flight sample.", "brier"),
    batch("transportation", "health_environment", "airport-network-connectivity", "Which Airports Have Broad Nonstop Reach?",
          "How much does flight-volume concentration change the impression left by destination count alone?",
          ("airport-routes.csv",), ("Vega U.S. flight counts by route", f"{V}/flights_airport/"),
          "Aggregate directional route counts, discard self-routes and nonpositive totals, and normalize flight counts within each origin.",
          "Compare distinct destinations with effective destinations and export one record per origin. Audit total captured flights and routes by origin.",
          "Effective destinations expresses route concentration as an equivalent network with equal traffic to every destination.", "hhi"),
    batch("transportation", "health_environment", "gas-prices-and-driving", "Gas Prices and Changes in Driving",
          "How did changes in gasoline prices and recorded driving move together from one year to the next?",
          ("driving-and-gas.json",), ("Vega driving and gas price historical series", f"{V}/driving/"),
          "Sort the annual observations and difference each series once to compare changes on a common year.",
          "Fit the first-difference association and resample consecutive five-year blocks to preserve nearby years’ relationships.",
          "Read the direction and size of the association alongside its interval. The paired changes do not isolate a price intervention.", "ols"),
)

RETAIL = (
    prior("retail-marketing", "retail-segments", "Do Retail Segments Predict Repeat Purchasing?",
          "Do stable customer segments beat simple purchase-history measures for predicting who returns?",
          ("online-retail.zip",), ("UCI Online Retail", f"{U}/352/online+retail"),
          "Clean invoice lines and build a September 2011 snapshot of historical recency, frequency, and spend.",
          "Fit K-means using only the snapshot, examine stability over ten subsamples, then evaluate 90-day repeat behavior.",
          "Compare the segment’s share of buyers and receipts with the ranking power of simple invoice counts.", "ap"),
    batch("retail-marketing", "business_society", "market-basket-affinity", "Which Products Are Bought Together?",
          "Do product pairs that looked strong in old baskets keep appearing together in later orders?",
          ("online-retail.zip",), ("UCI Online Retail", f"{U}/352/online+retail"),
          "Keep positive retail lines, remove canceled invoices, and deduplicate each product within its basket. Select the 60 most common stock codes before September.",
          "Rank supported pairs by training lift, requiring at least 20 joint baskets. Recount the frozen pairs in later baskets.",
          "Use pair counts with lift. High lift can come from products that seldom sell even when the pattern repeats.", "lift"),
    batch("retail-marketing", "business_society", "seasonal-retail-demand", "Weekly Retail Demand Forecasts",
          "Which simple inventory baseline held up best during the retailer’s late-period weeks?",
          ("online-retail.zip",), ("UCI Online Retail", f"{U}/352/online+retail"),
          "Sum positive quantities by completed business week. Drop the partial endpoints and build only forecasts based on earlier completed weeks.",
          "Walk forward on the last quarter of forecastable weeks. Compare last week, a four-week median, and an eight-week mean.",
          "The chart shows which rules respond faster to sudden volume changes. Signed error shows systematic under- or overestimation.", "mae"),
    batch("retail-marketing", "business_society", "orange-juice-choice", "Brand Choice, Loyalty, and Discounts",
          "How well do price, promotions, and loyalty predict which juice brand customers purchase?",
          ("orange-juice.csv",), ("ISLR OJ purchase data", f"{R}/ISLR/OJ.html"),
          "Set the Citrus Hill purchase indicator aside as the outcome. Use the recorded price gap, loyalty, coupon percentages, and store context.",
          "Split on purchase week. Compare historical prevalence, logistic regression, and boosted trees, and audit probability error by store group.",
          "Probability calibration shows whether predicted demand closely tracks observed brand choice on the later weeks.", "brier"),
    batch("retail-marketing", "business_society", "in-store-sales-drivers", "Predicting In-Store Sales",
          "How much signal do price, advertising, and shelf location add in a simulated store panel?",
          ("carseat-sales.csv",), ("ISLR Carseats simulated data", f"{R}/ISLR/Carseats.html"),
          "Use the simulated store records and keep unit sales as the outcome. Preserve pricing, local population, advertising, and shelf placement as inputs.",
          "Reserve 100 locations in a seeded holdout. Compare a median baseline, ridge, and boosted trees, and group the released model’s error by shelf location.",
          "MAE is measured in thousands of units for these simulated stores. The group table checks for uneven error across shelf placements.", "mae"),
)

POLICY = (
    prior("public-policy", "job-training-effects", "Can Survey Controls Recover a Training Effect?",
          "Can an observational comparison recover the earnings difference seen in a randomized job-training study?",
          ("nswre74_treated.txt", "nswre74_control.txt", "cps3_controls.txt"), ("National Supported Work and CPS3 data", "https://users.nber.org/~rdehejia/nswdata2.html"),
          "Keep the 185 treated participants fixed and build separate comparisons with randomized controls and a CPS3 survey sample.",
          "Cross-fit outcome and propensity models before weighting. Compare estimates, balance, effective sample size, and sensitivity to extreme weights.",
          "The randomized result anchors the comparison and the weight diagnostics show how strongly the observational estimate depends on a handful of controls.",
          "effective_n"),
    prior("public-policy", "life-expectancy-and-population", "Life Expectancy and the Weight of Population",
          "How much of a historical increase came from improvement within countries rather than shifts in population share?",
          ("gapminder.tsv",), ("Gapminder panel", "https://www.gapminder.org/data/"),
          "Align the same 142 countries at both endpoints and calculate population-weighted and equal-country means.",
          "Decompose the gap exactly into within-country changes and a composition term. Compare continent-specific changes using their own weights.",
          "Coverage refers to the countries in the panel and the two weights answer different aggregate questions.", "decomposition"),
    batch("public-policy", "business_society", "wage-gap-decomposition", "Union Wages and Occupational Mix",
          "How much of the observed union wage gap remains when occupations are compared on the same weights?",
          ("wages.csv",), ("AER 1985 Current Population Survey wage sample", f"{R}/AER/CPS1985.html"),
          "Group hourly wages by broad occupation and union status and record sample size, mean wage, and the occupation share within each group.",
          "Use average occupation weights and average wage levels to decompose the aggregate gap. Verify the components add back to the observed gap.",
          "Small cells can move the decomposition. Read the occupation contributions alongside their counts before comparing the components.", "decomposition"),
    batch("public-policy", "business_society", "college-distance-and-schooling", "College Distance and Years of Education",
          "How do schooling outcomes and prediction error vary with distance to a college?",
          ("college-access.csv",), ("AER CollegeDistance", f"{R}/AER/CollegeDistance.html"),
          "Preserve distance in its original units of tens of miles. Use test scores, tuition, labor-market variables, and family background as features.",
          "Hold a quarter of student records out and compare baseline, ridge, and boosting. Report observed attainment and released-model error by distance band.",
          "A distance group can have different attainment and different prediction error. The outputs show both without treating distance as randomly assigned.", "mae"),
    batch("public-policy", "business_society", "seat-belt-policy", "Seat Belt Enforcement and Road Fatalities",
          "How does the measured association change after accounting for stable state differences and national year shocks?",
          ("seat-belts.csv",), ("AER U.S. seat-belt enforcement panel", f"{R}/AER/USSeatBelts.html"),
          "Use the balanced 1983–97 state panel, scale the fatality rate to 100 million miles, and encode primary and secondary enforcement.",
          "Compare pooled, state-effect, and state-and-year-effect estimates. Compute each interval from standard errors clustered by state.",
          "The primary coefficient is relative to the no-enforcement category. A change after adjustment is evidence of sensitivity to specification.", "ols"),
)

FOOD = (
    prior("food-ecology", "wine-quality-transfer", "Can a Red-Wine Model Rate White Wine?",
          "How well do models transfer when the chemistry inputs match but the production process changes?",
          ("wine-quality.zip",), ("UCI Wine Quality", f"{U}/186/wine+quality"),
          "Group identical chemistry profiles within wine color before splitting. Evaluate both fits on the same test records for each color.",
          "Compare a median baseline, ridge, and boosting. Report MAE and signed error separately for the four train-to-test combinations.",
          "Hold the test color fixed when comparing transfer so the difference reflects which color the model saw in training.", "mae"),
    prior("food-ecology", "dry-bean-classification", "Recognizing Dry Bean Varieties",
          "How much accuracy can a model gain among the grains it accepts at a higher cutoff?",
          ("dry-bean.zip",), ("UCI Dry Bean Dataset", f"{U}/602/dry+bean+dataset"),
          "Group identical feature profiles before splitting the 13,611 observations. Fit class probabilities from sixteen grain measurements.",
          "Compare logistic and random-forest models. Report per-variety recall and the coverage-versus-accuracy trade-off at multiple thresholds.",
          "A high score cutoff changes both how many grains are sent for review and how reliable the accepted labels are.", "recall"),
    prior("food-ecology", "penguin-size-by-species", "Flipper Length and Penguin Body Mass",
          "How does the body mass relationship change when penguins are compared within species?",
          ("penguins.csv",), ("Palmer Station LTER penguin observations", "https://allisonhorst.github.io/palmerpenguins/"),
          "Keep observed flipper and body mass measurements, then center the two measurements within each species.",
          "Fit pooled and within-species slopes and bootstrap observations within species to keep their sample structure.",
          "The pooled slope mixes variation within and between species. Compare effect sizes in grams per 10 millimeters.", "ols"),
    batch("food-ecology", "business_society", "barley-variety-trials", "Barley Yield Across Field Trials",
          "Which varieties stay near the top when growing conditions change across sites and years?",
          ("barley-yields.json",), ("Historical barley field trials, Vega", f"{V}/barley/"),
          "Build a complete panel of variety yield for each site-year trial. Divide each yield by its own trial block’s average.",
          "Rank on the mean relative yield and then rerun the ranking with each trial left out in turn.",
          "A variety with a high average and a narrow leave-one-block range depends less on one unusual trial.", "normalization"),
    batch("food-ecology", "business_society", "feed-and-chick-growth", "Feed Comparisons From Paired Growth Records",
          "How do four feeds compare on the same chicks’ change from day zero to day 21?",
          ("chick-growth.csv",), ("R ChickWeight experiment", f"{R}/datasets/ChickWeight.html"),
          "Pivot weights by chick and study day. Define each chick’s change as day 21 minus day zero and record how many lack an endpoint by diet.",
          "Compare mean gains across feeds and bootstrap whole chicks within their diet group.",
          "Check the paired endpoint count when comparing the gains, since missing final measurements can change the group averages.", "paired"),
)

COMPUTING = (
    prior("computing", "digit-recognition-under-shift", "Digit Recognition Under a One-Pixel Shift",
          "Does shifting the same test images expose a failure that training augmentation can repair?",
          ("sklearn:digits",), ("Scikit-learn handwritten digits", f"{SKLEARN}/sklearn.datasets.load_digits.html"),
          "Use a shared stratified split of handwritten 8×8 digits. Shift or perturb only copies of the test images and keep the original labels.",
          "Compare clean-trained logistic and RBF SVM fits with a second RBF model that sees shifted training copies. Read per-digit recall on the same holdout.",
          "The side-by-side pixel guide shows the edit directly. The clean and noisy results let you check whether the targeted repair changed other conditions.", "recall"),
    prior("computing", "email-network", "What Can an Email Network Reveal?",
          "How closely does email graph structure match departments, and which links can simple scores recover?",
          ("email-Eu-core.txt.gz", "email-Eu-core-department-labels.txt.gz"), ("Stanford SNAP email-Eu-core", "https://snap.stanford.edu/data/email-Eu-core.html"),
          "Collapse reciprocal edges, remove self-links, and retain labeled people including isolated nodes.",
          "Compare community label agreement and recover withheld links with random versus two-hop candidate nonedges.",
          "The harder candidate pool helps show which scores distinguish plausible connections from convenient negatives.", "ap"),
    demo("csv-quicklook", "CSV Quicklook", "How quickly can you inspect missingness and distribution before cleaning a file?",
         "Read a comma-separated file of at most 2 MB, using the first record for headers and handling quoted fields and row boundaries.",
         "Profile filled and blank cells by column; distinguish numeric from text values and keep filtering and sorting in browser memory.",
         "A high fill rate addresses completeness, while a column’s range and median can reveal values that deserve a closer look.", "fraction"),
    demo("dice-roll-lab", "Dice Roll Lab", "How do hand rolls and a reproducible simulation compare with exact dice probabilities?",
         "Use unbiased random bytes for physical tray rolls, a separate seed for simulations, and a chosen tray size.",
         "Record full tray rolls by dice count, compute exact counts by convolution, and compare simulated and exact shares.",
         "Watch how gaps between observed and exact shares vary as you change the number of rolls, and distinguish a single reroll from a full tray trial.", "dice"),
    demo("outlier-explorer", "Outlier Explorer", "How do unusual observations affect the center of a dataset?",
         "Accept 4–200 finite numbers, sort them, and estimate quartiles with linear interpolation.",
         "Use the interquartile fences to identify observations outside either bound. Compare mean and median with and without flagged values.",
         "Flagged points are a prompt to inspect the input. The mean and median table shows how strongly the center depends on them.", "iqr"),
    demo("bayesian-update", "Bayesian Update Lab", "How much should new evidence move a prior belief about a probability?",
         "Choose an integer-shape Beta prior. Accept a trial count and clamp the success count to the valid range.",
         "Update both shape parameters, compute posterior density on a probability grid, and use CDF inversion for equal-tail intervals.",
         "Compare the posterior interval as you add evidence with a similar observed success fraction.", "bayes", primary=True),
    demo("threshold-and-prevalence", "Threshold and Prevalence Lab", "Why can precision change when the score distributions stay the same?",
         "Set the share of positives and a score threshold in idealized, fixed score distributions.",
         "Compute conditional rates analytically and convert them to expected true and false alerts per 1,000 cases.",
         "Change prevalence at a fixed threshold to see the two rates stay fixed while precision moves.", "precision", primary=True),
)

PROJECTS = FINANCE + SPORTS + HEALTH + CLIMATE + TRANSPORT + RETAIL + POLICY + FOOD + COMPUTING
BY_SLUG = {project.slug: project for project in PROJECTS}
