from hashlib import file_digest
from html import escape
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import shutil

from matplotlib import pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PORTFOLIO_RESEARCH_DATA", PROJECT / ".data"))
UCI = "https://archive.ics.uci.edu/static/public"
SNAP = "https://snap.stanford.edu/data"
NSW = "https://users.nber.org/~rdehejia/data"
SOURCES = {
    "credit-risk.zip": ("https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip", "0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551"),
    "historical-stocks.csv": ("https://raw.githubusercontent.com/vega/vega-datasets/664c6e41292e9f0338f2f56f19c251e5766d0c3f/data/stocks.csv", "f9953ac6693e587476b4ebf2f0b00d9bb95371ca8c39da4cc6155077b3e417cd"),
    "us-macrodata.csv": ("https://raw.githubusercontent.com/statsmodels/statsmodels/6aa79f6eea597b547b5aa57cb642aaf188186a05/statsmodels/datasets/macrodata/macrodata.csv", "d93c0d3a7a77ef83c3af14e46032bb1d02ae3a512b22ab94159a8ca226fcf708"),
    "lahman-teams.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Lahman/Teams.csv", "9d1c390df5d2a422175f6bcfb56d099cfb9c5805586ba5e3f8c895a9952423ad"),
    "lahman-pitching.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Lahman/Pitching.csv", "6c45460dabbe2384b6ede22958c03f4881c0a7f249f30f02be92ce23a24d3ba8"),
    "lahman-people.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Lahman/People.csv", "33aacfdea45b8e19166e4d725191ac6b874b334260584d2999107b42cc746a81"),
    "football-results.json": ("https://raw.githubusercontent.com/vega/vega-datasets/664c6e41292e9f0338f2f56f19c251e5766d0c3f/data/football.json", "89db986ec1fe0c2ef88cc56f6c7bfb22a4928735c4d6fc0055fc2745af316f3a"),
    "heart-failure.zip": ("https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip", "f0739603e2f9573ffc7d509573cbf9bcb4cc889e4eea0f35a75bec68fc9163d7"),
    "doctor-visits.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/DoctorVisits.csv", "156452d7b7e2d5c8758517f33c19dd15443f5ab180bdefabae6da94413bd0bad"),
    "birth-weight.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/MASS/birthwt.csv", "29e8aa49c536dc72f9cbabd5658a9fd39cb5c0bd43dde4cb870f775f3fd259be"),
    "sleep-study.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/lme4/sleepstudy.csv", "20922ddc87d538bf2344f73d49000eeb2d7e14934b6191a3e071fefc329942c4"),
    "electricity-daily.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/fpp2/elecdaily.csv", "55cdd6cf1debd5fa7ac08c6ccffedefc64c3a4da7b4a2bd8e3c98f1e166aecb9"),
    "el-nino.csv": ("https://raw.githubusercontent.com/statsmodels/statsmodels/6aa79f6eea597b547b5aa57cb642aaf188186a05/statsmodels/datasets/elnino/elnino.csv", "b647be00e0fd264be9764e317e6b963f35030014ecca2b21b204521716e463ad"),
    "air-quality.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/datasets/airquality.csv", "65d2c4afd976c169af9bb0bd97e9e78e1e8a185f1b52e2e3153e30f90c7fb5f8"),
    "flight-delays.json": ("https://raw.githubusercontent.com/vega/vega-datasets/664c6e41292e9f0338f2f56f19c251e5766d0c3f/data/flights-20k.json", "52f0ddd892d4569284b845e17323abc9afb7d303ec8f63251634a20327a610bb"),
    "airport-routes.csv": ("https://raw.githubusercontent.com/vega/vega-datasets/664c6e41292e9f0338f2f56f19c251e5766d0c3f/data/flights-airport.csv", "f9f66bc27adebf459e39fbdb6d71402c4355584f27ea1062606219d771ea4bcf"),
    "driving-and-gas.json": ("https://raw.githubusercontent.com/vega/vega-datasets/664c6e41292e9f0338f2f56f19c251e5766d0c3f/data/driving.json", "25a7e2d987372c77db93a85b68ffc58c20be09870378478b2faa4d9209910c15"),
    "orange-juice.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/ISLR/OJ.csv", "f3229b1c5574f339bdbc95e517efcf8b5422c843597eb05649057afc095559c2"),
    "carseat-sales.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/ISLR/Carseats.csv", "c5f5f08e2837f7df76caaf0f71e90c018ede45215e7826a609c6578b47cd5464"),
    "wages.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/CPS1985.csv", "1b4bf681b94ecb82e534a0f97773c704205e13ccf13d273e439e44eaa9f5435c"),
    "college-access.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/CollegeDistance.csv", "7e41d11d682572b34de068b474c4d3b4e4c1778d5cce49ba73768cb10008abc7"),
    "seat-belts.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/USSeatBelts.csv", "97a83f4d0a11b11189bc945012ed91700ec89f06f5cbab3318802479eabcc67c"),
    "barley-yields.json": ("https://raw.githubusercontent.com/vega/vega-datasets/664c6e41292e9f0338f2f56f19c251e5766d0c3f/data/barley.json", "800faf5a0524e2145822a72af7821e153b80ad3433631f4bd30100b24c9fa2bc"),
    "chick-growth.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/datasets/ChickWeight.csv", "db0256706f76174732c06a29547ba3247debbbaacef488ccc255ba54fac2d703"),
    "energy-efficiency.zip": (f"{UCI}/242/energy+efficiency.zip", "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351"),
    "wine-quality.zip": (f"{UCI}/186/wine+quality.zip", "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
    "dry-bean.zip": (f"{UCI}/602/dry+bean+dataset.zip", "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"),
    "auto-mpg.zip": (f"{UCI}/9/auto+mpg.zip", "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003"),
    "penguins.csv": ("https://raw.githubusercontent.com/allisonhorst/palmerpenguins/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv", "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"),
    "gapminder.tsv": ("https://raw.githubusercontent.com/jennybc/gapminder/391b5a40d3574c3b89d889dd7d72f7f3fdb4a70c/inst/extdata/gapminder.tsv", "f74275b4a2f4a7c8e3a09a752f9d6e43d1759d78d5cbfdebaaa3e1a6efc68f78"),
    "lahman-batting.csv": ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Lahman/Batting.csv", "a4083e2d4bacf411c352686fd7c0696eaa4bc8719b718db5e9c45ac90fd95b35"),
    "mauna-loa.csv": ("https://raw.githubusercontent.com/statsmodels/statsmodels/6aa79f6eea597b547b5aa57cb642aaf188186a05/statsmodels/datasets/co2/co2.csv", "16695fa2786e53414e5a6b54767a3fdf5de99cfbc68617f69d1362d92776a92f"),
    "seoul-bike.zip": (f"{UCI}/560/seoul+bike+sharing+demand.zip", "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4"),
    "bank.zip": (f"{UCI}/222/bank+marketing.zip", "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"),
    "online-retail.zip": (f"{UCI}/352/online+retail.zip", "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"),
    "email-Eu-core.txt.gz": (f"{SNAP}/email-Eu-core.txt.gz", "4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f"),
    "email-Eu-core-department-labels.txt.gz": (f"{SNAP}/email-Eu-core-department-labels.txt.gz", "e5abe5b4581a480032a63adcf2576c161785f45692642c6ebb0b1276f0f33669"),
    "nswre74_treated.txt": (f"{NSW}/nswre74_treated.txt", "e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3"),
    "nswre74_control.txt": (f"{NSW}/nswre74_control.txt", "a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5"),
    "cps3_controls.txt": (f"{NSW}/cps3_controls.txt", "d4a5568cab4a3e6475d315fba6903495b0fe169a3d60310c628b9127be186710"),
}

BLUE = "#235b83"
GREEN = "#20776d"
ORANGE = "#a45032"
INK = "#192b40"


def dataset(name):
    url, checksum = SOURCES[name]
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / name
    if target.is_file():
        _check_hash(target, checksum)
        return target
    request = Request(url, headers={"User-Agent": "Adan D9 data science portfolio"})
    with NamedTemporaryFile(dir=DATA, prefix=name, suffix=".part", delete=False) as file:
        temporary = Path(file.name)
    try:
        with urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        _check_hash(temporary, checksum)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _check_hash(path, expected):
    with path.open("rb") as stream:
        observed = file_digest(stream, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(f"Data checksum changed for {path.name}. Check the original source.")


def table(frame, label, digits=3):
    content = frame.to_html(index=False, border=0, classes="research-table", na_rep="—",
                            float_format=lambda value: f"{value:,.{digits}f}")
    region = f'<div class="table-scroll" tabindex="0" role="region" aria-label="{escape(label, quote=True)}">'
    print(f"\n```{{=html}}\n{region}\n{content}\n</div>\n```\n")


def chart_style():
    plt.rcParams.update({
        "figure.dpi": 135, "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "axes.edgecolor": "#a3afbd", "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "font.size": 11, "axes.axisbelow": True,
        "grid.color": "#e0e5ec", "legend.frameon": False,
    })
