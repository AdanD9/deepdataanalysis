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
    request = Request(url, headers={"User-Agent": "Quarto reproducible research portfolio"})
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
