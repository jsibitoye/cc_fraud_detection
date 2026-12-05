"""Verify aggregate payment statistics from original, locally saved public releases."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
import json
from pathlib import Path


ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/PCP/H.U2.W0.W0.CP0.1.2000.R.PCS_ALL._Z.100+200."
    "F13+_Z.N.PN?format=csvdata&startPeriod=2024-S1&endPeriod=2025-S2"
)
BANXICO_URL = (
    "https://www.banxico.org.mx/SieInternet/consultarDirectorioInternetAction.do?"
    "accion=consultarCuadro&idCuadro=CF621&locale=en&sector=21"
)
ECB_SCOPE = {
    "FREQ": "H", "REF_AREA": "U2", "COUNT_AREA": "W0", "TRMNL_LCTN": "W0", "TYP_TRNSCTN": "CP0",
    "RL_TRNSCTN": "1", "INTTN_CHNNL": "2000", "RMT_INTTN": "R", "PYMNT_SCHM": "PCS_ALL",
    "CRD_FNCTN": "_Z", "TRANSFORMATION": "N", "UNIT_MEASURE": "PN", "UNIT_MULT": "6",
}
ECB_PERIODS = ("2024-S1", "2024-S2", "2025-S1", "2025-S2")
ECB_AUTHENTICATION = {"100": "strong_customer_authentication", "200": "non_sca"}
BANXICO_SERIES = {
    "tablaObservaciones_nodo_0_1_2_0_SF273483": "credit_card_approval_rate_percent",
    "tablaObservaciones_nodo_0_2_2_0_SF273489": "credit_card_chargeback_rate_percent",
}
BANXICO_DEFINITIONS = {
    "credit_card_approval_rate_percent": "authorized payments as a proportion to the number/value of requested payments",
    "credit_card_chargeback_rate_percent": "as a proportion to the number/value of authorized payments",
}


def ecb_rates(data: bytes) -> list[dict]:
    groups = defaultdict(dict)
    with StringIO(data.decode("utf-8-sig"), newline="") as source:
        for row in csv.DictReader(source):
            if any(row[key] != value for key, value in ECB_SCOPE.items()):
                raise ValueError("ECB series dimensions differ from the documented population")
            auth, period, category = row["SCA"], row["TIME_PERIOD"], row["FRD_TYP"]
            if auth not in ECB_AUTHENTICATION or period not in ECB_PERIODS or category not in ("F13", "_Z"):
                raise ValueError("Unexpected authentication, reporting period, or fraud category")
            pair = groups[period, auth]
            if category in pair or row["OBS_STATUS"] not in ("A", "P"):
                raise ValueError("Duplicate ECB observation or unsupported observation status")
            pair[category] = row

    expected = {(period, auth) for period in ECB_PERIODS for auth in ECB_AUTHENTICATION}
    if set(groups) != expected or any(set(pair) != {"F13", "_Z"} for pair in groups.values()):
        raise ValueError("ECB groups lack required matching numerator or denominator observations")
    results = []
    for (period, auth), pair in sorted(groups.items()):
        fraud, payments = (Decimal(pair[code]["OBS_VALUE"]) for code in ("F13", "_Z"))
        if not fraud.is_finite() or not payments.is_finite() or not 0 <= fraud <= payments or payments <= 0:
            raise ValueError("Invalid ECB numerator or denominator")
        results.append({
            "period": period,
            "authentication": ECB_AUTHENTICATION[auth],
            "reported_card_details_theft_millions": str(fraud),
            "reported_payments_millions": str(payments),
            "card_details_theft_per_100000": str((fraud / payments * 100_000).quantize(Decimal("0.01"))),
            "provisional": any(row["OBS_STATUS"] == "P" for row in pair.values()),
        })
    return results


class BanxicoTables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = {}
        self.visible_text = []
        self.table = None
        self.cell = None

    def handle_starttag(self, tag, attributes):
        if tag == "table" and (identity := dict(attributes).get("id")) in BANXICO_SERIES:
            self.table = self.tables.setdefault(identity, {"th": [], "td": []})
        if self.table is not None and tag in ("th", "td"):
            self.cell = []

    def handle_data(self, text):
        if text.strip():
            self.visible_text.append(text)
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if self.table is not None and tag in ("th", "td"):
            self.table[tag].append(" ".join("".join(self.cell).split()))
            self.cell = None
        if tag == "table":
            self.table = None


def banxico_rates(data: bytes) -> dict:
    parser = BanxicoTables()
    parser.feed(data.decode("iso-8859-1"))
    parser.close()
    page_text = " ".join(" ".join(parser.visible_text).lower().split())
    if "operations in pos from electronic commerce - (cf621)" not in page_text:
        raise ValueError("Banxico file does not contain table CF621")
    if any(definition not in page_text for definition in BANXICO_DEFINITIONS.values()):
        raise ValueError("Banxico rate definitions do not match the published footnotes")
    if set(parser.tables) != set(BANXICO_SERIES):
        raise ValueError("Banxico document does not contain both expected count series")
    period = "Apr-Jun 2026"
    observations = {}
    for series, name in BANXICO_SERIES.items():
        cells = parser.tables[series]
        if len(cells["th"]) != len(cells["td"]) or cells["th"].count(period) != 1:
            raise ValueError("Banxico document does not contain an unambiguous observation for April–June 2026")
        value = Decimal(cells["td"][cells["th"].index(period)])
        if not value.is_finite() or not 0 <= value <= 100:
            raise ValueError("Invalid percentage in Banxico release")
        observations[name] = {"series": series.rsplit("_", 1)[-1], "percent": str(value)}
    return {"period": period, "observations": observations,
            "approval_denominator": "purchase requests", "chargeback_denominator": "authorized payments"}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ecb", type=Path, required=True)
    parser.add_argument("--banxico", type=Path, required=True)
    arguments = parser.parse_args()
    ecb, banxico = arguments.ecb.read_bytes(), arguments.banxico.read_bytes()
    report = {
        "evidence_category": "aggregate industry evidence",
        "ecb": {"url": ECB_URL, "sha256": sha256(ecb).hexdigest(), "bytes": len(ecb), "groups": ecb_rates(ecb)},
        "banxico": {"url": BANXICO_URL, "sha256": sha256(banxico).hexdigest(), "bytes": len(banxico),
                    **banxico_rates(banxico)},
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
