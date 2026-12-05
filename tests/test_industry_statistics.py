import csv
from io import StringIO
import unittest

from scripts.verify_industry_statistics import BANXICO_SERIES, ECB_AUTHENTICATION, ECB_PERIODS, ECB_SCOPE, banxico_rates, ecb_rates


class IndustryStatisticsTests(unittest.TestCase):
    def ecb_bytes(self, *, duplicate=False, change_scope=False):
        fields = [*ECB_SCOPE, "TIME_PERIOD", "SCA", "FRD_TYP", "OBS_VALUE", "OBS_STATUS"]
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for period in ECB_PERIODS:
            for auth in ECB_AUTHENTICATION:
                writer.writerow({**ECB_SCOPE, "TIME_PERIOD": period, "SCA": auth, "FRD_TYP": "_Z",
                                 "OBS_VALUE": "5", "OBS_STATUS": "A"})
                fraud = {**ECB_SCOPE, "TIME_PERIOD": period, "SCA": auth, "FRD_TYP": "F13",
                         "OBS_VALUE": "0.002", "OBS_STATUS": "P" if period == "2025-S2" else "A"}
                if change_scope:
                    fraud["CRD_FNCTN"] = "11"
                writer.writerow(fraud)
        if duplicate:
            writer.writerow(fraud)
        return stream.getvalue().encode()

    def test_ecb_uses_matched_units_counts_and_provisional_status(self):
        result = ecb_rates(self.ecb_bytes())
        self.assertEqual(len(result), 8)
        self.assertEqual({row["card_details_theft_per_100000"] for row in result}, {"40.00"})
        self.assertEqual(sum(row["provisional"] for row in result), 2)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            ecb_rates(self.ecb_bytes(change_scope=True))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ecb_rates(self.ecb_bytes(duplicate=True))

    def test_banxico_matches_series_and_reporting_period(self):
        notes = ("Operations in POS from Electronic Commerce - (CF621). "
                 "The acceptance rate is defined as the number/value of authorized payments as a proportion "
                 "to the number/value of requested payments. "
                 "The chargeback rate is defined as a proportion to the number/value of authorized payments.")
        tables = []
        for identity, value in zip(BANXICO_SERIES, ("76.51", "0.34"), strict=True):
            tables.append(f'<table id="{identity}"><tr><th>Apr-Jun 2026</th><th>Oct-Dec 2025</th></tr>'
                          f'<tr><td><span>{value}</span></td><td>0.01</td></tr></table>')
        page = (notes + "".join(tables)).encode("iso-8859-1")
        result = banxico_rates(page)
        self.assertEqual(result["observations"]["credit_card_approval_rate_percent"]["percent"], "76.51")
        self.assertEqual(result["observations"]["credit_card_chargeback_rate_percent"]["percent"], "0.34")
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            banxico_rates(page.replace(b"Oct-Dec 2025", b"Apr-Jun 2026"))


if __name__ == "__main__":
    unittest.main()
