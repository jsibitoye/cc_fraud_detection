# Public payment data for fraud-control research

Access and source terms checked December 5, 2026. The sources below are distinct from ULB–Worldline. The search found no public release combining transaction-level issuer review admissions, the complete review-eligible population, mature fraud outcomes, and compatible inputs for the frozen policy.

| Source | Access and documented use | Supported analysis |
| --- | --- | --- |
| European Central Bank, card payments and fraud (PCP) | Direct public download without an account. Publicly released ESCB statistics can be reused with attribution under the published conditions. [Dataset](https://data.ecb.europa.eu/data/datasets/pcp/data-information) · [Reuse policy](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) | Reported payments and fraud by recorded strong customer authentication status, channel, country and period. Published observations are aggregate time series. |
| Banco de México, e-commerce card operations (CF621) | Public quarterly tables, with attributed reuse permitted. [Data](https://www.banxico.org.mx/SieInternet/consultarDirectorioInternetAction.do?accion=consultarCuadro&idCuadro=CF621&locale=en&sector=21) · [Reuse policy](https://www.banxico.org.mx/footer-en/disclaimer-usage-policies-ban.html) | Actual card authorization and chargeback rates. For online credit cards, the 2026 second-quarter figures were 76.51% approved and chargebacks equal to 0.34% of approvals. The published totals cover chargebacks for all reasons and contain no case assignments. |
| Banque de France, 2025 Payment Security Observatory | The report and statistical workbook are available directly without an account. General reuse terms cover eligible Banque de France data and the report has its own copyright notice. [Release and workbook](https://www.banque-france.fr/fr/publications-et-statistiques/publications/rapport-de-lobservatoire-de-la-securite-des-moyens-de-paiement-2025) · [Reuse terms](https://www.banque-france.fr/fr/infos-legales) | French card payment and fraud statistics by 3-D Secure and authentication status. Complements the ECB time series with a national view. |
| U.S. Federal Reserve, Regulation II issuer survey | Direct public report and data tables. [Issuer fraud tables](https://www.federalreserve.gov/paymentsystems/2023-interchange-fee.htm) | U.S. covered debit- and prepaid-card issuer fraud incidence, losses and prevention spending. The report publishes aggregated survey results. |
| IEEE-CIS / Vesta | Kaggle requires account sign-in and acceptance of the competition rules, which permit noncommercial academic use. [Data access](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [Terms](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) | Real e-commerce payment rows for a separately trained research model. No documented issuer review admissions, and the supplied features differ from the frozen ULB model's inputs. |

## Verified ECB download

The [direct CSV](https://data-api.ecb.europa.eu/service/data/PCP/H.U2.W0.W0.CP0.1.2000.R.PCS_ALL._Z.100+200.F13+_Z.N.PN?format=csvdata&startPeriod=2024-S1&endPeriod=2025-S2) returned 16 public observations. Selection is half-yearly, Euro area issuers, worldwide counterpart and terminal locations, remotely initiated electronic card payments, and all schemes. The authentication dimensions are `100` for strong customer authentication and `200` for non-SCA. Within each authentication group, `F13` is reported card-details-theft fraud and `_Z` supplies the total payment count. All observations use the same units and multiplier. The downloaded snapshot SHA-256 was `78839756d3581554831fe0c15ee5149f007d8507d802aa550749fb56e3388eb4`. [ECB API](https://data.ecb.europa.eu/help/api/data).

| Half-year | Strong customer authentication | Without strong customer authentication | Status |
| --- | ---: | ---: | --- |
| 2024 H1 | 25.56 | 65.48 | Normal |
| 2024 H2 | 24.32 | 60.45 | Normal |
| 2025 H1 | 26.22 | 61.85 | Normal |
| 2025 H2 | 20.95 | 58.24 | Provisional |

Source: ECB statistics. Calculated counts of reported card-details-theft fraud per 100,000 reported remote card payments, rounded to two decimal places. These rates describe reported payments in each authentication group. Factors affecting assignment to authentication can also affect fraud risk. The statistics contain no investigator queue admissions or exact frozen-model inputs, so the [equal-capacity issuer comparison](issuer-control-comparison.md) has no measured result from these sources.

## Independent verification of the source snapshots

The original ECB CSV and Banco de México HTML were retained from December 5, 2026. The ECB download contained 16 observations and 5,844 bytes. The Banco de México download contained 359,558 bytes and had SHA-256 `b1d754ef41ce20088aa1f9370c027c80ff1d4c7ce82f8b8593270b1bfc244127`. The verification program matches every ECB geography, payment, authentication, reporting-period and unit dimension before dividing the published fraud counts by the corresponding payment counts. For 2025 H1 the SCA numerator and denominator were approximately 0.887 million reported frauds and 3,383.004 million payments. The non-SCA figures were 2.793 million and 4,515.709 million.

For Mexico, the program checks series `SF273483` and `SF273489` for April–June 2026, together with the CF621 footnotes. The percentages use different denominators. The acceptance rate uses requested payments. The chargeback rate uses authorized payments. The table publishes the calculated percentages and omits the exact underlying request and chargeback counts for these two credit-card rate series.

Run `python -B -m scripts.verify_industry_statistics --ecb path/to/ecb.csv --banxico path/to/banxico.html` against the original downloads. The verification emits the raw input digests and results as JSON. The preserved verification output SHA-256 is `4d569bde390494109cb003f921466197395210c34283d2f89b741125352c25e3`. [Verification program](../../scripts/verify_industry_statistics.py).
