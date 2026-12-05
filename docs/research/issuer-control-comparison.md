# Issuer control comparison

Data availability reviewed December 5, 2026.

## Data availability

The issuer comparison requires an authorized dataset with the eligible payment stream, actual admissions to the issuer’s fraud review queue, and mature fraud outcomes. No reviewed source met those requirements and supported the frozen model’s inputs. The comparison has no measured results.

| Source | Finding |
| --- | --- |
| [Public ULB–Worldline release](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) | The release contains elapsed time, transaction amount, 28 PCA components, and a fraud outcome. It omits issuer review decisions and a join to the original control logs. |
| [Original Worldline study](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf#page=8) | The public release is an anonymized subset of the authors’ 2013 data. The study’s limit of 100 cards per day was an experimental assumption. An issuer-authorized linkage to review records for the public rows could support a historical comparison. |
| [Greek financial institution study](https://pure.uva.nl/ws/files/243091570/I_know_you_re_a_fraud.pdf) | The study used alerts from live bank rules, monitoring-team dispositions, and Mastercard reports. The authors lack permission to share the records. Their analysis assumed unlabeled transactions were normal. |
| [Feedzai ARMS](https://github.com/feedzai/research-arms) | The published research used production data from online merchants. The released data are synthetic because the client records are confidential. |

The [public payment data review](public-payment-data.md) documents direct-access alternatives for studying reported authorization, authentication and fraud outcomes at aggregate scale.

## Comparison requirements

- Verify the holder’s permission to use the data and release aggregates. The holder can run the comparison in its own environment and return approved aggregates.
- Establish a reliable join for the complete eligible stream, including transactions the issuer never queued. Use the same investigator work unit, eligibility cutoff, and review windows on both sides. Separate queue admission from authorization response, rule triggers, and investigator disposition. If the issuer reviews cards or cases, establish how that unit maps to the frozen transaction quota before comparing.
- Preserve the [frozen ULB policy](independent-ulb-benchmark-v1.md), including model, calibration, and tie-breaks. Use the original ULB features or a later independently held cohort with the identical fitted PCA transformation and amount definition.
- Compare actual issuer admissions with the frozen allocation of five reviews per 1,000 eligible transactions per hour, rounded down. Use actual selections at the quota. With a recorded pre-outcome queue order, a separately reported capped replay can use the first eligible admissions up to the quota. Report hours with too few recorded issuer admissions separately, including their share of eligible volume. The frozen policy ranks the full hour at its end, so document any difference in the issuer’s decision timing.
- Report fraud found, selection overlap, and the paired difference at matched capacity. Account for unresolved outcomes and differences in follow-up across reviewed and unreviewed rows. Report recall only where cohort-wide fraud ascertainment supports it. The public release can support a historical comparison if linked, while an independent validation requires a new cohort.

The aggregate [issuer replay function](../../research_pipeline/issuer_replay.py) accepts aligned transaction outcomes, elapsed seconds, source row IDs, frozen scores and recorded admission flags, with optional recorded order. It uses the frozen quota and ranking and reports observed matches, capped windows and coverage. Its outcome bounds leave unresolved rows unknown and cancel uncertainty for reviews shared by both queues. Its [mechanics tests](../../tests/test_issuer_replay.py) use small constructed examples.
