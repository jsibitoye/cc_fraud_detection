# Public threshold policy exact CI receipt — January 1, 2027 Central

Tested PR #24 head 173848b41ff667ae053277eacc61da56b6bf05cb, tree 63ccdd777480e4f7342d0cd98217329dbf07272a. Actual [run 53249942897](https://github.com/jsibitoye/cc_fraud_detection/actions/runs/53249942897) / job 164904657364 completed success. 72 tests with 8 skipped, then 6, 4 and 10 passing, total 84 executed passes and 8 skipped. GitGuardian check 164904643043 completed success. Local baseline 10 failing subcases, corrected 10 test methods passed. 155 historical aggregate policy objects fit the validation schema; no historical replay, model retraining, raw financial data or final label processing. Other report fields remain outside this correction; aggregate disclosure not ruled out. No merge/deployment. Historical artifacts absent in fresh targeted Drive/Library results. Exact source and method on PR branch; this separate existing evidence branch stores only the selected sanitized log lines and outcome.

```text
2027-01-02T04:46:56.0699060Z Ran 72 tests in 16.680s
2027-01-02T04:46:56.0699388Z OK (skipped=8)
2027-01-02T04:47:12.5847355Z Ran 6 tests in 14.657s
2027-01-02T04:47:12.5847990Z OK
2027-01-02T04:47:14.5582164Z Ran 4 tests in 0.051s
2027-01-02T04:47:14.5582495Z OK
2027-01-02T04:47:18.8736249Z test_null_threshold_and_undefined_precision_remain_supported (test_ulb_summary_privacy.SummaryPrivacyTests.test_null_threshold_and_undefined_precision_remain_supported) ... ok
2027-01-02T04:47:19.1149842Z test_policy_and_ranking_metrics_reject_nonpublic_values (test_ulb_summary_privacy.SummaryPrivacyTests.test_policy_and_ranking_metrics_reject_nonpublic_values) ... ok
2027-01-02T04:47:19.1167655Z test_policy_projection_excludes_nested_private_extensions (test_ulb_summary_privacy.SummaryPrivacyTests.test_policy_projection_excludes_nested_private_extensions) ... ok
2027-01-02T04:47:19.1187938Z Ran 10 tests in 0.503s
2027-01-02T04:47:19.1188535Z OK
```
