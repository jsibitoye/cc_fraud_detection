# Exact hosted precision-recall validation — January 1, 2027 Central

Tested PR #24 head 8cb7964bf3581dc6991d92be2a5a662942c70ca0, tree 7731a2e9ee5d7e77efcb379d51131776e3e36c51. [Exact CI](https://github.com/jsibitoye/cc_fraud_detection/actions/runs/53231468541) completed success, job 164845314692; [GitGuardian](https://github.com/jsibitoye/cc_fraud_detection/runs/164845300299) success. 72 methods with 8 skips, plus 6, 4 and 7 methods: 81 executed passes, 8 skips. Selected actual log lines:

```text
2027-01-02T01:47:55.2916019Z Ran 72 tests in 15.667s
2027-01-02T01:47:55.2916302Z OK (skipped=8)
2027-01-02T01:48:10.2377967Z Ran 6 tests in 13.228s
2027-01-02T01:48:10.2378281Z OK
2027-01-02T01:48:12.0021175Z Ran 4 tests in 0.052s
2027-01-02T01:48:12.0021489Z OK
2027-01-02T01:48:15.8072351Z test_curve_preserves_vertical_jumps_and_drops_private_extensions (test_ulb_summary_privacy.SummaryPrivacyTests.test_curve_preserves_vertical_jumps_and_drops_private_extensions) ... ok
2027-01-02T01:48:15.8074117Z test_curve_rejects_invalid_points_before_compaction (test_ulb_summary_privacy.SummaryPrivacyTests.test_curve_rejects_invalid_points_before_compaction) ... ok
2027-01-02T01:48:16.0139977Z Ran 7 tests in 0.441s
2027-01-02T01:48:16.0140261Z OK
```

Local baseline failed all eight new invalid-point subcases; seven methods passed after correction. Existing public report 31 curves compatible. No original private artifacts located through fresh Drive/Library search; no historical replay, final label access, merge, or deployment. This documentation-only commit is on the existing evidence branch and is not the tested code revision. Continue original artifact recovery and complete release gates, not another synthetic substitute.
