# Preserve the reviewer case selection during delayed requests

Date: 2026-12-15. Base commit: `91f068ba845b0b35344e7210c22199f5d1ac4700`.
Base tree: `3387ac0bdca21717198df525a0f962d16768f56f`.

## Reproduced problem

The case panel used one request serial to order GET responses, but closing the
panel did not invalidate that serial. A delayed response could reopen a closed
case. Completing a review also called `show(rowId)` unconditionally, making an
older case's refresh newer than the case the reviewer had selected meanwhile.
React reused the same `CaseDetail` instance across rows, carrying its busy,
success, and error state into another case.

The production interface built from the exact base commit failed seven targeted
DOM assertions. Normal save/amend and the existing protection for two ordinary
GET requests passed. All API responses in this reproduction are synthetic.

## Change

Use a separate selection identity for each explicit case opening. Closing the
panel invalidates the selection and pending reads. A save completion refreshes
its panel only while that selection is still current. Key `CaseDetail` by the
selection identity so each opening has its own status, including a close and
reopen of the same row. Preserve the request serial for ordered reads.

Every committed review still refreshes the queue and workspace. The UI does not
cancel or undo a submitted review when the reviewer closes or changes its panel.
The server API, authorization, review revision contract, scoring, thresholds,
data restrictions, and export format are unchanged.

## Verification actually performed

Local runtime: Linux x86_64, Node.js **24.24.0**, npm **11.21.3**, React and
React DOM **19.3.1**, Vite **8.4.1**, and jsdom **29.1.1**. Installation reported
the expected engine warning because the application pins Node.js **24.14.0**.
The new hosted workflow uses that exact application version; it had not executed
when this checkpoint was written. The local result is not an exact-runtime
installation claim.

Commands below run from `reviewer_app/web` unless stated otherwise.

The original [baseline log](2026-12-15-case-selection/baseline.log) and
[candidate log](2026-12-15-case-selection/candidate.log) are preserved verbatim.
They retain the seven original assertion failures, the final nine passing
checks, exact commands, and the local Node.js engine warning.

| Command or check | Actual result |
| --- | --- |
| `npm ci --ignore-scripts --no-audit --no-fund --fetch-retries=0 --fetch-timeout=20000` | Exit 0; installed the final lockfile |
| `npm run test:ui` | Exit 0; production build succeeded, then **9 passed, 0 failed, 0 skipped** |
| `node --test checks/case-lifecycle.test.mjs` against the separately built exact base UI | Exit 1; **2 passed, 7 assertion failures, 0 skipped** |
| `npm audit --json --fetch-retries=0 --fetch-timeout=20000` | Exit 0; registry reported **0 known vulnerabilities** at this check |
| `node node_modules/@playwright/test/cli.js test --list` | Exit 0; the two existing browser tests remain separately discoverable; they were **not executed** |
| Existing package-lock records compared with the base | All existing package records unchanged; 38 new development dependency records |
| `git diff --check`, from repository root | Exit 0 |

For the negative control, `git archive` materialized only
`reviewer_app/web` from the base commit in a separate temporary directory. The
new DOM test was copied into that directory and used the same installed locked
dependencies. Its application source was not edited. The baseline production
build succeeded before the nine checks ran; failures were behavioral assertions,
not an installation or import failure.

The tests control when each held response completes. They cover closing during
a read; saving while another case is displayed or still loading; closing during
a save; reopening the same row; isolated busy/success/error state; revision
updates; and existing out-of-order read protection. A saved review still refreshes
queue and workspace counts after its panel closes.

These are DOM interaction tests of the built interface. They do not render a
real browser, exercise HTTP authorization or PostgreSQL, or load a trained model
or the ULB release. The existing scoring and browser procedures retain those
separate verification responsibilities.

## Continuous verification and continuation

`npm run test:ui` builds the interface before running its checks, preventing an
old bundle from being tested accidentally. The `Reviewer UI` workflow uses
read-only repository permissions, pinned Actions, Node.js 24.14.0, and the npm
lockfile. It needs no credentials, database, licensed artifacts, or artifact
uploads. Existing production and browser-test dependency versions remain pinned
without changes.

Next: observe the hosted result on the published candidate and independently
review the patch. Where the exact authorized model and source are available,
exercise the existing browser workflow in an isolated evaluator workspace.

## Primary documentation checked

- [React: stale asynchronous responses and cleanup](https://react.dev/reference/react/useEffect#fetching-data-with-effects).
- [React: reset state with a key](https://react.dev/learn/preserving-and-resetting-state#option-2-resetting-state-with-a-key).
- [jsdom execution and DOM limitations](https://github.com/jsdom/jsdom#executing-scripts), also read from the installed 29.1.1 README.
- [jsdom 29.1.1 published package metadata](https://registry.npmjs.org/jsdom/29.1.1): `npm view jsdom@29 version engines --json` and the installed lock record confirm `^20.19.0 || ^22.13.0 || >=24.0.0`.
- [npm pre/post script lifecycle](https://docs.npmjs.com/cli/v11/using-npm/scripts/).
- [GitHub: building and testing Node.js](https://docs.github.com/en/actions/tutorials/build-and-test-code/nodejs) and [setup-node inputs](https://github.com/actions/setup-node).

AI-assisted implementation and technical verification.
