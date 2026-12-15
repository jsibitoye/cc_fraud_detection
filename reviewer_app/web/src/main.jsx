import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const views = [
  ['Overview', 'Workspace'], ['Review queue', 'Workspace'], ['Review history', 'Workspace'],
  ['Research results', 'Evidence'], ['Datasets', 'Evidence'], ['Model registry', 'Evidence'], ['Exports', 'Evidence'],
];
const modelNames = { catboost: 'CatBoost', logistic: 'Logistic regression', amount: 'Amount first' };
const verdicts = { dismiss: 'Dismiss', escalate: 'Escalate for research follow-up', inconclusive: 'Inconclusive' };
const reasons = {
  model_signal: 'Model signal warrants a closer look', low_signal: 'Model signal alone is insufficient',
  insufficient_context: 'Insufficient transaction context', recheck_required: 'Additional review required',
};
const fmt = new Intl.NumberFormat('en-US');
const date = new Intl.DateTimeFormat('en-US', { dateStyle: 'medium', timeStyle: 'short' });
const num = value => value == null ? '—' : fmt.format(value);
const pct = value => value == null ? '—' : `${(value * 100).toFixed(2)}%`;
const score = value => value == null ? '—' : Number(value).toFixed(5);

async function api(url, { method = 'GET', body, type = 'application/json' } = {}) {
  const headers = {};
  if (method !== 'GET') headers['X-Reviewer-Intent'] = 'local-review';
  if (body != null) headers['Content-Type'] = type;
  const response = await fetch(url, { method, headers, body: type === 'application/json' && body != null ? JSON.stringify(body) : body });
  const payload = await response.json();
  if (!response.ok) {
    const error = new Error(typeof payload.detail === 'string' ? payload.detail : 'The request could not be completed.');
    error.status = response.status;
    throw error;
  }
  return payload;
}

function Logo() {
  return <div className="brand"><span className="brand-mark" aria-hidden="true"><span /></span><span>Fraud Review<span className="brand-subtitle">Research workbench</span></span></div>;
}

function Login({ onEnter, initial }) {
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function submit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const key = new FormData(form).get('key');
    setBusy(true);
    setError('');
    try { await api('/api/session', { method: 'POST', body: { key } }); await onEnter(); form.reset(); }
    catch (error) { setError(error.message); }
    finally { setBusy(false); }
  }
  return <main className="login-shell"><div className="login-layout"><div className="login-intro">
    <Logo /><h1>Investigate with evidence.</h1><p>Inspect a frozen fraud model, compare review policies, and record assessment decisions in a local workspace.</p>
    <div className="login-cutoff"><strong>Scope</strong><span>Historical ULB / Worldline benchmark</span></div>
  </div><form className="login-panel" onSubmit={submit}>
    <h2>Open reviewer workspace</h2><p>Use the access key supplied by the local operator.</p>
    <label htmlFor="key">Access key</label><input id="key" name="key" type="password" required autoComplete="current-password" maxLength={150} />
    <button className="primary" disabled={busy || initial}>{busy ? 'Signing in…' : 'Sign in'}</button>
    <p role="alert" className="error-text">{error}</p>
  </form></div></main>;
}

function Panel({ title, extra, children, className = '' }) {
  return <section className={`panel ${className}`}><header><h2>{title}</h2>{extra}</header>{children}</section>;
}

function Status({ children, tone = 'blue' }) { return <span className={`status ${tone}`}>{children}</span>; }

function Metrics({ rows }) {
  return <div className="metrics">{rows.map(([label, value, help]) => <div className="metric" key={label}>
    <div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-help">{help}</div>
  </div>)}</div>;
}

function PolicyTable({ capacity }) {
  return <div className="table-scroll"><table><caption className="sr-only">Fraud detections at equal review capacity</caption>
    <thead><tr><th scope="col">Policy</th><th scope="col">Reviewed</th><th scope="col">Fraud found</th><th scope="col">Precision</th><th scope="col">Recall</th></tr></thead>
    <tbody>{Object.entries(capacity.policies).map(([key, item]) => <tr key={key}>
      <th scope="row">{modelNames[key]}</th><td>{num(item.alerts)}</td><td>{num(item.true_positives)}</td><td>{pct(item.precision)}</td><td>{pct(item.recall)}</td>
    </tr>)}</tbody>
  </table></div>;
}

function Overview({ home, evidence, go }) {
  const metrics = evidence?.performance || home.catalog.benchmarks[0].metrics;
  const capacity = metrics.capacities[0];
  const champion = capacity.policies.catboost;
  return <><section className="hero"><div><div className="hero-label"><span />Public transaction benchmark</div>
    <h1>Fraud investigation workspace</h1><p>Review the original ULB / Worldline benchmark in hourly order. Every score is tied to the frozen CatBoost artifact and its registered capacity policy.</p>
    <button className="hero-button" onClick={() => go(home.dataset.status === 'ready' ? 'Review queue' : 'Datasets')}>{home.dataset.status === 'ready' ? 'Open review queue' : 'Import research data'} <span aria-hidden="true">→</span></button>
  </div><div className="hero-rule"><span>FROZEN REVIEW CAPACITY</span><div><strong>5</strong><span>reviews per 1,000<br />eligible transactions</span></div><span className="muted-light">Hourly windows · 2013 benchmark</span></div></section>
  <Metrics rows={[
    ['Eligible transactions', num(metrics.cohort.eligible_rows), `${num(metrics.cohort.observed_blocks)} hourly windows`],
    ['Review slots', num(capacity.available_slots), 'Same capacity for each policy'],
    ['Fraud labels found', num(champion.true_positives), `Out of ${num(metrics.cohort.fraud_cases)} labeled cases`],
    ['Review precision', pct(champion.precision), 'CatBoost at the primary capacity'],
  ]} />
  <div className="overview-grid"><Panel title="At equal review capacity" extra={<Status>{num(capacity.available_slots)} slots</Status>}>
    <p className="panel-description">Observed fraud detections on the same final cohort.</p>
    <div className="bars">{Object.entries(capacity.policies).map(([key, item]) => <div key={key} className="bar-line">
      <div><span>{modelNames[key]}</span><strong>{num(item.true_positives)}</strong></div>
      <meter className={key} min="0" max={metrics.cohort.fraud_cases} value={item.true_positives} aria-label={`${modelNames[key]} fraud cases found`} />
    </div>)}</div>
    <button className="subtle" onClick={() => go('Research results')}>Explore benchmark results <span aria-hidden="true">→</span></button>
  </Panel><Panel title="Evidence scope"><dl className="meta">
    <div><dt>Data source</dt><dd>Anonymized European card payments</dd></div>
    <div><dt>Label source</dt><dd>Released benchmark outcomes</dd></div>
    <div><dt>Workspace data</dt><dd><Status tone={home.dataset.status === 'ready' ? 'green' : 'neutral'}>{home.dataset.status === 'ready' ? 'Imported and verified' : home.dataset.status === 'revoked' ? 'Authorization revoked' : 'Awaiting import'}</Status></dd></div>
  </dl><p className="inline-note">Capacity is simulated on historical results. Bank investigation decisions and realized savings are outside this benchmark.</p></Panel></div></>;
}

function Queue({ active, onChange }) {
  const [state, setState] = useState('pending');
  const [window, setWindow] = useState('');
  const [page, setPage] = useState(0);
  const [list, setList] = useState(null);
  const [error, setError] = useState('');
  const [current, setCurrent] = useState(null);
  const [casesBusy, setCasesBusy] = useState(false);
  const [revision, setRevision] = useState(0);
  const [caseLoading, setCaseLoading] = useState(false);
  const focusRef = useRef(null);
  const requestSerial = useRef(0);
  const caseSelection = useRef(0);
  useEffect(() => () => { caseSelection.current += 1; requestSerial.current += 1; }, []);
  useEffect(() => {
    if (!active) return;
    const query = new URLSearchParams({ state, offset: String(page * 25) });
    if (window) query.set('window', window);
    let mounted = true;
    setCasesBusy(true);
    setError('');
    api(`/api/queue?${query}`).then(value => { if (mounted) { setList(value); setCasesBusy(false); } })
      .catch(error => { if (mounted) { setError(error.message); setCasesBusy(false); } });
    return () => { mounted = false; };
  }, [active, state, page, revision, window]);
  async function loadCase(rowId, selectionId) {
    const serial = ++requestSerial.current;
    setCaseLoading(true);
    setError('');
    try {
      const result = await api(`/api/cases/${rowId}`);
      if (serial === requestSerial.current) setCurrent({ data: result, selectionId });
    } catch (error) { if (serial === requestSerial.current) setError(error.message); }
    finally { if (serial === requestSerial.current) setCaseLoading(false); }
  }
  function show(rowId) {
    return loadCase(rowId, ++caseSelection.current);
  }
  function closeCase() {
    caseSelection.current += 1;
    requestSerial.current += 1;
    setCurrent(null);
    setCaseLoading(false);
  }
  async function reviewSaved(rowId, selectionId) {
    // A committed review still updates the queue. Only its original case
    // selection may refresh the panel, even if another selection has the same row.
    setRevision(value => value + 1);
    if (selectionId === caseSelection.current) await loadCase(rowId, selectionId);
    onChange();
  }
  useEffect(() => { if (current) focusRef.current?.focus(); }, [current]);
  if (!active) return <Panel title="Review queue"><p>Import the authorized ULB release to open its ranked investigation queue.</p></Panel>;
  return <><div className="page-heading"><div><h1>Review queue</h1><p>Frozen hourly capacity · Each window is sorted by score, elapsed time and source row ID.</p></div></div>
    {current && <CaseDetail key={current.selectionId} data={current.data} focusRef={focusRef} onClose={closeCase}
      onSave={rowId => reviewSaved(rowId, current.selectionId)} />}
    <Panel title="Eligible cases" extra={<Status>{num(list?.matched)} cases</Status>}>
      <div className="filters"><label>Review status<select value={state} onChange={e => { setState(e.target.value); setPage(0); }}><option value="pending">Pending review</option><option value="all">All selected</option><option value="completed">Completed</option></select></label>
      <label>Elapsed hour<select value={window} onChange={e => { setWindow(e.target.value); setPage(0); }}><option value="">All review hours</option>{list?.windows.map(win => <option key={win.review_window} value={win.review_window}>Hour {win.review_window} · {win.capacity} slots</option>)}</select></label></div>
      {error && <p className="error-text" role="alert">{error}</p>}
      <div role="status" className="quiet-status">{casesBusy ? 'Loading review cases…' : caseLoading ? 'Opening case evidence…' : ''}</div>
      {list?.cases.length > 0 ? <div className="table-scroll"><table><caption className="sr-only">Ranked selected transactions for investigation</caption><thead><tr><th>Source row</th><th>Hour / rank</th><th>Amount</th><th>Fraud score</th><th>Disposition</th><th><span className="sr-only">Case action</span></th></tr></thead>
      <tbody>{list.cases.map(row => <tr key={row.row_id}><th scope="row"><code>{row.row_id}</code></th><td>{row.review_window} / {row.window_rank}</td><td>{num(row.amount)}</td><td><code>{score(row.score)}</code></td><td>{row.verdict ? verdicts[row.verdict] : 'Pending'}</td><td><button className="link-button" aria-label={`Inspect source row ${row.row_id}`} onClick={() => show(row.row_id)}>Inspect</button></td></tr>)}</tbody></table></div> : <p className="empty">{casesBusy ? 'Loading queue…' : 'No cases match this view.'}</p>}
      {list && <div className="pagination"><button className="secondary" onClick={() => setPage(page - 1)} disabled={page === 0 || casesBusy}>Previous</button><span>Page {page + 1}</span><button className="secondary" onClick={() => setPage(page + 1)} disabled={(page + 1) * 25 >= list.matched || casesBusy}>Next</button></div>}
    </Panel></>;
}

function CaseDetail({ data, focusRef, onClose, onSave }) {
  const row = data.case;
  const latest = data.history.at(-1);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  async function save(event) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true); setError(''); setMessage('');
    try {
      await api(`/api/cases/${row.row_id}/reviews`, { method: 'POST', body: { verdict: form.get('verdict'), reason: form.get('reason'), revision: latest?.revision || 0 } });
      await onSave(row.row_id); setMessage('Review saved.');
    } catch (error) { setError(error.message); }
    finally { setBusy(false); }
  }
  return <section className="panel case-panel" aria-labelledby="case-title">
    <header><h2 id="case-title" tabIndex={-1} ref={focusRef}>Source row {row.row_id}</h2><button className="secondary" onClick={onClose}>Close case</button></header>
    <div className="case-metrics"><div><span>Calibrated fraud score</span><strong>{score(row.score)}</strong></div><div><span>Hourly cutoff score</span><strong>{score(row.cutoff)}</strong></div><div><span>Rank in hour {row.review_window}</span><strong>{row.window_rank} / {row.capacity} slots</strong></div></div>
    <p>Policy <code>{data.registry.policy_id}</code> selected this row by rank. Source amount {num(row.amount)}. Elapsed time {num(row.elapsed)} seconds.</p>
    <h3>Largest contributions to the model margin</h3><p>PCA components have anonymized meanings. A contribution describes the model calculation and does not identify a cause of fraud.</p>
    <div className="table-scroll"><table><thead><tr><th>Feature</th><th>Value</th><th>Raw margin contribution</th></tr></thead><tbody>{row.explanation.largest_contributions.map(item => <tr key={item.feature}><th scope="row">{item.feature}</th><td>{score(item.input)}</td><td>{score(item.margin_shift)}</td></tr>)}</tbody></table></div>
    <details><summary>Artifact and input fingerprints</summary><dl className="meta"><div><dt>Model</dt><dd><code>{data.registry.model_sha256}</code></dd></div><div><dt>Preprocessing</dt><dd><code>{data.registry.preprocessing_sha256}</code></dd></div><div><dt>Case input</dt><dd><code>{row.input_sha256}</code></dd></div></dl></details>
    <form className="decision" key={row.row_id} onSubmit={save}><h3>{latest ? 'Amend the recorded review' : 'Record a human decision'}</h3>
      <div className="filters"><label>Disposition<select name="verdict" required defaultValue=""><option value="" disabled>Choose disposition</option>{Object.entries(verdicts).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
      <label>Reason<select name="reason" required defaultValue=""><option value="" disabled>Choose reason</option>{Object.entries(reasons).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label></div>
      <button className="primary" disabled={busy}>{busy ? 'Saving…' : 'Save decision'}</button> <span role="status">{message}</span>
      {error && <p role="alert" className="error-text">{error}</p>}
    </form>
    {latest && <><h3>Decision history</h3><p>Released benchmark outcome was {row.observed_label ? 'fraud labeled' : 'legitimate labeled'}. This label is revealed after the first decision.</p>
      <div className="table-scroll"><table><thead><tr><th>Revision</th><th>Disposition</th><th>Reason</th><th>Recorded</th></tr></thead><tbody>{data.history.map(decision => <tr key={decision.revision}><td>{decision.revision}</td><td>{verdicts[decision.verdict]}</td><td>{reasons[decision.reason]}</td><td>{date.format(new Date(decision.recorded_at))} ({decision.reviewer})</td></tr>)}</tbody></table></div></>}
  </section>;
}

function Datasets({ home, evidence, onChange }) {
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [file, setFile] = useState(null);
  const [confirm, setConfirm] = useState(false);
  async function perform(url, method, payload = {}) {
    setBusy(true); setError(''); setMessage('');
    try {
      await api(url, { method, ...payload }); await onChange();
      setMessage(method === 'DELETE' ? 'The ULB review authorization was revoked.' : 'Verified release scored and imported.');
    } catch (error) { setError(error.message); }
    finally { setBusy(false); }
  }
  return <><div className="page-heading"><div><h1>Datasets</h1><p>Authorize analysis against a named public release with a verified checksum.</p></div></div>
  <Panel title="ULB / Worldline credit card fraud" extra={<Status tone={home.dataset.status === 'ready' ? 'green' : 'neutral'}>{home.dataset.status}</Status>}>
    <dl className="meta"><div><dt>Publisher</dt><dd>ULB Machine Learning Group / Worldline</dd></div><div><dt>Data type</dt><dd>Real historical card payments, anonymized PCA features</dd></div><div><dt>Research release</dt><dd><a href={home.registry.source_url} rel="noreferrer">Version 3 source and license</a></dd></div><div><dt>Release SHA-256</dt><dd><code>{home.registry.source_sha256}</code></dd></div></dl>
    {home.role === 'operator' && home.dataset.status === 'authorized' && <div className="import-options">
      {home.has_local_source && <button className="primary" disabled={busy} onClick={() => perform('/api/import/local', 'POST')}>Import verified local release</button>}
      <label htmlFor="source-file">Or upload the authorized CSV</label><input id="source-file" type="file" accept=".csv,text/csv" onChange={e => setFile(e.target.files[0])} />
      <button className="secondary" disabled={!file || busy} onClick={() => perform('/api/import/upload', 'POST', { body: file, type: 'text/csv' })}>Verify and import CSV</button>
      <p>Accepted size 150,828,752 bytes. The release digest and exact feature schema must match.</p>
    </div>}
    {home.dataset.status === 'authorized' && home.role !== 'operator' && <p>Only the local operator can import the source file.</p>}
    {busy && <p role="status">Verifying and scoring the release. This can take a few seconds.</p>}{message && <p role="status">{message}</p>}{error && <p role="alert" className="error-text">{error}</p>}
  </Panel>
  {evidence && <Panel title="Verified data quality"><dl className="meta">
    <div><dt>Source rows</dt><dd>{num(evidence.quality.source_rows)}</dd></div><div><dt>Duplicate predictor rows excluded</dt><dd>{num(evidence.quality.duplicate_rows_excluded)} across {num(evidence.quality.duplicate_groups_excluded)} groups</dd></div><div><dt>Feature schema</dt><dd>Elapsed time, 28 anonymous PCA components, amount, binary outcome</dd></div>
  </dl><div className="table-scroll"><table><thead><tr><th>Role</th><th>Assigned rows</th><th>Eligible rows</th><th>First elapsed second</th><th>Last elapsed second</th></tr></thead><tbody>{Object.entries(evidence.quality.partitions).map(([role, p]) => <tr key={role}><th scope="row">{role}</th><td>{num(p.assigned_rows)}</td><td>{num(p.eligible_rows)}</td><td>{num(p.first_elapsed_second)}</td><td>{num(p.last_elapsed_second)}</td></tr>)}</tbody></table></div></Panel>}
  {home.role === 'operator' && home.dataset.status === 'ready' && <Panel title="Dataset authorization"><p>Revocation closes access to imported case evidence and prevents new exports for this workspace.</p>
    {confirm ? <div className="actions"><button className="danger" disabled={busy} onClick={() => perform('/api/authorization', 'DELETE')}>Confirm revocation</button><button className="secondary" onClick={() => setConfirm(false)}>Cancel</button></div> : <button className="secondary" onClick={() => setConfirm(true)}>Revoke access</button>}</Panel>}</>;
}

function Registry({ registry, evidence }) {
  return <><div className="page-heading"><div><h1>Model registry</h1><p>Verified native artifact, schema and policy for this workspace.</p></div></div>
    <Panel title="CatBoost research classifier" extra={<Status tone="green">Hash verified</Status>}><dl className="meta">
      <div><dt>Model ID</dt><dd><code>{registry.model_id}</code></dd></div><div><dt>Policy ID</dt><dd><code>{registry.policy_id}</code></dd></div><div><dt>Model artifact</dt><dd><code>{registry.model_sha256}</code></dd></div><div><dt>Calibration and state</dt><dd><code>{registry.preprocessing_sha256}</code></dd></div><div><dt>Freeze manifest</dt><dd><code>{registry.freeze_sha256}</code></dd></div><div><dt>Training revision</dt><dd><code>{registry.source_revision}</code></dd></div>
      <div><dt>Positive class</dt><dd>{registry.positive_class} · fraud labeled</dd></div><div><dt>Hourly capacity</dt><dd>{registry.review_budget_bps} basis points, rounded down</dd></div><div><dt>Threshold analysis</dt><dd>{evidence ? `${evidence.threshold_analysis.id} · ${score(evidence.threshold_analysis.validation.threshold)}` : 'Available after verified import'}</dd></div>
    </dl><details><summary>Feature contract and runtime</summary><p>{registry.feature_contract.join(', ')}</p><p>Python {registry.runtime.python} · {Object.entries(registry.runtime.packages).map(([k, v]) => `${k} ${v}`).join(' · ')}</p></details></Panel>
    <Panel title="Model limitations"><ul className="limitations">{registry.limitations.map(item => <li key={item}>{item}</li>)}</ul></Panel></>;
}

function History() {
  const [data, error] = useRead('/api/history');
  return <><div className="page-heading"><div><h1>Review history</h1><p>Append-only dispositions and structured reasons from the local workspace.</p></div></div>
    <Panel title="Recent decisions" extra={<Status>{num(data?.reviews.length)} recorded</Status>}>
      {error ? <p role="alert" className="error-text">{error}</p> : data?.reviews.length ? <div className="table-scroll"><table><thead><tr><th>Source row</th><th>Revision</th><th>Reviewer</th><th>Disposition</th><th>Reason</th><th>Time</th></tr></thead><tbody>{data.reviews.map(r => <tr key={`${r.row_id}-${r.revision}`}><td><code>{r.row_id}</code></td><td>{r.revision}</td><td>{r.reviewer}</td><td>{verdicts[r.verdict]}</td><td>{reasons[r.reason]}</td><td>{date.format(new Date(r.recorded_at))}</td></tr>)}</tbody></table></div> : <p className="empty">{data ? 'No reviews have been recorded.' : 'Loading decision history…'}</p>}
    </Panel></>;
}

function useRead(url, version = 0) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    if (!url) { setData(null); setError(''); return; }
    let active = true;
    api(url).then(value => { if (active) { setData(value); setError(''); } })
      .catch(error => { if (active) { setData(null); setError(error.message); } });
    return () => { active = false; };
  }, [url, version]);
  return [data, error];
}

function Research({ home, evidence }) {
  const benchmarks = home.catalog.benchmarks;
  const benchmark = benchmarks[0];
  const metrics = evidence?.performance || benchmark.metrics;
  const [budget, setBudget] = useState(50);
  const capacity = metrics.capacities.find(c => c.budget_bps === budget);
  const historical = home.catalog.historical;
  const cohorts = historical?.test_cohort_metrics;
  const threshold = evidence?.threshold_analysis;
  const [onlyPrimary, setOnlyPrimary] = useState(true);
  return <><div className="page-heading"><div><h1>Research results</h1><p>Reproduce fixed-capacity comparisons and inspect how population and threshold choices affect conclusions.</p></div></div>
    <Panel title={benchmark.name} extra={<Status>Historical real payments</Status>}><p>{benchmark.scope}</p><div className="segmented" aria-label="Review budget">{metrics.capacities.slice().sort((a,b) => a.budget_bps - b.budget_bps).map(c => <button key={c.budget_bps} aria-pressed={budget === c.budget_bps} onClick={() => setBudget(c.budget_bps)}>{c.budget_bps / 10} per 1,000</button>)}</div>
    <PolicyTable capacity={capacity} /><p className="inline-note">{capacity.uncertainty.interpretation}</p></Panel>
    <Panel title="Ranking and probability calibration"><div className="table-scroll"><table><thead><tr><th>Policy</th><th>Average precision</th><th>ROC-AUC</th><th>Brier score</th></tr></thead><tbody>{Object.entries(metrics.policies).map(([key, value]) => <tr key={key}><th scope="row">{modelNames[key]}</th><td>{score(value.average_precision)}</td><td>{score(value.roc_auc)}</td><td>{score(value.brier_score)}</td></tr>)}</tbody></table></div>
      <p className="inline-note">Calibration and validation support for the original run was {benchmark.development_support.calibration} and {benchmark.development_support.validation} positive outcomes, respectively. This original benchmark is descriptive.</p></Panel>
    <Panel title="Threshold analysis">{threshold ? <><p>The separate threshold overlay is selected by validation F1. It does not replace the frozen hourly review policy.</p><p><strong>Validation-selected threshold {score(threshold.validation.threshold)}</strong> · {threshold.validation_frauds} validation positives</p><div className="table-scroll"><table><thead><tr><th>Score threshold</th><th>Reviews</th><th>Fraud found</th><th>False alerts</th><th>Missed</th><th>Precision</th><th>Recall</th></tr></thead><tbody>{threshold.sensitivity.map(item => <tr className={item.threshold === threshold.validation.threshold ? 'threshold-selected' : ''} key={item.threshold}><th scope="row">{score(item.threshold)}{item.threshold === threshold.validation.threshold && ' · validation'}</th><td>{num(item.reviews)}</td><td>{num(item.frauds_found)}</td><td>{num(item.false_alerts)}</td><td>{num(item.misses)}</td><td>{pct(item.precision)}</td><td>{pct(item.recall)}</td></tr>)}</tbody></table></div></> : <p>Import the verified release to calculate threshold sensitivity with the frozen model.</p>}</Panel>
    <Panel title="Source-specific performance" extra={<Status tone="neutral">Historical synthetic data</Status>}>
    {cohorts ? <><p>{historical.label} · registered threshold 0.80</p><div className="table-scroll"><table><thead><tr><th>Source</th><th>Rows</th><th>Fraud labels</th><th>Fraud found</th><th>False alerts</th><th>Recall</th><th>ROC-AUC</th></tr></thead><tbody>{Object.entries(cohorts).map(([key, row]) => { const policy = historical.operating_points.original[key]; return <tr key={key}><th scope="row">{key.replaceAll('_', ' ')}</th><td>{num(row.rows)}</td><td>{num(row.fraud)}</td><td>{num(policy.tp)}</td><td>{num(policy.fp)}</td><td>{pct(policy.recall)}</td><td>{score(row.roc_auc)}</td></tr>; })}</tbody></table></div></> : <p>Configure the checksum-verified historical diagnostics receipt for the original source-stratified metrics.</p>}</Panel>
    {home.catalog.additional_experiments?.map(item => {
      const rows = onlyPrimary ? item.arms.filter(arm => !arm.seed || arm.seed === 1702) : item.arms;
      return <Panel title={item.name} key={item.name}><p>{item.scope} · {num(item.rows)} final transactions · {num(item.fraud)} fraud labels</p>
        {item.arms.some(arm => arm.seed && arm.seed !== 1702) && <button className="secondary" aria-pressed={!onlyPrimary} onClick={() => setOnlyPrimary(!onlyPrimary)}>{onlyPrimary ? 'Show all seeds' : 'Show primary seed'}</button>}
        <div className="table-scroll"><table><caption className="sr-only">Additional benchmark arms</caption><thead><tr><th>Experimental arm</th><th>Reviews</th><th>Fraud found</th><th>Precision</th><th>Recall</th><th>Average precision</th><th>ROC-AUC</th></tr></thead><tbody>
          {rows.map(arm => <tr key={arm.name}><th scope="row">{arm.name}</th><td>{num(arm.reviews)}</td><td>{num(arm.fraud_found)}</td><td>{pct(arm.precision)}</td><td>{pct(arm.recall)}</td><td>{score(arm.ap)}</td><td>{score(arm.roc)}</td></tr>)}
        </tbody></table></div>
      </Panel>;
    })}
  </>;
}

function Exports({ active, role }) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [version, updated] = useState(0);
  const [audit] = useRead(role === 'operator' ? '/api/audit' : null, version);
  async function download() {
    setBusy(true); setError('');
    try {
      const data = await api('/api/exports', { method: 'POST' });
      const href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + '\n'], { type: 'application/json' }));
      const element = document.createElement('a'); element.href = href; element.download = 'fraud-assessment.json';
      element.click(); setTimeout(() => URL.revokeObjectURL(href), 1000);
      setMessage(`Assessment downloaded. Content SHA-256 ${data.content_sha256}`); updated(v => v + 1);
    } catch (error) { setError(error.message); }
    finally { setBusy(false); }
  }
  return <><div className="page-heading"><div><h1>Evidence exports</h1><p>Download verified research metrics and aggregated human review outcomes.</p></div></div>
    <Panel title="Reproducible assessment"><p>Includes provenance, data quality, policy performance, threshold analysis, disposition totals, and a content hash. Export permissions are limited to the local operator.</p>
    <button className="primary" disabled={!active || role !== 'operator' || busy} onClick={download}>{busy ? 'Preparing…' : 'Download assessment JSON'}</button>
    {message && <p role="status" className="wrap">{message}</p>}{error && <p role="alert" className="error-text">{error}</p>}</Panel>
    {role === 'operator' && <Panel title="Audit activity">{audit?.events.length > 0 ? <div className="table-scroll"><table><thead><tr><th>Action</th><th>Actor</th><th>Time</th></tr></thead><tbody>{audit.events.map((item, i) => <tr key={i}><td>{item.action}</td><td>{item.actor}</td><td>{date.format(new Date(item.recorded_at))}</td></tr>)}</tbody></table></div> : <p className="empty">No audit activity yet.</p>}</Panel>}
  </>;
}

function App() {
  const [home, setHome] = useState(null);
  const [view, setView] = useState('Overview');
  const [initial, setInitial] = useState(true);
  const [fault, setFault] = useState('');
  const main = useRef(null);
  const initialHome = async () => { setHome(await api('/api/home')); };
  useEffect(() => { initialHome().catch(error => { if (error.status !== 401) setFault(error.message); }).finally(() => setInitial(false)); }, []);
  const active = home?.dataset.status === 'ready';
  const [evidence, evidenceError] = useRead(active ? '/api/evidence' : null);
  if (!home) return <><Login onEnter={initialHome} initial={initial} />{fault && <div role="alert" className="global-error">{fault}</div>}</>;
  function go(target) { setView(target); requestAnimationFrame(() => main.current?.focus()); }
  function refresh() { return initialHome().catch(error => setFault(error.message)); }
  async function logout() { await api('/api/session', { method: 'DELETE' }); setHome(null); setView('Overview'); }
  const content = {
    Overview: <Overview home={home} evidence={evidence} go={go} />,
    'Review queue': <Queue active={active} onChange={refresh} />,
    'Review history': <History />,
    'Research results': <Research home={home} evidence={evidence} />,
    Datasets: <Datasets home={home} evidence={evidence} onChange={refresh} />,
    'Model registry': <Registry registry={home.registry} evidence={evidence} />,
    Exports: <Exports active={active} role={home.role} />,
  };
  return <div className="shell"><a className="skip" href="#content">Skip to content</a><aside className="sidebar"><Logo />
    <nav aria-label="Reviewer workspace">{['Workspace', 'Evidence'].map(group => <div className="nav-group" key={group}><span>{group}</span>
    {views.filter(([, section]) => section === group).map(([name]) => <button key={name} aria-current={view === name ? 'page' : undefined} onClick={() => go(name)}>{name}</button>)}</div>)}</nav>
    <div className="sidebar-footer"><span className="mode-dot" /> Local research only</div></aside><div className="content-shell">
    <header className="topbar"><span className="breadcrumb">Local workspace <span aria-hidden="true">/</span> <strong>{view}</strong></span>
      <div className="top-actions"><Status tone="neutral">{home.role === 'operator' ? 'Operator' : 'Reviewer'}</Status><button className="secondary" onClick={() => logout().catch(error => setFault(error.message))}>Sign out</button></div></header>
    <main id="content" ref={main} tabIndex={-1} className="content">{(fault || evidenceError) && <p className="error-text" role="alert">{fault || evidenceError}</p>}{content[view]}</main>
  </div></div>;
}

createRoot(document.getElementById('root')).render(<App />);
