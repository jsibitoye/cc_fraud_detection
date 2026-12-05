# Local fraud scoring

The `cc-fraud-score` command selects an exact entry from a local CatBoost registry. Each entry binds fitted preprocessing, model bytes, runtime versions and one review threshold. The current registry supports research fixtures and authorized local research replay. The included fixture exercises software behavior with generated data.

From the checkout, `python predict.py` uses the same command and arguments. Use `python predict.py score --help` for the input and registry options. The June baseline preserves the original script at Git revision `c8de58f03753418936eaef76bb43bf24f27dd02c` for historical reproduction.

## Install on Windows

Use 64-bit CPython 3.11.9 and an empty environment outside the checkout. From the repository root, set `$wheelhouse` to the directory of verified wheels, `$isolated` to a new environment path, and `$sourceStage` and `$output` to disposable directories for the source copy and project wheel. The source copy needs `pyproject.toml`, the `research_pipeline` Python modules, `scripts/ml_pipeline_core.py` and `scripts/output_guard.py`.

```powershell
python -m venv $isolated
$runtime = Join-Path $isolated 'Scripts/python.exe'
& $runtime -m pip install --no-index --find-links $wheelhouse --only-binary=:all: --require-hashes -r requirements-scoring-build.txt
& $runtime -m pip install --no-index --find-links $wheelhouse --only-binary=:all: --require-hashes -r requirements-scoring-win-amd64.txt
& $runtime -m pip wheel --no-deps --no-index --no-build-isolation --wheel-dir $output $sourceStage
$projectWheel = Join-Path $output 'cc_fraud_research_scoring-0.1.0-py3-none-any.whl'
& $runtime -m pip install --no-deps --no-index $projectWheel
& $runtime -m pip check
```

The wheel allowlists apply to the pinned Windows distributions. The registry's runtime record separately checks the Python version and declared package versions at model load time. The registry also checks the SHA-256 of that runtime record.

Use short controlled `TEMP` and `TMP` paths if a Windows build would exceed the path length limit. For a repeatable wheel build, set `SOURCE_DATE_EPOCH` to the Unix timestamp of the source commit before building.

## Run a synthetic fixture

From the checkout, run the following with the existing project Python environment. Set `$fixture` to a new output directory whose parent exists. The generator fits an eight-row software fixture and emits a registry digest. It records `fixture-all` and `fixture-none` with the same model and different thresholds.

```powershell
$revision = git rev-parse HEAD
$fixtureReceipt = .\.venv\Scripts\python.exe -B -m scripts.make_registry_fixture --output $fixture --source-revision $revision | ConvertFrom-Json
$pin = $fixtureReceipt.registry_sha256
$scoring = Join-Path $isolated 'Scripts/cc-fraud-score.exe'
& $scoring inspect --registry $fixture --registry-sha256 $pin --model-id fixture-all
& $scoring score --registry $fixture --registry-sha256 $pin --model-id fixture-all --purpose research-fixture --input (Join-Path $fixture 'records.json')
```

`inspect` reads manifest metadata. `score` also verifies the native CatBoost bytes and fitted state, checks the input schema and compares the fraud score with the registered `>=` threshold. Input is one UTF-8 JSON object or an array of at most 1,000 objects and 1 MiB. Every record must provide the same declared fields. Use `null` when that field's schema permits a missing cell. Boolean values are reserved for binary flags. Numeric text is checked before conversion so values such as a subnormal risk value that would become zero or a fractional hour cannot silently change meaning. Field order in JSON can vary. Results go to stdout by default. `--output` publishes a new JSON file under an existing directory and rejects existing destinations.

Each result carries the registry digest, model ID, input schema version, policy ID, score, threshold, and review flag. The input fingerprint binds the ordered field names, data values and schema version. The score is uncalibrated. The review flag is a reproducible threshold decision for research.

## Trust and evidence boundaries

Obtain the expected registry digest from the operator-approved registry record. Artifact hashes carried by a manifest establish integrity relative to that manifest. Keep the independently approved digest and provenance record under operator control. The supported CLI accepts native CatBoost models and a validated JSON preprocessing state. Historical serialized-model replay remains a separate verification workflow. The JSON state contains observed training amounts used by the empirical percentile transform and inherits the source data's access and retention rules.

Fixture output demonstrates selection, artifact checks, fitted-state restoration and decision parity. Project-level fraud effectiveness requires independently obtained outcomes and a frozen evaluation policy, including recall and false-alert workload at fixed investigation capacity. [Evaluation protocol](evaluation-protocol-v1.md).
