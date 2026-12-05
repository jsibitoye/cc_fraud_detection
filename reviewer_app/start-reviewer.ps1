param(
    [Parameter(Mandatory)][string]$PrivateRoot,
    [Parameter(Mandatory)][string]$ArtifactRoot,
    [string]$Source,
    [string]$Historical,
    [ValidateRange(1024,65535)][int]$Port = 8765,
    [ValidateRange(1024,65535)][int]$DatabasePort = 55465,
    [ValidatePattern('^[a-z0-9][a-z0-9-]*$')][string]$Project = 'fraud-reviewer',
    [switch]$Install
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$private = [System.IO.Path]::GetFullPath($PrivateRoot).TrimEnd('\', '/')
if ($private -eq $repo -or $private.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use a private application directory outside the Git checkout.'
}
$modelRun = (Resolve-Path -LiteralPath $ArtifactRoot).Path
New-Item -ItemType Directory -Path $private -Force | Out-Null
$venv = Join-Path $private 'venv'
$python = Join-Path $venv 'Scripts/python.exe'

function Assert-Exit([string]$operation) {
    if ($LASTEXITCODE -ne 0) { throw "$operation failed with exit code $LASTEXITCODE." }
}

function New-Secret {
    $bytes = New-Object byte[] 40
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    return [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
}

if ($Install) {
    if (-not (Test-Path -LiteralPath $python)) {
        python -m venv $venv
        Assert-Exit 'Fresh Python environment creation'
    }
    & $python -c 'import platform,sys; assert sys.version_info[:3] == (3,11,9) and platform.machine() == "AMD64", "Use CPython 3.11.9 Windows AMD64"'
    Assert-Exit 'Runtime version verification'
    & $python -m pip install --only-binary=:all: --require-hashes -r (Join-Path $repo 'requirements-scoring-win-amd64.txt') -r (Join-Path $PSScriptRoot 'requirements-web-win-amd64.txt')
    Assert-Exit 'Verified dependency installation'
    & $python -m pip check
    Assert-Exit 'Dependency consistency verification'
    Push-Location -LiteralPath (Join-Path $PSScriptRoot 'web')
    try {
        npm.cmd ci --ignore-scripts --no-audit --no-fund
        Assert-Exit 'Pinned frontend dependency installation'
        npm.cmd run build
        Assert-Exit 'Frontend build'
    } finally { Pop-Location }
}
if (-not (Test-Path -LiteralPath $python)) { throw 'Run with -Install to create the pinned environment.' }

$keysPath = Join-Path $private 'access-keys.json'
if (-not (Test-Path -LiteralPath $keysPath)) {
    # Create the file under exclusive ownership before writing local credentials.
    $handle = [System.IO.File]::Open($keysPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    $handle.Dispose()
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $access = Get-Acl -LiteralPath $keysPath
    $access.SetAccessRuleProtection($true, $false)
    $rule = [Security.AccessControl.FileSystemAccessRule]::new($identity, 'FullControl', 'Allow')
    $access.SetAccessRule($rule)
    Set-Acl -LiteralPath $keysPath -AclObject $access
    @{ operator = New-Secret; analyst = New-Secret; database = New-Secret; bootstrap = New-Secret } |
        ConvertTo-Json | Set-Content -LiteralPath $keysPath -Encoding UTF8
}
$keys = Get-Content -Raw -LiteralPath $keysPath | ConvertFrom-Json
if (@($keys.operator, $keys.analyst, $keys.database, $keys.bootstrap) | Where-Object { [string]::IsNullOrWhiteSpace($_) }) {
    throw 'The local secret file is incomplete. Use an intact private workspace.'
}
$env:REVIEWER_DB_PASSWORD = $keys.database
$env:REVIEWER_DB_ADMIN_PASSWORD = $keys.bootstrap
$env:REVIEWER_DB_PORT = [string]$DatabasePort
$env:REVIEWER_DATABASE_URL = "postgresql://reviewer:$($keys.database)@127.0.0.1:$DatabasePort/reviewer"
$env:REVIEWER_OPERATOR_KEY = $keys.operator
$env:REVIEWER_ANALYST_KEY = $keys.analyst
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

$compose = Join-Path $PSScriptRoot 'compose.yaml'
docker compose -f $compose --project-name $Project up -d --wait
Assert-Exit 'Local PostgreSQL startup'
$serverArgs = @('-m', 'reviewer_app', '--port', [string]$Port, '--model-run', $modelRun, '--work-dir', (Join-Path $private 'work'))
if ($Source) { $serverArgs += @('--source', (Resolve-Path -LiteralPath $Source).Path) }
if ($Historical) { $serverArgs += @('--historical', (Resolve-Path -LiteralPath $Historical).Path) }
Write-Host "Reviewer workbench http://127.0.0.1:$Port"
Write-Host "Access keys are in $keysPath. Keep the file private."
Push-Location -LiteralPath $repo
try {
    & $python @serverArgs
    Assert-Exit 'Local reviewer server'
} finally { Pop-Location }
