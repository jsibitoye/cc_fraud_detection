param([Parameter(Mandatory=$true)][string]$ReportPrefix, [switch]$ReproduceReview, [switch]$AllowDirty)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPrefix = [System.IO.Path]::GetFullPath((Join-Path $taskRoot $ReportPrefix))
foreach ($suffix in @('-verification.json','-stdout.txt','-tests.txt','-resources.json')) {
    if (Test-Path -LiteralPath ($taskPrefix + $suffix)) { throw "Existing evidence would be overwritten: $taskPrefix$suffix" }
}
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$taskStarted = Get-Date
$taskScript = if ($ReproduceReview) { 'scripts\reproduce_m1a_review.py' } else { 'scripts\verify_m1a.py' }
$taskArgs = @('-B', ('"' + (Join-Path $taskRoot $taskScript) + '"'), '--output', ('"' + $taskPrefix + '-verification.json"'))
if ($AllowDirty -and -not $ReproduceReview) { $taskArgs += '--allow-dirty' }
$taskProcess = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList $taskArgs -WorkingDirectory $taskRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput ($taskPrefix + '-stdout.txt') -RedirectStandardError ($taskPrefix + '-tests.txt')
$taskPeak = 0L
$taskPeaks = @{}
$taskExceeded = $false
while (-not $taskProcess.HasExited) {
    $taskTree = [System.Collections.Generic.HashSet[int]]::new()
    [void]$taskTree.Add($taskProcess.Id)
    $taskInventory = Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId
    do {
        $taskAdded = $false
        foreach ($taskInfo in $taskInventory) {
            if ($taskTree.Contains([int]$taskInfo.ParentProcessId) -and $taskTree.Add([int]$taskInfo.ProcessId)) { $taskAdded = $true }
        }
    } while ($taskAdded)
    $taskSum = 0L
    foreach ($taskId in $taskTree) {
        $taskMember = Get-Process -Id $taskId -ErrorAction SilentlyContinue
        if ($taskMember) {
            $taskPeaks[[string]$taskId] = [Math]::Max([long]$taskPeaks[[string]$taskId], [long]$taskMember.PeakWorkingSet64)
            $taskSum += [long]$taskMember.PeakWorkingSet64
        }
    }
    $taskPeak = [Math]::Max($taskPeak, $taskSum)
    if ($taskSum -gt 8GB -or ((Get-Date)-$taskStarted).TotalSeconds -gt 1800) {
        $taskExceeded = $true
        foreach ($taskId in $taskTree) { Stop-Process -Id $taskId -ErrorAction SilentlyContinue }
        break
    }
    Start-Sleep -Milliseconds 200
    $taskProcess.Refresh()
}
$taskProcess.WaitForExit()
$taskResult = [ordered]@{
    exit_code=$taskProcess.ExitCode
    elapsed_seconds=((Get-Date)-$taskStarted).TotalSeconds
    observed_process_tree_peak_bytes=$taskPeak
    observed_process_peaks=$taskPeaks
    resource_limit_exceeded=$taskExceeded
    sampling='Recursive process tree, 200ms plus process enumeration; sampled peak working sets'
}
$taskResult | ConvertTo-Json | Set-Content -LiteralPath ($taskPrefix + '-resources.json')
$taskResult | ConvertTo-Json
if ($taskExceeded -or $taskProcess.ExitCode -ne 0) { exit 1 }
