# Run the full SoccerNet-GSR 3-step evaluation (prepare -> track -> evaluate).
# Usage (from repo root, with .venv present):
#   powershell -ExecutionPolicy Bypass -File scripts\run_gsr_eval.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_gsr_eval.ps1 -Split valid -Mode gt
#   powershell -ExecutionPolicy Bypass -File scripts\run_gsr_eval.ps1 -MaxSeqs 3     # quick check
#   powershell -ExecutionPolicy Bypass -File scripts\run_gsr_eval.ps1 -Mode all       # gt + gmc + gate (H quality gate)
# Mode: gt (H from labels, upper bound) | gmc (anchor from labels + camera-motion tracking) |
#       gate (= gmc but frames failing the H quality gate fall back to pixel IoU) | both (gt+gmc) | all (gt+gmc+gate)
# Output: outputs\soccernet_test\<Mode_dir>\results\summary_<split>.md  (+ run.log)
param(
    [string]$Split = "test",
    [ValidateSet("gt", "gmc", "gate", "both", "all")][string]$Mode = "both",
    [int]$AnchorWindow = 80,
    [int]$MaxSeqs = 0,
    [string[]]$Trackers = @("sort", "B_pitch", "D_pitch_team_oc", "D_tuned")
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing .venv. Create it first: python -m venv .venv" }
$data = "data/SoccerNetGS"
if (-not (Test-Path "$data/$Split")) { throw "Missing $data/$Split (download + unzip the dataset first)" }

function Invoke-Step([string]$Log, [string[]]$PyArgs) {
    Write-Host ">> python $($PyArgs -join ' ')"
    # Python writes warnings/logs to stderr; in PS 5.1 that becomes an error record under "Stop".
    # So run the native command with "Continue", turn every line into plain text, and judge by exit code only.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "Step failed (exit $code). See $Log" }
}

function Run-One([string]$HMode) {
    $gate = ($HMode -eq "gate")
    if ($gate) { $HMode = "gmc" }
    $dir = if ($gate) { "gate" } else { $HMode }
    $out = "outputs/soccernet_test/${dir}_${Split}"     # e.g. outputs/soccernet_test/gt_test
    New-Item -ItemType Directory -Force $out | Out-Null
    $log = "$out/run.log"
    "=== $(Get-Date -Format s)  split=$Split h-mode=$HMode ===" | Out-File $log -Append -Encoding utf8
    $gmcSeqs = "outputs/soccernet_test/gmc_${Split}/seqs"
    if ($gate -and (Test-Path $gmcSeqs) -and -not (Test-Path "$out/seqs")) {
        Write-Host ">> reuse prepared sequences from gmc_${Split} (same H, only tracking changes)"
        Copy-Item -Recurse $gmcSeqs "$out/seqs"
    } else {
        $prep = @("-m", "soccer_tracking.gsr.prepare", "--data", $data, "--split", $Split,
                  "--det-source", "gt", "--h-mode", $HMode, "--out", $out, "--anchor-window", "$AnchorWindow")
        if ($HMode -eq "gmc") { $prep += "--no-drift" }
        if ($MaxSeqs -gt 0) { $prep += @("--max-seqs", "$MaxSeqs") }
        Invoke-Step $log $prep
    }
    $trk = @("-m", "soccer_tracking.gsr.track", "--split", $Split, "--out", $out)
    if ($gate) { $trk += "--h-gate" }
    Invoke-Step $log ($trk + @("--tracker") + $Trackers)
    Invoke-Step $log @("-m", "soccer_tracking.gsr.evaluate", "--data", $data, "--split", $Split, "--out", $out)
    Write-Host "DONE $HMode -> $out/results/summary_$Split.md"
}

$modes = switch ($Mode) { "both" { @("gt", "gmc") } "all" { @("gt", "gmc", "gate") } default { @($Mode) } }
foreach ($m in $modes) { Run-One $m }
Write-Host "ALL DONE"
