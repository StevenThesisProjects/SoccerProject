# P4 Team classifier - chay thu tren may that. TAT CA output nam trong outputs\team_test\  (xoa thu muc nay la sach).
# Usage (from repo root, with .venv present):
#   powershell -ExecutionPolicy Bypass -File scripts\run_team_test.ps1                 # clip cua nhom + 3 video SoccerNet
#   powershell -ExecutionPolicy Bypass -File scripts\run_team_test.ps1 -MaxSeqs 5 -Eval  # them danh gia lai tren valid/test
#   powershell -ExecutionPolicy Bypass -File scripts\run_team_test.ps1 -SkipSoccerNet     # chi clip cua nhom
param(
    [string]$Video = "data/videos/test_video.mp4",
    [string]$Split = "test",
    [int]$MaxSeqs = 3,
    [string[]]$Trackers = @("D_pitch_team_oc", "D_tuned"),
    [switch]$Eval,
    [switch]$SkipSoccerNet
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing .venv. Create it first: python -m venv .venv" }
$out = "outputs/team_test"
New-Item -ItemType Directory -Force "$out/logs" | Out-Null
$log = "$out/logs/run_team_test.log"

function Invoke-Step([string[]]$PyArgs) {
    Write-Host ">> python $($PyArgs -join ' ')"
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "Step failed (exit $code). See $log" }
}

# 1) Clip cua nhom: doi + vote tren tracks_baseline.csv (khong can parquet) -> video khung mau theo doi
Invoke-Step @("-m", "soccer_tracking.team.run", "tracks", "--video", $Video, "--out", $out)
# 2) Tich hop vao tracker (Cost_team) tren detections_v2.parquet: so sanh co/khong doi
Invoke-Step (@("-m", "soccer_tracking.team.run", "track", "--video", $Video, "--out", $out, "--tracker") + $Trackers)

if (-not $SkipSoccerNet) {
    $data = "data/SoccerNetGS"
    if (-not (Test-Path "$data/$Split")) { throw "Missing $data/$Split" }
    # 3) SoccerNet: tao seq + doi du doan, so sanh no_team / referee_only / predicted / oracle, ve video
    Invoke-Step @("-m", "soccer_tracking.team.gsr", "prepare", "--data", $data, "--split", $Split, "--max-seqs", "$MaxSeqs", "--out", $out)
    Invoke-Step (@("-m", "soccer_tracking.team.gsr", "ablate", "--split", $Split, "--out", $out, "--tracker") + $Trackers)
    $seqs = Get-ChildItem "$out/seqs/$Split" -Directory | Select-Object -ExpandProperty Name
    Invoke-Step (@("-m", "soccer_tracking.team.gsr", "render", "--data", $data, "--split", $Split, "--out", $out,
                   "--variant", "no_team", "predicted", "oracle", "--tracker", $Trackers[0], "--max-frames", "300", "--seq") + $seqs)
}
if ($Eval) {
    foreach ($sp in @("valid", "test")) {
        Invoke-Step @("-m", "soccer_tracking.team.evaluate", "extract", "--data", "data/SoccerNetGS", "--split", $sp, "--stride", "10", "--out", $out)
    }
    Invoke-Step @("-m", "soccer_tracking.team.evaluate", "sweep", "--split", "valid", "--out", $out)
    foreach ($sp in @("valid", "test")) {
        Invoke-Step @("-m", "soccer_tracking.team.evaluate", "report", "--split", $sp, "--config", "$out/eval/best_config.json", "--out", $out)
    }
}
Write-Host "DONE -> $out   (delete this folder to clean up)"
