# P6.3 - Do thoi gian tung khoi tren PC (detect nhieu bien the, team, track, analytics). Output: outputs\profile_runs\ (xoa la sach)
# Usage (tai thu muc goc repo, co .venv; can gsr_yolo11m_1280.pt + outputs\<clip> da co ket qua tu python -m soccer_tracking.pipeline):
#   powershell -ExecutionPolicy Bypass -File scripts\profile_pipeline.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\profile_pipeline.ps1 -Frames 200 -SkipDetect
param(
    [string]$Video = "data/videos/test_video.mp4",
    [string]$Model = "data/models/gsr_yolo11m_1280.pt",
    [int]$Frames = 100,
    [string]$Tracker = "D_pitch_team_oc",
    [switch]$SkipDetect
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing .venv. Create it first: python -m venv .venv" }
New-Item -ItemType Directory -Force "outputs/profile_runs" | Out-Null
$log = "outputs/profile_runs/profile.log"
$args = @("-m", "soccer_tracking.profile", "--video", $Video, "--model", $Model, "--frames", "$Frames", "--tracker", $Tracker)
if ($SkipDetect) { $args += "--skip-detect" }
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $py @args 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "profile failed (exit $code). See $log" }
Write-Host "DONE -> outputs\profile_runs\profile.md  (dan bang nay vao docs\report\profiling.md)"
