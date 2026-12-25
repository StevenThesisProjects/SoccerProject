# Kiểm tra trước khi ĐÓNG BĂNG code (tag v1.0): ruff + pytest + chạy lại pipeline cuối, gom số vào final_numbers.md.
# Bước 1 (cần GPU, ~4 phút với SNGS-021):
#   powershell -ExecutionPolicy Bypass -File scripts\freeze_v1.ps1                           # ghi docs\report\final_numbers.md
#   powershell -ExecutionPolicy Bypass -File scripts\freeze_v1.ps1 -Video vmquan_clip1.mp4   # clip khác
# Bước 2: commit final_numbers.md, merge vào main, rồi:
#   powershell -ExecutionPolicy Bypass -File scripts\freeze_v1.ps1 -Tag                      # ruff + pytest, tạo tag; KHÔNG chạy lại, KHÔNG push
param(
    [string]$Video = "SNGS-021.mp4",
    [switch]$Tag,
    [string]$Version = "v1.0",
    [string]$Remote = "team"
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Không thấy .venv" }
$log = "outputs/freeze_$Version.log"
$final = "docs/report/final_numbers.md"
New-Item -ItemType Directory -Force "outputs" | Out-Null

function Invoke-Step([string]$Title, [string[]]$PyArgs) {
    Write-Host "== $Title" -ForegroundColor Cyan
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "LỖI: $Title (exit $code). Xem $log" }
}

if ($Tag) {     # kiểm trước khi chạy test: final_numbers.md đã commit và không còn file sửa dở
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Chưa cài git" }
    & git ls-files --error-unmatch $final 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "$final chưa commit - chạy bước 1 rồi commit file này" }
    if (& git status --porcelain) { throw "Working tree chưa sạch (git status) - commit/merge xong rồi chạy lại với -Tag" }
}

Invoke-Step "ruff" @("-m", "ruff", "check", "src", "tests", "run_pipeline.py")
Invoke-Step "pytest" @("-m", "pytest", "-q")

if ($Tag) {
    & git tag -a $Version -m "Capstone Design 2 - $Version (code freeze)"
    if ($LASTEXITCODE -ne 0) { throw "git tag lỗi" }
    Write-Host "Đã tạo tag $Version (CHƯA push). Push khi sẵn sàng: git push $Remote $Version" -ForegroundColor Green
    return
}

# Ghi vào outputs/freeze_<version>/, không đè kết quả demo trong videos\output
$outRoot = "outputs/freeze_$Version"
Invoke-Step "pipeline: $Video (quét lại từ đầu)" @("run_pipeline.py", "--video", $Video, "--output", $outRoot)

$clip = [IO.Path]::GetFileNameWithoutExtension($Video)
$bench = "outputs/track_tune/test1280_hft_dedup/results/quick_test.csv"
$lines = @("# Số liệu cuối ($Version) - $(Get-Date -Format s)", "", "## SoccerNet-GSR test, 49 video", "")
if (Test-Path $bench) {
    $r = Import-Csv $bench | Where-Object { $_.tracker -eq "gnn_reid-tt_mr60_g25s0l0" }
    if (-not $r) { throw "$bench không có dòng gnn_reid-tt_mr60_g25s0l0" }
    $lines += @("Đọc từ ``$bench`` (không chạy lại).", "",
                "| HOTA | DetA | AssA | IDF1 | Heatmap all | Heatmap từng cầu thủ |", "|---|---|---|---|---|---|",
                "| $($r.HOTA) | $($r.DetA) | $($r.AssA) | $($r.IDF1) | $($r.all_sim) | $($r.best_sim) |")
} else {
    $lines += "Không thấy ``$bench`` trên máy này."
}
$lines += @("", "## Video thật: $clip", "")
$lines += Get-Content "$outRoot/$clip/report.md" -Encoding UTF8 | Select-Object -Skip 1 |
    Where-Object { $_ -notlike "Video: *" } | ForEach-Object { $_ -replace '^## ', '### ' }
[IO.File]::WriteAllLines((Join-Path (Get-Location) $final), [string[]]$lines, (New-Object Text.UTF8Encoding $false))
Write-Host "Đã ghi $final. Commit file này, merge vào main, rồi chạy lại với -Tag." -ForegroundColor Green
