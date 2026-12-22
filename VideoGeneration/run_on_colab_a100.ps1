<#
.SYNOPSIS
    透過 colab-cli 自動建立 Google Colab A100 工作階段、上傳並執行 Wan2.1 影片生成程式，完成後自動下載 MP4 回本機。

.EXAMPLE
    # 1. 文生影片 (T2V, 預設 Wan2.1-T2V-1.3B, 480p, 49 幀)
    .\run_on_colab_a100.ps1 -Mode t2v -Prompt "A cute corgi astronaut walking on the moon, cinematic lighting"

.EXAMPLE
    # 2. 文生影片使用 14B 模型 + 720p，完成後自動釋放 A100
    .\run_on_colab_a100.ps1 -Mode t2v -Model "Wan-AI/Wan2.1-T2V-14B-Diffusers" -Resolution 720p -NumFrames 81 -StopAfterRun

.EXAMPLE
    # 3. 圖生影片 (I2V, 上傳本機圖片)
    .\run_on_colab_a100.ps1 -Mode i2v -ImagePath "..\diffuser_1_20261222\outputs\20261222_064027_sd-turbo_seed42.png" -Prompt "The corgi astronaut happily walks forward on the moon surface, cinematic"
#>

[CmdletBinding()]
param(
    [ValidateSet("t2v", "i2v")]
    [string]$Mode = "t2v",

    [string]$SessionName = "wan21-a100",

    [ValidateSet("A100", "L4", "G4", "H100", "T4")]
    [string]$Gpu = "A100",

    [switch]$HighMem,

    [string]$Model = "",

    [string]$Prompt = "",

    [string]$ImagePath = "",

    [ValidateSet("480p", "720p")]
    [string]$Resolution = "480p",

    [int]$NumFrames = 49,

    [int]$Steps = 30,

    [double]$GuidanceScale = 5.0,

    [int]$Seed = 42,

    [switch]$StopAfterRun
)

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalOutputsDir = Join-Path $ScriptDir "outputs"
if (-not (Test-Path $LocalOutputsDir)) {
    New-Item -ItemType Directory -Path $LocalOutputsDir -Force | Out-Null
}

# 1. 檢查 colab CLI 是否存在
if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    Write-Error "找不到 colab 指令，請先執行：uv tool install google-colab-cli"
    exit 1
}

# 2. 檢查或建立 Colab GPU 工作階段
Write-Host "[1/5] 檢查 Colab $Gpu 工作階段 '$SessionName'..." -ForegroundColor Cyan
$statusOut = colab status -s $SessionName 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "      正在建立新的 Google Colab $Gpu 工作階段..." -ForegroundColor Yellow
    if ($HighMem) {
        colab new --gpu $Gpu --high-mem -s $SessionName
    } else {
        colab new --gpu $Gpu -s $SessionName
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Error "建立 Colab $Gpu 工作階段失敗！請確認帳號額度（colab usage）或改用 -Gpu L4 重試。"
        exit 1
    }
} else {
    Write-Host "      重複使用既有工作階段：$statusOut" -ForegroundColor Green
}

# 3. 在遠端安裝 Wan2.1 所需額外套件 (ftfy, imageio-ffmpeg, sentencepiece)
Write-Host "[2/5] 安裝遠端必要套件 (ftfy, imageio, imageio-ffmpeg, sentencepiece)..." -ForegroundColor Cyan
colab install -s $SessionName ftfy imageio imageio-ffmpeg sentencepiece
if ($LASTEXITCODE -ne 0) {
    Write-Error "遠端套件安裝失敗。"
    exit 1
}

# 4. 上傳 Python 程式（若為 I2V 且提供本機圖檔則一併上傳）
$ScriptFile = if ($Mode -eq "t2v") { "t2v_wan21.py" } else { "i2v_wan21.py" }
$LocalScriptPath = Join-Path $ScriptDir $ScriptFile
$RemoteScriptPath = "/content/$ScriptFile"

Write-Host "[3/5] 上傳 $ScriptFile 至 Colab ($RemoteScriptPath)..." -ForegroundColor Cyan
colab upload -s $SessionName $LocalScriptPath $RemoteScriptPath
if ($LASTEXITCODE -ne 0) { exit 1 }

$RemoteImageArg = $ImagePath
if ($Mode -eq "i2v" -and $ImagePath -and (Test-Path $ImagePath)) {
    $ResolvedImg = (Resolve-Path $ImagePath).Path
    $Ext = [System.IO.Path]::GetExtension($ResolvedImg)
    if (-not $Ext) { $Ext = ".png" }
    $RemoteImageArg = "/content/input_image$Ext"
    Write-Host "      上傳本機圖片至 Colab ($RemoteImageArg)..." -ForegroundColor Cyan
    colab upload -s $SessionName $ResolvedImg $RemoteImageArg
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

# 5. 組合遠端執行指令並於 Colab A100 執行
$ArgList = New-Object System.Collections.Generic.List[string]
$ArgList.Add($RemoteScriptPath)
$ArgList.Add("--resolution"); $ArgList.Add($Resolution)
$ArgList.Add("--num-frames"); $ArgList.Add("$NumFrames")
$ArgList.Add("--steps"); $ArgList.Add("$Steps")
$ArgList.Add("--guidance-scale"); $ArgList.Add("$GuidanceScale")
$ArgList.Add("--seed"); $ArgList.Add("$Seed")

if ($Model) {
    $ArgList.Add("--model"); $ArgList.Add($Model)
}
if ($Prompt) {
    $ArgList.Add("--prompt"); $ArgList.Add($Prompt)
}
if ($Mode -eq "i2v" -and $RemoteImageArg) {
    $ArgList.Add("--image"); $ArgList.Add($RemoteImageArg)
}

$ArgsJson = ($ArgList | ConvertTo-Json -Compress)
$PyRunner = @"
import json, subprocess, sys
cmd = [sys.executable, "-u"] + json.loads(r'''$ArgsJson''')
print("[Colab A100] Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"Video generation script failed with exit code {ret}")
"@

Write-Host "[4/5] 開始於 Colab A100 執行 Wan2.1 ($Mode) 影片生成（首次執行會下載模型權重）..." -ForegroundColor Cyan
$ExecOutput = $PyRunner | colab exec -s $SessionName --timeout 1800
$ExecExit = $LASTEXITCODE
$ExecOutput | ForEach-Object { Write-Host $_ }

if ($ExecExit -ne 0) {
    Write-Error "Colab A100 影片生成執行失敗（ExitCode=$ExecExit）。"
    exit $ExecExit
}

# 6. 解析 SAVED_VIDEO 路徑並下載回本機 outputs/
$SavedLine = $ExecOutput | Where-Object { $_ -match "^SAVED_VIDEO=(.+)$" } | Select-Object -Last 1
if ($SavedLine -match "^SAVED_VIDEO=(.+)$") {
    $RemoteVideoPath = $Matches[1].Trim()
    $VideoFileName = [System.IO.Path]::GetFileName($RemoteVideoPath)
    $LocalVideoPath = Join-Path $LocalOutputsDir $VideoFileName
    Write-Host "[5/5] 下載生成影片至本機：$LocalVideoPath" -ForegroundColor Cyan
    colab download -s $SessionName $RemoteVideoPath $LocalVideoPath
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[完成] 影片已成功儲存至：$LocalVideoPath" -ForegroundColor Green
    }
} else {
    Write-Warning "未在輸出中偵測到 SAVED_VIDEO= 路徑，請以 'colab ls -s $SessionName /content/outputs' 檢查遠端檔案。"
}

if ($StopAfterRun) {
    Write-Host "[清理] 釋放 Colab A100 工作階段 '$SessionName'..." -ForegroundColor Yellow
    colab stop -s $SessionName
} else {
    Write-Host "[提示] 工作階段 '$SessionName' 仍保持開啟以便重複測試；使用完畢請執行：colab stop -s $SessionName" -ForegroundColor Yellow
}
