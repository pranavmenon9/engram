<#
Starts Engram on this laptop and (optionally) gives it a public https link, so other people can try it
while your laptop is on. Everything stays on your disk (data/), so accounts, documents and memories
survive restarts.

  conda activate engram
  .\scripts\share.ps1                 # app + public link (needs cloudflared, see below)
  .\scripts\share.ps1 -NoTunnel       # app only, on http://localhost:8501

Public link: install the free Cloudflare tunnel client once with
  winget install --id Cloudflare.cloudflared
It needs no account. The link changes every time you start the script. Press Enter (or Ctrl+C) to stop.
Stop any other Engram server first (embedded Qdrant allows one process per data folder).
Visitors use YOUR laptop's CPU and YOUR Groq quota; DAILY_QUESTION_LIMIT in .env caps each user.
#>
param([switch]$NoTunnel, [int]$ApiPort = 8100, [int]$UiPort = 8501)

$ErrorActionPreference = "Stop"
$root = (git rev-parse --show-toplevel).Trim()
Set-Location $root
$logs = Join-Path $root "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null

function Test-PortFree([int]$port) {
    return -not (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
}

if (-not (Test-Path .env) -or -not (Select-String -Path .env -Pattern '^GROQ_API_KEY=.+' -Quiet)) {
    throw "Put your GROQ_API_KEY in .env first (copy .env.example to .env)."
}
# Find a Python that has Engram's packages. A terminal where `conda activate` did not take effect would
# otherwise pick the base Anaconda Python, which lacks them, so also try the usual engram env locations.
$py = $null
$candidates = @()
$cmd = Get-Command python -ErrorAction SilentlyContinue
if ($cmd) { $candidates += $cmd.Source }
foreach ($base in "anaconda3", "miniconda3", "Anaconda3", "Miniconda3") {
    $candidates += "$env:USERPROFILE\$base\envs\engram\python.exe"
}
foreach ($c in $candidates) {
    if (-not (Test-Path $c)) { continue }
    # A failing import writes to stderr, which Windows PowerShell 5.1 turns into a fatal error under "Stop".
    $ErrorActionPreference = "Continue"
    & $c -c "import uvicorn, streamlit, qdrant_client, jwt" 2>$null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = "Stop"
    if ($ok) { $py = $c; break }
}
if (-not $py) { throw "No Python with Engram's packages found. Create the env as described in the README (conda env 'engram')." }
Write-Host "Using Python: $py"
foreach ($p in $ApiPort, $UiPort) {
    if (-not (Test-PortFree $p)) { throw "Port $p is already in use. Stop that program or pass -ApiPort / -UiPort." }
}

# One login-signing key kept on disk, so people stay logged in when you restart the script.
$keyFile = Join-Path $root "data\.jwt_secret"
if (-not (Test-Path $keyFile)) {
    $bytes = New-Object byte[] 48
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    [IO.File]::WriteAllText($keyFile, [Convert]::ToBase64String($bytes))
}
if (-not $env:JWT_SECRET) { $env:JWT_SECRET = [IO.File]::ReadAllText($keyFile).Trim() }

$tunnel = $null
if (-not $NoTunnel) {
    # A terminal opened before the install still has the old PATH, so also look where winget puts it.
    $found = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($found) { $tunnel = $found.Source }
    else {
        foreach ($dir in "$env:ProgramFiles\cloudflared", "${env:ProgramFiles(x86)}\cloudflared", "$env:LOCALAPPDATA\Microsoft\WinGet\Links") {
            if (Test-Path "$dir\cloudflared.exe") { $tunnel = "$dir\cloudflared.exe"; break }
        }
    }
    if (-not $tunnel) {
        Write-Host "cloudflared is not installed, so there will be no public link (local only)." -ForegroundColor Yellow
        Write-Host "Install it once with:  winget install --id Cloudflare.cloudflared   then run this script again."
    }
}
$env:ENGRAM_API = "http://127.0.0.1:$ApiPort"
if ($tunnel) {
    $env:ENGRAM_DEMO_NOTICE = "This runs on its owner's laptop, so it can be offline when the laptop is off. Please do not upload anything sensitive."
}

$procs = @()
try {
    Write-Host "Starting the API (the first start loads the models, about a minute)..."
    $procs += Start-Process $py -ArgumentList "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", $ApiPort `
        -RedirectStandardOutput "$logs\api.out.log" -RedirectStandardError "$logs\api.err.log" -WindowStyle Hidden -PassThru
    $up = $false
    for ($i = 0; $i -lt 90 -and -not $up; $i++) {
        Start-Sleep 2
        try { $up = (Invoke-WebRequest "http://127.0.0.1:$ApiPort/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { }
    }
    if (-not $up) { throw "The API did not start. Look at data\logs\api.err.log" }

    Write-Host "Starting the web page..."
    $procs += Start-Process $py -ArgumentList "-m", "streamlit", "run", "ui/app.py", "--server.port", $UiPort, "--server.headless", "true", `
        "--browser.gatherUsageStats", "false" `
        -RedirectStandardOutput "$logs\ui.out.log" -RedirectStandardError "$logs\ui.err.log" -WindowStyle Hidden -PassThru

    Write-Host ""
    Write-Host "Engram is running on this laptop:  http://localhost:$UiPort" -ForegroundColor Green

    if ($tunnel) {
        $tlog = "$logs\tunnel.err.log"
        $procs += Start-Process $tunnel -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://localhost:$UiPort" `
            -RedirectStandardOutput "$logs\tunnel.out.log" -RedirectStandardError $tlog -WindowStyle Hidden -PassThru
        $link = $null
        for ($i = 0; $i -lt 30 -and -not $link; $i++) {
            Start-Sleep 2
            if (Test-Path $tlog) {
                $m = Select-String -Path $tlog -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1
                if ($m) { $link = $m.Matches[0].Value }
            }
        }
        if ($link) { Write-Host "Public link (share this):           $link" -ForegroundColor Green }
        else { Write-Host "No public link yet; see data\logs\tunnel.err.log" -ForegroundColor Yellow }
    }
    Write-Host ""
    if ([Console]::IsInputRedirected) { while (-not $procs[0].HasExited) { Start-Sleep 5 } }  # no keyboard (tests): run until killed
    else { Read-Host "Press Enter to stop everything" }
}
finally {
    foreach ($p in $procs) {
        # /T also stops the child processes (the memory server is started by the API)
        if ($p -and -not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null }
    }
    Write-Host "Stopped."
}
