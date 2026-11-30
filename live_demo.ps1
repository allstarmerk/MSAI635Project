# Live demo runner for Windows (PowerShell).
# Runs the live demo steps from the README in order. Each step must finish and
# produce its output files before the next one starts; the script stops with a
# message if anything fails.
#
#   .\live_demo.ps1                 run every step, pausing between demos
#   .\live_demo.ps1 -From 3         start at Demo 3
#   .\live_demo.ps1 -SkipTests      skip the test check
#   .\live_demo.ps1 -NoPause        run straight through without waiting for Enter
#
# If Windows blocks the script, run:
#   powershell -ExecutionPolicy Bypass -File .\live_demo.ps1

param(
    [int]$From = 1,
    [switch]$SkipTests,
    [switch]$NoPause
)

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

[Environment]::CurrentDirectory = $PSScriptRoot

# Use the project's .venv (or venv), else the environment that is already
# active, else whatever "python" is on the PATH.
$Python = $null
foreach ($candidate in @(
        (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
        (Join-Path $PSScriptRoot "venv\Scripts\python.exe"))) {
    if (Test-Path $candidate) { $Python = $candidate; break }
}
if (-not $Python -and $env:VIRTUAL_ENV -and (Test-Path (Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"))) {
    $Python = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
}
if (-not $Python) {
    $found = Get-Command python -ErrorAction SilentlyContinue
    if ($found) { $Python = $found.Source }
}
if (-not $Python) {
    Write-Host "No Python found. Follow 'First time on a new computer' in the README first." -ForegroundColor Red
    exit 1
}
Write-Host "Project folder: $PSScriptRoot"
Write-Host "Python:         $Python"
& $Python -c "import numpy, pandas, matplotlib, gymnasium, pytest" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "This Python is missing the project's packages. Run:" -ForegroundColor Red
    Write-Host "  `"$Python`" -m pip install -r requirements.txt" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "experiments\dqn\runs.zip")) {
    Write-Host "The saved models are missing. Run 'git checkout DevBranch' and 'git pull' first." -ForegroundColor Red
    exit 1
}

function Write-Banner([string]$Text) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $Text" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}

function Stop-Demo([string]$Message) {
    Write-Host ""
    Write-Host "STOPPED: $Message" -ForegroundColor Red
    exit 1
}

function Wait-Presenter([string]$Next) {
    if ($NoPause) { return }
    Write-Host ""
    Read-Host "Press Enter to continue to $Next" | Out-Null
}

# Runs one Python command and stops the demo if it fails.
function Invoke-Step([string]$Label, [string[]]$PyArgs) {
    Write-Host ""
    Write-Host "> python $($PyArgs -join ' ')" -ForegroundColor DarkGray
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) { Stop-Demo "$Label failed (exit code $LASTEXITCODE)." }
}

# Confirms the step wrote the files the next step or the audience needs.
function Assert-Files([string[]]$Paths) {
    foreach ($p in $Paths) {
        if (-not (Test-Path $p)) { Stop-Demo "Expected output is missing: $p" }
    }
    Write-Host "OK: all expected files were written." -ForegroundColor Green
}

function Open-Files([string[]]$Paths) {
    foreach ($p in $Paths) { Invoke-Item $p }
}

function Clear-Output([string]$Dir) {
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir }
}

# ---------------------------------------------------------------- get ready
if ($From -le 0 -or $From -gt 5) { Stop-Demo "-From must be between 1 and 5." }

if (-not $SkipTests) {
    Write-Banner "Get ready: running the test suite"
    Invoke-Step "The test suite" @("-m", "pytest", "-q", "tests")
    Write-Host "Tests passed." -ForegroundColor Green
}

# ---------------------------------------------------------------- Demo 1
if ($From -le 1) {
    Write-Banner "Demo 1: live trading page"
    Write-Host "Starting the page; it opens in the browser."
    $server = Start-Process -FilePath $Python -ArgumentList "`"$(Join-Path $PSScriptRoot 'run_demo.py')`"" `
        -WorkingDirectory $PSScriptRoot -NoNewWindow -PassThru
    Start-Sleep -Seconds 4
    if ($server.HasExited) { Stop-Demo "The trading page did not start (exit code $($server.ExitCode))." }
    Write-Host ""
    Write-Host "Press Play, then type another Market seed and select Load market." -ForegroundColor Yellow
    Read-Host "Press Enter here when finished to close the page server" | Out-Null
    Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    $server.WaitForExit()
    Write-Host "Trading page stopped." -ForegroundColor Green
}

# ---------------------------------------------------------------- Demo 2
if ($From -le 2) {
    Wait-Presenter "Demo 2 (train the agents live)"
    Write-Banner "Demo 2: train Q-learning, SARSA and DQN live"
    Clear-Output "results\smoke"
    Invoke-Step "Training" @("run_experiment.py", "--methods", "q_learning", "sarsa", "dqn",
        "--dqn-learning-rate", "0.001", "--episodes", "20", "--eval-episodes", "5",
        "--seed", "17", "--out", "results/smoke")
    $files = @("results\smoke\learning_curves.png", "results\smoke\policy_dqn_zeta0.1.png")
    Assert-Files $files
    Open-Files $files
    Write-Host ""
    Write-Host "The 20-episode curve only shows the pipeline running. Opening the real curve:" -ForegroundColor Yellow
    Write-Host "5,000 training episodes, averaged over the 8 training seeds of the full study."
    Assert-Files @("experiments\learning_curves\learning_curves.png")
    Open-Files @("experiments\learning_curves\learning_curves.png")
}

# ---------------------------------------------------------------- Demo 3
if ($From -le 3) {
    Wait-Presenter "Demo 3 (main results from the saved models)"
    Write-Banner "Demo 3: main results from the saved models"
    Clear-Output "results\dqn-replay"
    Invoke-Step "Unzipping the saved runs" @("-m", "zipfile", "-e", "experiments/dqn/runs.zip", "results/dqn-replay")
    $runs = @(Get-ChildItem -Directory "results\dqn-replay\final\run-*" | ForEach-Object { $_.FullName })
    if ($runs.Count -eq 0) { Stop-Demo "No saved runs were found in results\dqn-replay\final." }
    Write-Host "Found $($runs.Count) saved runs."
    Invoke-Step "The comparison" (@("compare_runs.py", "--out", "results/dqn-replay/summary",
        "--paired-reference", "q_learning") + $runs)
    Assert-Files @("results\dqn-replay\summary\strategy_means.csv")
    Invoke-Step "The comparison chart" @("plot_comparison.py", "results/dqn-replay/summary",
        "--out", "results/dqn-replay/summary/comparison.png")
    Assert-Files @("results\dqn-replay\summary\comparison.png")
    Open-Files @("results\dqn-replay\summary\comparison.png")
}

# ---------------------------------------------------------------- Demo 4
if ($From -le 4) {
    Wait-Presenter "Demo 4 (PPO and the full comparison table)"
    Write-Banner "Demo 4: PPO and the full comparison table"
    Clear-Output "results\ppo-replay"
    Invoke-Step "The PPO evaluation" @("run_ppo_study.py", "evaluate", "--out", "results/ppo-replay", "--workers", "4")
    Assert-Files @("results\ppo-replay\strategy_means.csv", "results\ppo-replay\paired_differences.csv")
}

# ---------------------------------------------------------------- Optional
if ($From -le 5) {
    Write-Host ""
    if ($NoPause) { $answer = "y" } else {
        $answer = Read-Host "Run the optional five-strategy inventory study (about 20 seconds)? [y/N]"
    }
    if ($answer -match "^[yY]") {
        Write-Banner "Optional: five-strategy inventory study"
        Clear-Output "results\five-strategy"
        Invoke-Step "The threshold validation" @("study_threshold.py", "--out", "results/five-strategy/threshold_validation.csv")
        Assert-Files @("results\five-strategy\threshold_validation.csv")
        Invoke-Step "The inventory study" @("run_inventory_study.py", "--out", "results/five-strategy",
            "--threshold-table", "results/five-strategy/threshold_validation.csv", "--workers", "4")
        Assert-Files @("results\five-strategy\episodes.csv.gz")
        Invoke-Step "The study summary" @("summarize_inventory_study.py", "results/five-strategy/episodes.csv.gz",
            "--out", "results/five-strategy/summary")
        Assert-Files @("results\five-strategy\summary\strategy_means.csv")
        Open-Files @("results\five-strategy\summary\strategy_means.csv")
    }
}

Write-Banner "Live demo complete"
