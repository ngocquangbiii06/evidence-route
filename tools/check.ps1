param(
    [ValidateSet("Fast", "Standard", "Full")][string]$Mode = "Standard",
    [string]$BaseRef = "main",
    [string]$AllowDiff = "",
    [string[]]$TestPaths = @(),
    [string]$ExpectedG2Outputs = "tests/golden/g2_unwaived_bd82356.json",
    [string]$ReplayDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-ProjectCheck {
    & uv run --python 3.12 @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $env:PYTHONHASHSEED = "1"
    git show-ref --verify --quiet "refs/remotes/origin/$BaseRef"
    switch ($LASTEXITCODE) {
        0 { $resolvedBase = "origin/$BaseRef" }
        1 { $resolvedBase = $BaseRef }
        default { exit $LASTEXITCODE }
    }

    Invoke-ProjectCheck ruff format --check .
    Invoke-ProjectCheck ruff check .
    if ($Mode -ne "Fast") {
        Invoke-ProjectCheck pyright
        Invoke-ProjectCheck python scripts/build_leak_index.py --check
        Invoke-ProjectCheck python tools/quality_gates.py check
    }
    Invoke-ProjectCheck python tools/quality_gates.py check --base-ref $resolvedBase

    $golden = @("python", "scripts/golden_check.py", "--verify")
    if ($Mode -eq "Fast") {
        Invoke-ProjectCheck pytest -q -p no:cacheprovider -m "not slow" @TestPaths
        $golden += @("--datasets", "dev")
    } else {
        Invoke-ProjectCheck python tools/quality_gates.py commits "$resolvedBase..HEAD"
        Invoke-ProjectCheck python scripts/build_legal_vectors.py --verify-committed
        Invoke-ProjectCheck python scripts/build_receipt_ocr_fixtures.py --verify-committed
        Invoke-ProjectCheck pytest -q -p no:cacheprovider
    }

    $defaultDiff = "tests/golden/allow_diff.json"
    if (-not $AllowDiff -and (Test-Path -LiteralPath $defaultDiff -PathType Leaf)) {
        $AllowDiff = $defaultDiff
    }
    if ($AllowDiff) { $golden += @("--allow-diff", $AllowDiff) }
    Invoke-ProjectCheck @golden
    if ($Mode -ne "Fast") {
        Invoke-ProjectCheck python scripts/grade_golden.py --verify
    }

    if ($Mode -eq "Full") {
        if (-not $ReplayDir -and -not (Test-Path -LiteralPath "tmp/w1_live_g2_v3/rep_1" -PathType Container)) {
            $commonGit = git rev-parse --path-format=absolute --git-common-dir 2>$null
            if ($LASTEXITCODE -eq 0 -and $commonGit) {
                $cand = Join-Path (Split-Path -Parent $commonGit.Trim()) "tmp/w1_live_g2_v3/rep_1"
                if (Test-Path -LiteralPath $cand -PathType Container) { $ReplayDir = $cand }
            }
        }
        $g2Args = @("python", "scripts/replay_check.py", "--verify", "--allow-output-diff", "tests/golden/g2_allow_diff.json", "--expected-outputs", $ExpectedG2Outputs)
        if ($ReplayDir) { $g2Args += @("--replay-dir", $ReplayDir) }
        Invoke-ProjectCheck @g2Args
    }
} finally {
    Pop-Location
}
