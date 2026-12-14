<#
.SYNOPSIS
    One-shot Windows + WSL2 setup for local Qwen3.5 / Qwen3-Coder coding on
    HP ZBook Fury (64GB RAM, 16GB RTX PRO 4000 Blackwell).

.DESCRIPTION
    1. Verifies NVIDIA GPU driver on Windows.
    2. Configures %USERPROFILE%\.wslconfig (48GB RAM cap + localhostForwarding).
    3. Installs VS Code extensions (Remote - WSL + Roo Code).
    4. Runs wsl/setup-wsl.sh inside WSL2 to:
       - Install CUDA Toolkit for WSL2 (without overwriting the Windows GPU driver)
       - Build llama.cpp natively for Blackwell (sm_120) with FlashAttention all-quants
       - Install OpenCode TUI + pre-configured opencode.json
       - Install `fury-llm` launcher into ~/.local/bin
       - Optionally pull model GGUF(s), start llama-server, and run end-to-end verification.

.EXAMPLE
    .\setup.ps1
    .\setup.ps1 -Model both
    .\setup.ps1 -Distro Ubuntu-24.04 -Model qwen3-coder
#>

[CmdletBinding()]
param(
    [string]$Distro = "",
    [ValidateSet("qwen35", "qwen3-coder", "both", "none")]
    [string]$Model = "qwen35",
    [switch]$SkipWslConfig,
    [switch]$SkipVsCode,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Write-Warn([string]$Message) {
    Write-Host "    [WARN] $Message" -ForegroundColor Yellow
}

function Write-Ok([string]$Message) {
    Write-Host "    [OK] $Message" -ForegroundColor Green
}

$RepoRoot = $PSScriptRoot
$WslConfigTemplate = Join-Path $RepoRoot "configs\wslconfig.template"
$RooSettingsPath = Join-Path $RepoRoot "configs\roo-code-settings.json"

Write-Host "==================================================================" -ForegroundColor DarkCyan
Write-Host "  Fury 16GB Blackwell Local Coding Setup (llama.cpp + Roo + OpenCode)" -ForegroundColor White
Write-Host "==================================================================" -ForegroundColor DarkCyan

# 1. Check Windows NVIDIA GPU
Write-Step "Checking Windows NVIDIA GPU & driver"
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $gpuInfo = & nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Ok "Detected GPU: $gpuInfo"
    } else {
        Write-Warn "nvidia-smi returned an error: $gpuInfo"
    }
} else {
    Write-Warn "nvidia-smi not found on Windows PATH. Ensure the latest NVIDIA RTX / Game Ready / Studio Blackwell driver is installed on Windows."
}

# 2. Check WSL2 availability
Write-Step "Checking WSL2"
$wslCmd = Get-Command wsl.exe -ErrorAction SilentlyContinue
if (-not $wslCmd) {
    throw "wsl.exe not found. Run 'wsl --install -d Ubuntu-24.04' in an Administrator PowerShell, reboot, then re-run setup.ps1."
}

$wslArgs = @()
if ($Distro -ne "") {
    $wslArgs += @("-d", $Distro)
    Write-Ok "Using specified WSL distro: $Distro"
} else {
    Write-Ok "Using default WSL distro (pass -Distro <name> to override)"
}

# Quick sanity check that WSL responds
$wslCheck = & wsl.exe @wslArgs -- echo "wsl-ok" 2>&1
if ($LASTEXITCODE -ne 0 -or ($wslCheck -join "") -notmatch "wsl-ok") {
    throw "Failed to run a command inside WSL ($wslCheck). Ensure a WSL2 Ubuntu distro is installed and initialized (run 'wsl --install -d Ubuntu-24.04')."
}

# 3. Configure %USERPROFILE%\.wslconfig
if (-not $SkipWslConfig) {
    Write-Step "Configuring %USERPROFILE%\.wslconfig (48GB RAM for MoE offloading)"
    $targetWslConfig = Join-Path $env:USERPROFILE ".wslconfig"
    $desiredContent = Get-Content -Raw -Path $WslConfigTemplate
    $needsShutdown = $false

    if (Test-Path $targetWslConfig) {
        $existingContent = Get-Content -Raw -Path $targetWslConfig
        if ($existingContent.Trim() -eq $desiredContent.Trim()) {
            Write-Ok ".wslconfig already matches recommended template."
        } else {
            $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
            $backupPath = "$targetWslConfig.bak.$stamp"
            Copy-Item -Path $targetWslConfig -Destination $backupPath -Force
            Set-Content -Path $targetWslConfig -Value $desiredContent -Encoding ASCII
            Write-Ok "Updated $targetWslConfig (backup saved to $backupPath)."
            $needsShutdown = $true
        }
    } else {
        Set-Content -Path $targetWslConfig -Value $desiredContent -Encoding ASCII
        Write-Ok "Created $targetWslConfig."
        $needsShutdown = $true
    }

    if ($needsShutdown) {
        Write-Host "    Restarting WSL2 so the new 48GB memory cap takes effect..." -ForegroundColor Yellow
        & wsl.exe --shutdown
        Start-Sleep -Seconds 2
        Write-Ok "WSL2 restarted."
    }
} else {
    Write-Step "Skipping .wslconfig update (-SkipWslConfig)"
}

# 4. Install VS Code extensions (Remote - WSL + Roo Code)
if (-not $SkipVsCode) {
    Write-Step "Installing VS Code extensions (Remote - WSL & Roo Code)"
    $codeCmd = Get-Command code -ErrorAction SilentlyContinue
    if ($codeCmd) {
        $extensions = @(
            "ms-vscode-remote.remote-wsl",
            "rooveterinaryinc.roo-cline"
        )
        foreach ($ext in $extensions) {
            Write-Host "    Installing $ext ..."
            & code --install-extension $ext --force | Out-Null
            if ($LASTEXITCODE -eq 0) {
                Write-Ok "Installed $ext"
            } else {
                Write-Warn "Failed to install $ext automatically. Install it from the VS Code Marketplace."
            }
        }
    } else {
        Write-Warn "'code' CLI not found on PATH. Open VS Code -> Command Palette -> 'Shell Command: Install code command in PATH', or install 'Remote - WSL' and 'Roo Code' manually."
    }
} else {
    Write-Step "Skipping VS Code extension install (-SkipVsCode)"
}

# 5. Convert repo path to WSL path and run wsl/setup-wsl.sh
Write-Step "Running WSL2 build & configuration (CUDA toolkit + llama.cpp Blackwell + OpenCode)"
$repoRootForWsl = $RepoRoot.Replace('\', '/')
$wslRepoPath = (& wsl.exe @wslArgs -- wslpath -u "$repoRootForWsl").Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($wslRepoPath)) {
    throw "Could not convert '$RepoRoot' to a WSL path."
}
Write-Ok "WSL repo path: $wslRepoPath"

$setupFlags = @("--model", $Model, "--skip-windows")
if ($SkipVerify) {
    $setupFlags += "--skip-verify"
}
$setupFlagsStr = ($setupFlags -join " ")

# Normalize potential CRLF in case the repo was downloaded as a GitHub ZIP on Windows.
# Use LF-only lines so bash never sees trailing CRs when setup.ps1 has Windows CRLF endings.
$bashLines = @(
    'set -euo pipefail',
    ('REPO="{0}"' -f $wslRepoPath),
    'sed -i ''s/\r$//'' "$REPO/wsl/setup-wsl.sh" "$REPO/wsl/fury-llm" "$REPO/wsl/verify.py" "$REPO/configs/models.env" 2>/dev/null || true',
    'chmod +x "$REPO/wsl/setup-wsl.sh" "$REPO/wsl/fury-llm" "$REPO/wsl/verify.py"',
    ('bash "$REPO/wsl/setup-wsl.sh" {0}' -f $setupFlagsStr)
)
$bashCmd = ($bashLines -join "`n")

& wsl.exe @wslArgs -- bash -lc $bashCmd
if ($LASTEXITCODE -ne 0) {
    throw "WSL setup failed with exit code $LASTEXITCODE. Review the output above."
}

# 6. Final instructions for VS Code (WSL), Roo Code, and OpenCode
Write-Host "`n==================================================================" -ForegroundColor Green
Write-Host "  Setup complete! Here is how to start coding in VS Code (WSL):" -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "STEP 1 - Open your codebase in VS Code connected to WSL:" -ForegroundColor Cyan
Write-Host "   - In VS Code, click the blue '><' button (bottom-left) -> 'Connect to WSL',"
Write-Host "     OR open a WSL terminal in your project folder and run:  code ."
Write-Host ""
Write-Host "STEP 2A - Use Roo Code (VS Code GUI agent, one-time 2-click import):" -ForegroundColor Cyan
Write-Host "   - Open the Roo Code sidebar -> Settings (gear icon) -> scroll to bottom -> Import Settings."
Write-Host "   - Select: $RooSettingsPath" -ForegroundColor White
Write-Host "   - Active profile: 'fury-local-coder' (http://127.0.0.1:8080/v1, maxTokens=16384)."
Write-Host ""
Write-Host "STEP 2B - Use OpenCode TUI (in VS Code's WSL terminal, already configured):" -ForegroundColor Cyan
Write-Host "   - Open VS Code's WSL terminal (Ctrl+``) in any repo and run:"
Write-Host "     fury-llm opencode" -ForegroundColor White
Write-Host ""
Write-Host "STEP 3 - Switch models or auto-tune anytime in WSL (auto-downloads if not cached):" -ForegroundColor Cyan
Write-Host "   fury-llm start qwen35        # Qwen3.5-35B-A3B (tuned thinking, budget 2048)"
Write-Host "   fury-llm start qwen35-fast   # Qwen3.5-35B-A3B (instant non-thinking)"
Write-Host "   fury-llm start qwen3-coder   # Qwen3-Coder-30B-A3B (fast dedicated coder)"
Write-Host "   fury-llm tune qwen35         # Optional: benchmark & save fastest VRAM/MoE split"
Write-Host "   fury-llm verify              # Re-run CUDA + tok/s + non-truncation + tool_calls checks"
Write-Host ""
