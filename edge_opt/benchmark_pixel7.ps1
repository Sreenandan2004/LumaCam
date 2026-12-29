<#
.SYNOPSIS
  LumaCam Google Pixel 7 (Tensor G2) On-Device Profiler & Benchmark Runner

.DESCRIPTION
  Stages the quantized LumaCam model (.onnx or .tflite) on a connected Android device
  over ADB, executes the matching native benchmark binary (`onnxruntime_perf_test` or
  LiteRT/TFLite `benchmark_model`) across CPU, GPU, and NNAPI delegates, records
  before/after RAM and thermal/battery telemetry, and writes structured JSON + Markdown
  reports against the 33.3 ms (30 FPS) real-time viewfinder target.

  Fails fast with actionable setup instructions when no device or native benchmark
  binary is available -- never emits fabricated latency figures.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1
  powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1 -Runtime litert -Model edge_opt/models/lumacam_int8.tflite
  powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1 -Runtime onnx -Runs 50 -Warmup 10 -DryRun
#>
param(
    [ValidateSet("auto", "onnx", "litert")]
    [string]$Runtime = "auto",
    [string]$Model = "",
    [string]$BenchmarkBinary = "",
    [int]$Runs = 50,
    [int]$Warmup = 10,
    [int]$Threads = 4,
    [string[]]$Delegates = @(),
    [string]$RemoteDir = "/data/local/tmp/lumacam",
    [string]$OutputJson = "results/pixel7_benchmark.json",
    [string]$OutputMarkdown = "results/pixel7_benchmark.md",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$TargetLatencyMs = 33.33  # 30 FPS real-time viewfinder ceiling

function Resolve-AdbPath {
    $cmd = Get-Command adb -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $candidates = @()
    if ($env:LOCALAPPDATA) {
        $candidates += Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
    }
    if ($env:ANDROID_SDK_ROOT) {
        $candidates += Join-Path $env:ANDROID_SDK_ROOT "platform-tools\adb.exe"
    }
    if ($env:ANDROID_HOME) {
        $candidates += Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"
    }

    foreach ($path in $candidates) {
        if (Test-Path $path) { return $path }
    }
    return $null
}

function Invoke-Adb {
    param([string[]]$AdbArgs)
    if ($DryRun) {
        Write-Host "[DRY-RUN] adb $($AdbArgs -join ' ')" -ForegroundColor DarkGray
        return ""
    }
    $out = & $script:AdbPath @AdbArgs 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "adb command failed (exit $LASTEXITCODE): adb $($AdbArgs -join ' ')`n$out"
    }
    return ($out | Out-String).Trim()
}

function Get-DeviceTelemetry {
    if ($DryRun) {
        return [PSCustomObject]@{
            battery_temp_c = $null
            mem_available_mb = $null
            thermal_status = "dry-run"
        }
    }

    $batteryRaw = Invoke-Adb @("shell", "dumpsys battery")
    $batteryTempC = $null
    if ($batteryRaw -match "temperature:\s*(\d+)") {
        $batteryTempC = [math]::Round([double]$matches[1] / 10.0, 1)
    }

    $memRaw = Invoke-Adb @("shell", "grep MemAvailable /proc/meminfo")
    $memAvailMb = $null
    if ($memRaw -match "MemAvailable:\s*(\d+)\s*kB") {
        $memAvailMb = [math]::Round([double]$matches[1] / 1024.0, 1)
    }

    $thermalRaw = ""
    try {
        $thermalRaw = Invoke-Adb @("shell", "dumpsys thermalservice | grep -m1 'Thermal Status'")
    } catch {
        $thermalRaw = "unavailable"
    }

    return [PSCustomObject]@{
        battery_temp_c = $batteryTempC
        mem_available_mb = $memAvailMb
        thermal_status = if ($thermalRaw) { $thermalRaw.Trim() } else { "unavailable" }
    }
}

function Parse-BenchmarkMetrics {
    param(
        [string]$RawOutput,
        [string]$Backend
    )

    $meanMs = $null
    $p95Ms = $null
    $peakMemMb = $null

    if ($Backend -eq "litert") {
        # LiteRT/TFLite benchmark_model prints:
        #   Inference (avg): 24123.4  (microseconds)
        #   Overall peak memory footprint (MB) : init=... overall=...
        if ($RawOutput -match "Inference \(avg\):\s*([0-9.eE+-]+)") {
            $meanMs = [math]::Round([double]$matches[1] / 1000.0, 2)
        } elseif ($RawOutput -match "avg=([0-9.eE+-]+)") {
            $meanMs = [math]::Round([double]$matches[1] / 1000.0, 2)
        }
        if ($RawOutput -match "p95=([0-9.eE+-]+)") {
            $p95Ms = [math]::Round([double]$matches[1] / 1000.0, 2)
        }
        if ($RawOutput -match "overall=([0-9.eE+-]+)") {
            $peakMemMb = [math]::Round([double]$matches[1], 2)
        }
    } else {
        # onnxruntime_perf_test prints:
        #   Average inference time cost: 28.45 ms
        #   P95 latency: ... ms  (or 95th percentile ...)
        if ($RawOutput -match "Average inference time cost:\s*([0-9.eE+-]+)\s*ms") {
            $meanMs = [math]::Round([double]$matches[1], 2)
        } elseif ($RawOutput -match "Avg\s*:\s*([0-9.eE+-]+)\s*ms") {
            $meanMs = [math]::Round([double]$matches[1], 2)
        }
        if ($RawOutput -match "(?:P95|95th percentile)[^0-9]*([0-9.eE+-]+)\s*ms") {
            $p95Ms = [math]::Round([double]$matches[1], 2)
        }
        if ($RawOutput -match "Peak working set size:\s*([0-9.eE+-]+)\s*bytes") {
            $peakMemMb = [math]::Round([double]$matches[1] / (1024.0 * 1024.0), 2)
        }
    }

    $fps = $null
    $meetsTarget = $null
    if ($null -ne $meanMs -and $meanMs -gt 0) {
        $fps = [math]::Round(1000.0 / $meanMs, 1)
        $meetsTarget = ($meanMs -le $TargetLatencyMs)
    }

    return [PSCustomObject]@{
        mean_latency_ms = $meanMs
        p95_latency_ms = $p95Ms
        fps = $fps
        peak_mem_mb = $peakMemMb
        meets_30fps_target = $meetsTarget
    }
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "   LumaCam Google Pixel 7 On-Device Benchmark Profiler    " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Resolve runtime and model path
if ($Runtime -eq "auto") {
    if ($Model -ne "" -and $Model.ToLower().EndsWith(".tflite")) {
        $Runtime = "litert"
    } elseif ($Model -ne "" -and $Model.ToLower().EndsWith(".onnx")) {
        $Runtime = "onnx"
    } elseif (Test-Path "edge_opt/models/lumacam_int8.tflite") {
        $Runtime = "litert"
    } else {
        $Runtime = "onnx"
    }
}

if ($Model -eq "") {
    if ($Runtime -eq "litert") {
        $Model = "edge_opt/models/lumacam_int8.tflite"
    } else {
        $Model = "edge_opt/models/lumacam_generator_int8.onnx"
    }
}

if (-not (Test-Path $Model)) {
    throw "Model not found: $Model. Run edge_opt/quantize_int8.py (ONNX) or edge_opt/export_tflite.py on Linux/Colab (LiteRT)."
}

$modelItem = Get-Item $Model
$modelSizeMb = [math]::Round($modelItem.Length / 1MB, 2)
$remoteModelName = $modelItem.Name
$remoteModelPath = "$RemoteDir/$remoteModelName"

if ($Delegates.Count -eq 0) {
    if ($Runtime -eq "litert") {
        $Delegates = @("cpu", "gpu", "nnapi")
    } else {
        $Delegates = @("cpu", "nnapi")
    }
}

# 2. Resolve benchmark binary name / path
$binaryName = if ($Runtime -eq "litert") { "benchmark_model" } else { "onnxruntime_perf_test" }
if ($BenchmarkBinary -eq "") {
    $localTool = "edge_opt/tools/$binaryName"
    if (Test-Path $localTool) {
        $BenchmarkBinary = $localTool
    }
}
$remoteBinaryPath = "$RemoteDir/$binaryName"

Write-Host "Runtime:       $Runtime ($binaryName)" -ForegroundColor Yellow
Write-Host "Model:         $Model ($modelSizeMb MB)" -ForegroundColor Yellow
Write-Host "Delegates:     $($Delegates -join ', ')" -ForegroundColor Yellow
Write-Host "Iterations:    $Runs timed / $Warmup warmup / $Threads threads" -ForegroundColor Yellow
Write-Host "Target:        <= $TargetLatencyMs ms (30 FPS)" -ForegroundColor Yellow

# 3. Locate adb
$script:AdbPath = Resolve-AdbPath
if (-not $script:AdbPath) {
    if ($DryRun) {
        $script:AdbPath = "adb"
        Write-Warning "adb not found; continuing because -DryRun is set."
    } else {
        throw "adb not found in PATH or Android SDK platform-tools. Install Android SDK Platform-Tools first."
    }
}
Write-Host "ADB Path:      $script:AdbPath" -ForegroundColor Green

# 4. Check device connection and collect device info
if ($DryRun) {
    $deviceInfo = [PSCustomObject]@{
        model = "DRY_RUN_PIXEL_7"
        android_version = "dry-run"
        soc = "GS201 (Tensor G2 expected)"
        abi = "arm64-v8a"
    }
} else {
    Write-Host "`n[1/5] Checking connected Android device..." -ForegroundColor Green
    $devicesOut = & $script:AdbPath devices
    $online = $devicesOut | Select-String "\tdevice$"
    if (-not $online) {
        throw "No authorized Android device detected over USB. Enable USB debugging on Pixel 7 and accept the prompt."
    }
    $deviceInfo = [PSCustomObject]@{
        model = Invoke-Adb @("shell", "getprop ro.product.model")
        android_version = Invoke-Adb @("shell", "getprop ro.build.version.release")
        soc = Invoke-Adb @("shell", "getprop ro.soc.model")
        abi = Invoke-Adb @("shell", "getprop ro.product.cpu.abi")
    }
    Write-Host "Device:        $($deviceInfo.model) (Android $($deviceInfo.android_version), SoC: $($deviceInfo.soc), ABI: $($deviceInfo.abi))" -ForegroundColor Yellow
}

# 5. Stage model (and optional local benchmark binary)
Write-Host "`n[2/5] Staging model on device ($RemoteDir)..." -ForegroundColor Green
Invoke-Adb @("shell", "mkdir -p $RemoteDir") | Out-Null
Invoke-Adb @("push", $Model, $remoteModelPath) | Out-Null

if ($BenchmarkBinary -ne "" -and (Test-Path $BenchmarkBinary)) {
    Write-Host "Pushing local benchmark binary: $BenchmarkBinary -> $remoteBinaryPath" -ForegroundColor Green
    Invoke-Adb @("push", $BenchmarkBinary, $remoteBinaryPath) | Out-Null
    Invoke-Adb @("shell", "chmod +x $remoteBinaryPath") | Out-Null
} elseif (-not $DryRun) {
    $existsOut = Invoke-Adb @("shell", "test -x $remoteBinaryPath && echo FOUND || echo MISSING")
    if ($existsOut -notmatch "FOUND") {
        Write-Warning "Native benchmark binary not found at $remoteBinaryPath (or edge_opt/tools/$binaryName)."
        Write-Host "`nModel IS staged at $remoteModelPath ($modelSizeMb MB)." -ForegroundColor Green
        Write-Host "To execute real on-device profiling, push the arm64-v8a '$binaryName' binary first:" -ForegroundColor Yellow
        if ($Runtime -eq "litert") {
            Write-Host "  Download LiteRT/TFLite Android arm64 benchmark_model to edge_opt/tools/benchmark_model"
        } else {
            Write-Host "  Build or download ONNX Runtime arm64 onnxruntime_perf_test to edge_opt/tools/onnxruntime_perf_test"
        }
        Write-Host "  See docs/pixel7_benchmarking.md for exact setup commands." -ForegroundColor Yellow
        exit 2
    }
}

# 6. Execute benchmarks across requested delegates
Write-Host "`n[3/5] Running on-device benchmarks..." -ForegroundColor Green
$results = @()

foreach ($delegate in $Delegates) {
    Write-Host "`n--- Delegate: $($delegate.ToUpper()) ---" -ForegroundColor Cyan
    $preTelemetry = Get-DeviceTelemetry

    if ($Runtime -eq "litert") {
        $delegateFlags = "--use_gpu=false --use_nnapi=false"
        if ($delegate -eq "gpu") {
            $delegateFlags = "--use_gpu=true --use_nnapi=false"
        } elseif ($delegate -eq "nnapi") {
            $delegateFlags = "--use_gpu=false --use_nnapi=true"
        }
        $cmd = "$remoteBinaryPath --graph=$remoteModelPath --num_threads=$Threads --num_runs=$Runs --warmup_runs=$Warmup --enable_op_profiling=false $delegateFlags"
    } else {
        # ONNX Runtime perf_test expects -I (input shape/file) or auto-generated random inputs
        $epFlag = if ($delegate -eq "nnapi") { "-e nnapi" } elseif ($delegate -eq "gpu") { "-e nnapi" } else { "-e cpu" }
        $cmd = "$remoteBinaryPath -m times -r $Runs -x $Threads $epFlag -f 0 $remoteModelPath /dev/null"
    }

    $rawOut = Invoke-Adb @("shell", $cmd)
    $postTelemetry = Get-DeviceTelemetry
    $parsed = Parse-BenchmarkMetrics -RawOutput $rawOut -Backend $Runtime

    if (-not $DryRun -and $null -eq $parsed.mean_latency_ms) {
        Write-Warning "Could not parse mean latency from $binaryName output for delegate '$delegate'. Raw output:"
        Write-Host $rawOut -ForegroundColor DarkGray
    }

    $tempDelta = $null
    if ($null -ne $preTelemetry.battery_temp_c -and $null -ne $postTelemetry.battery_temp_c) {
        $tempDelta = [math]::Round($postTelemetry.battery_temp_c - $preTelemetry.battery_temp_c, 1)
    }

    $entry = [PSCustomObject]@{
        delegate = $delegate
        mean_latency_ms = $parsed.mean_latency_ms
        p95_latency_ms = $parsed.p95_latency_ms
        fps = $parsed.fps
        peak_mem_mb = $parsed.peak_mem_mb
        meets_30fps_target = $parsed.meets_30fps_target
        battery_temp_before_c = $preTelemetry.battery_temp_c
        battery_temp_after_c = $postTelemetry.battery_temp_c
        battery_temp_delta_c = $tempDelta
        mem_available_before_mb = $preTelemetry.mem_available_mb
        mem_available_after_mb = $postTelemetry.mem_available_mb
        thermal_status_after = $postTelemetry.thermal_status
    }
    $results += $entry

    if ($DryRun) {
        Write-Host "  [DRY-RUN] Command planned: $cmd" -ForegroundColor DarkGray
    } else {
        $targetStr = if ($entry.meets_30fps_target) { "PASS" } else { "MISS" }
        Write-Host "  Mean: $($entry.mean_latency_ms) ms | P95: $($entry.p95_latency_ms) ms | FPS: $($entry.fps) | Peak Mem: $($entry.peak_mem_mb) MB | Temp Delta: $($entry.battery_temp_delta_c) C [$targetStr]" -ForegroundColor White
    }
}

if ($DryRun) {
    Write-Host "`n[DRY-RUN] Complete. No device modified and no report files written." -ForegroundColor Green
    exit 0
}

# 7. Write JSON + Markdown reports
Write-Host "`n[4/5] Writing reports..." -ForegroundColor Green
$jsonDir = Split-Path -Parent $OutputJson
if ($jsonDir -and -not (Test-Path $jsonDir)) { New-Item -ItemType Directory -Path $jsonDir -Force | Out-Null }
$mdDir = Split-Path -Parent $OutputMarkdown
if ($mdDir -and -not (Test-Path $mdDir)) { New-Item -ItemType Directory -Path $mdDir -Force | Out-Null }

$reportObj = [PSCustomObject]@{
    timestamp = (Get-Date).ToUniversalTime().ToString("o")
    runtime = $Runtime
    model_file = $remoteModelName
    model_size_mb = $modelSizeMb
    runs = $Runs
    warmup = $Warmup
    threads = $Threads
    target_latency_ms = $TargetLatencyMs
    device = $deviceInfo
    benchmarks = $results
}
$reportObj | ConvertTo-Json -Depth 5 | Set-Content -Path $OutputJson -Encoding UTF8

$mdLines = @(
    "# LumaCam Pixel 7 On-Device Benchmark Report",
    "",
    "- **Timestamp (UTC):** $($reportObj.timestamp)",
    "- **Device:** $($deviceInfo.model) (Android $($deviceInfo.android_version), SoC: ``$($deviceInfo.soc)``, ABI: ``$($deviceInfo.abi)``)",
    "- **Runtime:** ``$Runtime`` (``$binaryName``)",
    "- **Model:** ``$remoteModelName`` ($modelSizeMb MB)",
    "- **Protocol:** $Warmup warmup, $Runs timed runs, $Threads threads (Target: <= $TargetLatencyMs ms / 30 FPS)",
    "",
    "| Delegate | Mean (ms) | P95 (ms) | FPS | Peak RAM (MB) | Temp Delta (C) | 30 FPS Target |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
)
foreach ($r in $results) {
    $meanS = if ($null -ne $r.mean_latency_ms) { "$($r.mean_latency_ms)" } else { "n/a" }
    $p95S = if ($null -ne $r.p95_latency_ms) { "$($r.p95_latency_ms)" } else { "n/a" }
    $fpsS = if ($null -ne $r.fps) { "$($r.fps)" } else { "n/a" }
    $memS = if ($null -ne $r.peak_mem_mb) { "$($r.peak_mem_mb)" } else { "n/a" }
    $tempS = if ($null -ne $r.battery_temp_delta_c) { "$($r.battery_temp_delta_c)" } else { "n/a" }
    $statusS = if ($r.meets_30fps_target -eq $true) { "PASS" } elseif ($r.meets_30fps_target -eq $false) { "MISS" } else { "n/a" }
    $mdLines += "| ``$($r.delegate)`` | $meanS | $p95S | $fpsS | $memS | $tempS | $statusS |"
}
$mdLines | Set-Content -Path $OutputMarkdown -Encoding UTF8

Write-Host "[5/5] Done! Reports saved:" -ForegroundColor Green
Write-Host "  JSON:     $OutputJson" -ForegroundColor Yellow
Write-Host "  Markdown: $OutputMarkdown" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Cyan
