# Record one long interval using the same dedicated Ollama process as measure_reader.ps1.
# Use the two raw readings of each Timer100Ns counter. Slow updates can distort short maxima.
# https://learn.microsoft.com/en-us/windows/win32/wmisdk/timer-algorithm-counter-types
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [int] $RunnerId,
    [Parameter(Mandatory)] [hashtable] $Workers,
    [ValidateRange(10,300)] [int] $Seconds = 60
)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '..\results\ant-sb3\timers'
$ram = [int64](& (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe') -c "import psutil;print(psutil.virtual_memory().total)")
$start = [datetime]::UtcNow
$initial = @{}
foreach ($key in $Workers.Keys) {
    $initial[$key] = @(Get-Process -Id $Workers[$key]) | Measure-Object -Property CPU -Sum
}
$clock = [Diagnostics.Stopwatch]::StartNew()
$raw = @(Get-Counter "\GPU Engine(pid_$($RunnerId)_*)\Utilization Percentage" -MaxSamples ($Seconds + 1))
$elapsed = $clock.Elapsed.TotalSeconds
if ($raw.Count -ne ($Seconds + 1)) {throw 'Expected all requested samples'}
$usage = @{}
foreach ($key in $Workers.Keys) {
    $group = @(Get-Process -Id $Workers[$key])
    $usage[$key] = @{
        cpu_seconds = ($group | Measure-Object -Property CPU -Sum).Sum - $initial[$key].Sum
        resident_bytes = ($group | Measure-Object -Property WorkingSet64 -Sum).Sum
    }
}
$engines = @(
    foreach ($a in $raw[0].CounterSamples) {
        $matchesByName = @($raw[-1].CounterSamples | Where-Object { $_.InstanceName -eq $a.InstanceName })
        if ($matchesByName.Count -ne 1) {throw 'GPU engine membership changed'}
        $b = $matchesByName[0]
        if ($a.Status -ne 0 -or $b.Status -ne 0 -or $a.CounterType.ToString() -ne 'Timer100Ns' -or
            $a.CounterType -ne $b.CounterType) {throw 'Unsupported counter'}
        [ordered]@{
            name = ($a.InstanceName -split '_phys_')[-1]
            start = $a.RawValue
            end = $b.RawValue
            ticks = $b.SecondValue - $a.SecondValue
        }
    }
)
if ($engines.Count -ne $raw[-1].CounterSamples.Count) {throw 'New GPU timer appeared'}
$record = [ordered]@{
    start = $start.ToString('o')
    elapsed = $elapsed
    logical = [Environment]::ProcessorCount
    capacity = $ram
    work = $usage
    engines = $engines
}
$directory = New-Item -ItemType Directory -Force -Path $root
$file = Join-Path $directory.FullName ($start.ToString('yyyyMMddTHHmmssZ') + '.json')
$record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $file -Encoding utf8NoBOM
Write-Output $file
