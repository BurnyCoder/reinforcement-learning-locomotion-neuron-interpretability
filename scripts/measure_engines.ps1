# Record one long interval using the same dedicated Ollama process as measure_reader.ps1.
# Use the two raw readings of each Timer100Ns counter. Slow updates can distort short maxima.
# https://learn.microsoft.com/en-us/windows/win32/wmisdk/timer-algorithm-counter-types
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [int] $RunnerId,
    [Parameter(Mandatory)] [hashtable] $Workers,
    [ValidateRange(10,300)] [int] $Seconds = 60,
    [ValidateSet('ant-sb3','car-ars','car-ppo','pointmass','swimmer','hopper','walker')]
    [string] $Controller = 'ant-sb3'
)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '..\results\ant-sb3\timers'
if ($Controller -ne 'ant-sb3') { $root = Join-Path $PSScriptRoot "..\results\transfer\$Controller\timers" }
$capacity = @(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
if ($capacity.Length -ne 1) {throw 'Expected one NVIDIA GPU'}
$ram = [int64](& (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe') -c "import psutil;print(psutil.virtual_memory().total)")
$start = [datetime]::UtcNow
$initial = @{}
$birth = @{}
foreach ($key in $Workers.Keys) {
    $running = @(Get-Process -Id $Workers[$key] | Sort-Object -Property Id)
    $birth[$key] = ($running | ForEach-Object { $_.StartTime.Ticks }) -join ','
    $initial[$key] = $running | Measure-Object -Property CPU -Sum
}
$clock = [Diagnostics.Stopwatch]::StartNew()
$paths = @(
    "\GPU Engine(pid_$($RunnerId)_*)\Utilization Percentage",
    "\GPU Process Memory(pid_$($RunnerId)_*)\Dedicated Usage"
)
$raw = @(Get-Counter -Counter $paths -MaxSamples ($Seconds + 1))
$elapsed = $clock.Elapsed.TotalSeconds
if ($raw.Count -ne ($Seconds + 1)) {throw 'Expected all requested samples'}
$usage = @{}
foreach ($key in $Workers.Keys) {
    $group = @(Get-Process -Id $Workers[$key] | Sort-Object -Property Id)
    if ($birth[$key] -ne (($group | ForEach-Object { $_.StartTime.Ticks }) -join ',')) {
        throw 'A process was replaced during measurement'
    }
    $usage[$key] = @{
        cpu_seconds = ($group | Measure-Object -Property CPU -Sum).Sum - $initial[$key].Sum
        resident_bytes = ($group | Measure-Object -Property WorkingSet64 -Sum).Sum
    }
}
$dedicated = @(
    foreach ($sample in $raw) {
        $memory = @($sample.CounterSamples | Where-Object { $_.Path -like '*\dedicated usage' })
        if ($memory.Count -ne 1 -or $memory[0].Status -ne 0) {throw 'Missing GPU allocation'}
        $memory[0].CookedValue
    }
)
$first = @($raw[0].CounterSamples | Where-Object { $_.Path -like '*\utilization percentage' })
$last = @($raw[-1].CounterSamples | Where-Object { $_.Path -like '*\utilization percentage' })
$engines = @(
    foreach ($a in $first) {
        $matchesByName = @($last | Where-Object { $_.InstanceName -eq $a.InstanceName })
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
if ($engines.Count -lt 1 -or $engines.Count -ne $last.Count) {throw 'GPU timer count changed'}
$record = [ordered]@{
    start = $start.ToString('o')
    elapsed = $elapsed
    logical = [Environment]::ProcessorCount
    capacity = $ram
    video_capacity = [int64]$capacity[0] * 1MB
    dedicated = $dedicated
    work = $usage
    engines = $engines
}
$directory = New-Item -ItemType Directory -Force -Path $root
$file = Join-Path $directory.FullName ($start.ToString('yyyyMMddTHHmmssZ') + '.json')
$record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $file -Encoding utf8NoBOM
Write-Output $file
