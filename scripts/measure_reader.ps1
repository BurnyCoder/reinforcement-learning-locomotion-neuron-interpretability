# Record one local language-model interval under Windows without exposing process IDs.
# The same sampler can target either Qwen or Gemma. Keep system-wide sampling separate.
# https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.diagnostics/get-counter
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [int] $WorkerId,
    [Parameter(Mandatory)] [int] $ServiceId,
    [Parameter(Mandatory)] [int] $RunnerId,
    [Parameter(Mandatory)] [ValidateSet('write','calibrate','judge')] [string] $Phase,
    [ValidateRange(5, 120)] [int] $Samples = 24
)

$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '..\results\ant-sb3'
$ids = @($WorkerId, $ServiceId, $RunnerId)
$logical = [Environment]::ProcessorCount
$ram = [int64](& (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe') -c "import psutil;print(psutil.virtual_memory().total)")
$capacity = @(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
if ($capacity.Length -ne 1 -or $ram -le 0) { throw 'Expected one NVIDIA GPU and a known RAM capacity' }
$video = [int64]$capacity[0] * 1MB
$counter = @(
    "\GPU Engine(pid_$($RunnerId)_*)\Utilization Percentage",
    "\GPU Process Memory(pid_$($RunnerId)_*)\Dedicated Usage"
)

function Read-StudyLoad {
    # CPU seconds are cumulative. WorkingSet64 includes resident shared pages.
    # https://learn.microsoft.com/en-us/dotnet/api/system.diagnostics.process.workingset64
    $processes = @(Get-Process -Id $ids)
    if ($processes.Count -ne 3) { throw 'The worker, service and runner must all be active' }
    [pscustomobject]@{
        seconds = ($processes | Measure-Object -Property CPU -Sum).Sum
        resident = ($processes | Measure-Object -Property WorkingSet64 -Sum).Sum
        identities = ($processes | Sort-Object -Property Id | ForEach-Object { $_.StartTime.Ticks }) -join ','
    }
}

# As in Windows Task Manager, use the busiest engine rather than adding percentages.
# https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/
$start = [DateTime]::UtcNow
$initial = Read-StudyLoad
$meter = [Diagnostics.Stopwatch]::StartNew()
$rows = @(Get-Counter -Counter $counter -SampleInterval 1 -MaxSamples $Samples | ForEach-Object {
    $values = $_.CounterSamples
    $engines = @($values | Where-Object { $_.Path -like '*\utilization percentage' })
    $dedicated = @($values | Where-Object { $_.Path -like '*\dedicated usage' })
    if ($dedicated.Count -ne 1 -or $engines.Count -lt 1) { throw 'Runner has ambiguous GPU counters' }
    $now = Read-StudyLoad
    if ($initial.identities -ne $now.identities) { throw 'Process changed during measurement' }
    [pscustomobject]@{
        time = $_.Timestamp.ToUniversalTime().ToString('o')
        active = ($engines | Measure-Object -Property CookedValue -Maximum).Maximum
        dedicated = $dedicated[0].CookedValue
        resident = $now.resident
        cpu_seconds = $now.seconds - $initial.seconds
    }
})
$elapsed = $meter.Elapsed.TotalSeconds
if ($rows.Count -ne $Samples) { throw 'Incomplete sampling window' }
$report = [ordered]@{
    phase = $Phase
    start = $start.ToString('o')
    elapsed = $elapsed
    logical_processors = $logical
    ram_capacity = $ram
    video_capacity = $video
    samples = $rows
}
$directory = New-Item -ItemType Directory -Force -Path (Join-Path $root 'usage')
$file = Join-Path $directory.FullName ($Phase + '-' + $start.ToString('yyyyMMddTHHmmssZ') + '.json')
$report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $file -Encoding utf8NoBOM
Write-Output $file
