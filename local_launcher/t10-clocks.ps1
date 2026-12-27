param(
    [Parameter(Mandatory = $true)][int]$OwnerId,
    [long]$OwnerStartTime,
    [switch]$Inspect,
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'
$system = [Environment]::SystemDirectory
$smi = [IO.Path]::Combine($system, 'nvidia-smi.exe')
$env:PSModulePath = [IO.Path]::Combine($PSHOME, 'Modules')
try {
    $owner = [Diagnostics.Process]::GetProcessById($OwnerId)
    $null = $owner.Handle
    if ($OwnerStartTime -and $owner.StartTime.ToFileTimeUtc() -ne $OwnerStartTime) { exit 0 }
} catch { exit 0 }

function Has-Lease([string]$name) {
    try {
        $lease = [IO.MemoryMappedFiles.MemoryMappedFile]::OpenExisting(
            $name, [IO.MemoryMappedFiles.MemoryMappedFileRights]::Read)
        $lease.Dispose()
        return $true
    } catch [IO.FileNotFoundException] { return $false }
}

function Read-Cards {
    $rows = & $smi --query-gpu=index,uuid,name,pci.bus_id,clocks.max.sm --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read GPU inventory.' }
    $cards = @{}
    foreach ($row in $rows) {
        $f = $row -split ',\s*'
        if ($f.Count -ne 5 -or $f[2] -ne 'Tesla T10') { continue }
        if ($f[1] -notmatch '^GPU-[a-f0-9-]{36}$' -or $f[0] -notmatch '^\d+$' -or
            $f[3] -notmatch '([a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7])$') { continue }
        $bus = $Matches[1].ToLowerInvariant()
        if ($f[4] -notmatch '^[1-9]\d*$') { continue }
        $cards[$f[1]] = @{ Index = $f[0]; Bus = $bus; Max = [int]$f[4] }
    }
    return $cards
}

function Read-Claims($cards) {
    if (!(Has-Lease 'Local\LlamaDesk.T10.ActiveModels')) { return @{} }
    $users = @(& $smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read GPU process list.' }
    $claims = @{}
    $parents = @{}
    $query = [System.Management.ManagementObjectSearcher]::new(
        'SELECT ProcessId,ParentProcessId,CreationDate FROM Win32_Process')
    try {
        $result = $query.Get()
        try {
            foreach ($row in $result) {
                $parents[[int]$row.ProcessId] = @([int]$row.ParentProcessId, [string]$row.CreationDate)
                $row.Dispose()
            }
        } finally { $result.Dispose() }
    } finally { $query.Dispose() }
    foreach ($user in $users) {
        $f = $user -split ',\s*', 3
        if ($f.Count -ne 3 -or !$cards.ContainsKey($f[0]) -or $f[1] -notmatch '^\d+$') { continue }
        $card = $cards[$f[0]]
        $id = [int]$f[1]
        $image = [IO.Path]::GetFileName($f[2])
        $isStrata = $image -match '^strata(?:-[\w.-]+)?\.exe$'
        $seen = @{}
        while ($parents.ContainsKey($id) -and !$seen.ContainsKey($id)) {
            $seen[$id] = $true
            $prefix = "Local\LlamaDesk.T10.Model.$id."
            if ((Has-Lease ($prefix + 'pci-' + $card.Bus)) -or
                ($isStrata -and (Has-Lease ($prefix + 'strata-pci-' + $card.Bus))) -or
                ($isStrata -and (Has-Lease ($prefix + 'index-' + $card.Index))) -or
                ($image -eq 'strata-vision.exe' -and (Has-Lease ($prefix + 'vision-' + $card.Index))) -or
                ($isStrata -and (Has-Lease ($prefix + 'strata')))) {
                $claims[$f[0]] = $true
                break
            }
            $parent, $born = $parents[$id]
            if (!$parents.ContainsKey($parent) -or $parents[$parent][1] -gt $born) { break }
            $id = $parent
        }
    }
    return $claims
}

function Reset-Clock([string]$uuid) {
    for ($i = 0; $i -lt 3; $i++) {
        $null = & $smi -i $uuid -rgc
        if ($LASTEXITCODE -eq 0) { return }
        [Threading.Thread]::Sleep(250)
    }
    throw "Could not restore automatic clocks for $uuid."
}

function Sync-Clocks($cards, $claims, $locked) {
    foreach ($uuid in @($locked.Keys)) {
        if (!$claims.ContainsKey($uuid)) {
            Reset-Clock $uuid
            $locked.Remove($uuid)
        }
    }
    foreach ($uuid in $claims.Keys) {
        if ($locked.ContainsKey($uuid)) { continue }
        $mhz = $cards[$uuid].Max
        $null = & $smi -i $uuid -lgc "$mhz,$mhz"
        if ($LASTEXITCODE -ne 0) { throw "Driver rejected $mhz MHz for $uuid." }
        $locked[$uuid] = $true
    }
}

if ($MyInvocation.InvocationName -eq '.') { return }
$cards = Read-Cards
if (!$cards.Count) { exit 0 }
if ($Inspect) {
    (Read-Claims $cards).Keys
    return
}
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$role = if ($Apply) { 'Driver' } else { 'Observer' }
$mutex = [Threading.Mutex]::new($false, "Local\LlamaDesk.T10.$role.$sid")
$held = $false
$locked = @{}
$failed = 0
try {
    do {
        try { $held = $mutex.WaitOne(1000) } catch [Threading.AbandonedMutexException] { $held = $true }
    } until ($held -or $owner.HasExited)
    if (!$held) { return }
    if ($Apply) {
        $driverPresent = [IO.MemoryMappedFiles.MemoryMappedFile]::CreateNew('Local\LlamaDesk.T10.DriverActive', 1)
    }
    while ($true) {
        if (!$Apply -and $owner.HasExited) { break }
        if (!$Apply -and (Has-Lease 'Local\LlamaDesk.T10.DriverActive')) {
            [Threading.Thread]::Sleep(1000)
            continue
        }
        try {
            $claims = Read-Claims $cards
            $failed = 0
        } catch {
            $failed++
            if ($failed -ge 5 -or $owner.HasExited) { throw }
            [Threading.Thread]::Sleep(1000)
            continue
        }
        if ($Apply) {
            Sync-Clocks $cards $claims $locked
        } elseif ($claims.Count) {
            # Only the driver helper is elevated. Its inputs are the driver inventory and model leases.
            $start = [Diagnostics.ProcessStartInfo]::new()
            $start.FileName = [IO.Path]::Combine($system, 'WindowsPowerShell\v1.0\powershell.exe')
            $start.Arguments = '-NoProfile -NonInteractive -File "' + $PSCommandPath + '" -OwnerId ' + $OwnerId + ' -OwnerStartTime ' + $owner.StartTime.ToFileTimeUtc() + ' -Apply'
            $start.WorkingDirectory = $system
            $start.UseShellExecute = $true
            $start.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
            $start.Verb = 'runas'
            Write-Output 'Requesting Windows permission to set and restore T10 core clocks.'
            try {
                $child = [Diagnostics.Process]::Start($start)
            } catch {
                $failure = $_.Exception.GetBaseException()
                if ($failure -is [ComponentModel.Win32Exception] -and $failure.NativeErrorCode -eq 1223) {
                    Write-Output 'UAC cancelled. Automatic clocks remain in use. Restart Llama Desk to request permission again.'
                    exit 3
                }
                throw
            }
            try {
                $child.WaitForExit()
                if ($child.ExitCode -ne 0) { throw "Driver helper exited with code $($child.ExitCode)." }
            } finally { $child.Dispose() }
        }
        if ($owner.HasExited -and !$claims.Count -and !(Has-Lease 'Local\LlamaDesk.T10.Launchers')) { break }
        [Threading.Thread]::Sleep(1000)
    }
} finally {
    try {
        $resetErrors = @()
        foreach ($uuid in @($locked.Keys)) {
            try { Reset-Clock $uuid } catch { $resetErrors += $_.Exception.Message }
        }
        if ($resetErrors.Count) { throw ($resetErrors -join ', ') }
    } finally {
        if ($driverPresent) { $driverPresent.Dispose() }
        if ($held) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
        $owner.Dispose()
    }
}
