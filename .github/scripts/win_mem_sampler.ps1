# Memory sampler for Windows CI builds (DRAFT, experiment only).
#
# Every $IntervalSec seconds it records
#   * system commit charge / commit limit / commit peak (psapi!GetPerformanceInfo) and available physical memory;
#     "compiler is out of heap space" (C1060) is a commit exhaustion, so commit is the number that matters;
#   * per-process private bytes (= commit charge), working set and thread count of the build tools;
# and when a build tool process exits it records its peak memory, peak thread count, CPU seconds and the source
# file / output it was working on (taken once from the command line when the process is first seen).
#
# Output (in -OutDir):
#   limits.txt     job object memory limits, pagefile usage and OS memory totals at start and at stop
#   samples.csv    one row per tick, flushed immediately (survives a killed job)
#   processes.csv  one row per finished (or still running at stop) tool process with its peak memory
# Stop: create the file <OutDir>\stop; the sampler flushes the still-running processes and exits.
#
# Compatible with Windows PowerShell 5.1 and PowerShell 7.
param(
    [Parameter(Mandatory = $true)][string]$OutDir,
    [double]$IntervalSec = 1.0,
    [string[]]$ProcessNames = @('cl', 'link', 'lib', 'mspdbsrv', 'cmake', 'ninja', 'MSBuild', 'rc', 'mt', 'python')
)

$ErrorActionPreference = 'Continue'
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$stopFile = Join-Path $OutDir 'stop'
$samplesPath = Join-Path $OutDir 'samples.csv'
$procsPath = Join-Path $OutDir 'processes.csv'

$perfInfoAvailable = $false
try {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class OvPerfInfo {
    [StructLayout(LayoutKind.Sequential)]
    public struct PERFORMANCE_INFORMATION {
        public uint cb;
        public UIntPtr CommitTotal, CommitLimit, CommitPeak, PhysicalTotal, PhysicalAvailable,
                       SystemCache, KernelTotal, KernelPaged, KernelNonpaged, PageSize;
        public uint HandleCount, ProcessCount, ThreadCount;
    }
    [DllImport("psapi.dll", SetLastError = true)]
    static extern bool GetPerformanceInfo(out PERFORMANCE_INFORMATION pi, uint size);

    // returns pages-based values converted to bytes: commit, limit, peak, physTotal, physAvailable
    public static double[] Get() {
        PERFORMANCE_INFORMATION pi;
        if (!GetPerformanceInfo(out pi, (uint)Marshal.SizeOf(typeof(PERFORMANCE_INFORMATION))))
            return null;
        double page = (double)pi.PageSize.ToUInt64();
        return new double[] {
            pi.CommitTotal.ToUInt64() * page, pi.CommitLimit.ToUInt64() * page, pi.CommitPeak.ToUInt64() * page,
            pi.PhysicalTotal.ToUInt64() * page, pi.PhysicalAvailable.ToUInt64() * page };
    }
}
'@
    $perfInfoAvailable = $true
} catch {
    Write-Warning "GetPerformanceInfo is not available, system columns will be 0: $_"
}

$GB = 1GB
$MB = 1MB

# Memory limits of the job object the sampler runs in (a process-isolated container runs in one) and pagefile usage.
# Written to limits.txt at start and at stop: a job memory limit fails allocations (C1060 / LNK1102) without killing
# anything, no matter how big the pagefile is; PeakJobMemoryUsed is the job's peak commit.
$limitsPath = Join-Path $OutDir 'limits.txt'
try {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class OvJobInfo {
    [StructLayout(LayoutKind.Sequential)]
    struct BASIC { public long PerProcessUserTimeLimit, PerJobUserTimeLimit; public uint LimitFlags;
                   public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize; public uint ActiveProcessLimit;
                   public UIntPtr Affinity; public uint PriorityClass, SchedulingClass; }
    [StructLayout(LayoutKind.Sequential)]
    struct IO { public ulong a, b, c, d, e, f; }
    [StructLayout(LayoutKind.Sequential)]
    struct EXTENDED { public BASIC Basic; public IO Io; public UIntPtr ProcessMemoryLimit, JobMemoryLimit,
                      PeakProcessMemoryUsed, PeakJobMemoryUsed; }
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool QueryInformationJobObject(IntPtr job, int cls, out EXTENDED info, uint size, IntPtr ret);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool IsProcessInJob(IntPtr process, IntPtr job, out bool result);
    [DllImport("kernel32.dll")]
    static extern IntPtr GetCurrentProcess();

    public static string Describe() {
        bool inJob;
        if (!IsProcessInJob(GetCurrentProcess(), IntPtr.Zero, out inJob)) return "IsProcessInJob failed: " + Marshal.GetLastWin32Error();
        if (!inJob) return "in_job=False";
        EXTENDED e;
        // 9 = JobObjectExtendedLimitInformation; a NULL handle means the (innermost) job of the calling process
        if (!QueryInformationJobObject(IntPtr.Zero, 9, out e, (uint)Marshal.SizeOf(typeof(EXTENDED)), IntPtr.Zero))
            return "in_job=True, QueryInformationJobObject failed: " + Marshal.GetLastWin32Error();
        double gb = 1024.0 * 1024 * 1024;
        uint f = e.Basic.LimitFlags;
        return string.Format(System.Globalization.CultureInfo.InvariantCulture,
            "in_job=True limit_flags=0x{0:X} job_memory_limit={1} job_memory_limit_gb={2:F2} process_memory_limit={3} process_memory_limit_gb={4:F2} working_set_limit={5} max_working_set_gb={6:F2} peak_job_memory_used_gb={7:F2} peak_process_memory_used_gb={8:F2}",
            f, (f & 0x200) != 0, e.JobMemoryLimit.ToUInt64() / gb, (f & 0x100) != 0, e.ProcessMemoryLimit.ToUInt64() / gb,
            (f & 0x1) != 0, e.Basic.MaximumWorkingSetSize.ToUInt64() / gb,
            e.PeakJobMemoryUsed.ToUInt64() / gb, e.PeakProcessMemoryUsed.ToUInt64() / gb);
    }
}
'@
} catch {
    Write-Warning "Job object query is not available: $_"
}

function Write-Limits([string]$when) {
    # (explicit try blocks: assigning a try statement is not supported by Windows PowerShell 5.1)
    $job = ''; $pf = ''; $os = ''
    try { $job = [OvJobInfo]::Describe() } catch { $job = "job query failed: $_" }
    try {
        $pf = (@(Get-CimInstance Win32_PageFileUsage -ErrorAction Stop) | ForEach-Object {
            '{0}: allocated={1} MB current={2} MB peak={3} MB' -f $_.Name, $_.AllocatedBaseSize, $_.CurrentUsage, $_.PeakUsage
        }) -join '; '
    } catch { $pf = "pagefile query failed: $_" }
    try {
        $o = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
        # Win32_OperatingSystem reports KB
        $os = 'os: total_visible={0:F2} GB free_physical={1:F2} GB total_virtual={2:F2} GB free_virtual={3:F2} GB' -f ($o.TotalVisibleMemorySize / 1MB),
            ($o.FreePhysicalMemory / 1MB), ($o.TotalVirtualMemorySize / 1MB), ($o.FreeVirtualMemory / 1MB)
    } catch { $os = "os query failed: $_" }
    Add-Content -Path $limitsPath -Value ("[{0}] {1}`n  job: {2}`n  pagefile: {3}`n  {4}" -f $when, [DateTime]::UtcNow.ToString('o'), $job, $pf, $os)
}

function Get-SysMem {
    if ($perfInfoAvailable) {
        try {
            $v = [OvPerfInfo]::Get()
            if ($v) { return $v }
        } catch {
            Write-Warning "GetPerformanceInfo failed, system columns will be 0: $_"
            $script:perfInfoAvailable = $false
        }
    }
    return @(0, 0, 0, 0, 0)
}

# pid -> @{ Name; Source; First; Last; PeakPrivate; PeakWs }
$tracked = @{}

function Get-Source([int]$procId, [string]$name) {
    try {
        $cl = (Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -Property CommandLine -ErrorAction Stop).CommandLine
    } catch { return '' }
    if (-not $cl) { return '' }
    if ($name -eq 'cl') {
        if ($cl -match '\s-c\s+("?[^"\s]+"?)') { return $Matches[1] }
        if ($cl -match '/Fo("?[^"\s]+"?)') { return $Matches[1] }
    } elseif ($name -eq 'link' -or $name -eq 'lib') {
        if ($cl -match '/out:("?[^"\s]+"?)') { return $Matches[1] }
    }
    if ($cl.Length -gt 200) { return $cl.Substring(0, 200) }
    return $cl
}

function Write-ProcessRow($procId, $info, [double]$now) {
    # peak_threads: most threads the process had at any sample; cpu_sec: processor time (user+kernel) at the last sample,
    # so cpu_sec / seen_for_sec is the average number of cores the process kept busy (a long-running link.exe with many
    # threads but cpu_sec ~ seen_for_sec is not actually running in parallel)
    $line = '{0},{1},{2:F0},{3:F0},{4:F1},{5:F1},"{6}",{7},{8:F1}' -f $procId, $info.Name, $info.First, ($info.Last - $info.First),
        ($info.PeakPrivate / $MB), ($info.PeakWs / $MB), ($info.Source -replace '"', "'"), $info.PeakThreads, $info.Cpu
    Add-Content -Path $procsPath -Value $line
}

Set-Content -Path $samplesPath -Value 'time_utc,t_sec,commit_gb,commit_limit_gb,commit_peak_gb,phys_avail_gb,phys_total_gb,cl_n,cl_private_gb,link_n,link_private_gb,mspdbsrv_n,mspdbsrv_private_gb,tools_private_gb,top_processes,cl_threads,link_threads,tools_threads'
Set-Content -Path $procsPath -Value 'pid,name,first_seen_t_sec,seen_for_sec,peak_private_mb,peak_working_set_mb,source,peak_threads,cpu_sec'

Write-Limits 'start'
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$writer = New-Object System.IO.StreamWriter($samplesPath, $true)
$writer.AutoFlush = $true
try {
    while (-not (Test-Path $stopFile)) {
        $t0 = $sw.Elapsed.TotalSeconds
        $sys = Get-SysMem
        $procs = @(Get-Process -Name $ProcessNames -ErrorAction SilentlyContinue)
        $seen = @{}
        foreach ($p in $procs) {
            $procId = $p.Id
            $seen[$procId] = $true
            try { $priv = [double]$p.PrivateMemorySize64; $ws = [double]$p.WorkingSet64 } catch { continue }
            # thread count comes from the same snapshot as the memory counters; processor time needs a handle and can fail
            $thr = 0
            try { $thr = [int]$p.Threads.Count } catch { }
            $cpu = $null
            try { $cpu = [double]$p.TotalProcessorTime.TotalSeconds } catch { }
            if (-not $tracked.ContainsKey($procId)) {
                $tracked[$procId] = @{
                    Name = $p.ProcessName; Source = (Get-Source $procId $p.ProcessName)
                    First = $t0; Last = $t0; PeakPrivate = 0.0; PeakWs = 0.0; PeakThreads = 0; Cpu = 0.0
                }
            }
            $info = $tracked[$procId]
            $info.Last = $t0
            if ($priv -gt $info.PeakPrivate) { $info.PeakPrivate = $priv }
            if ($ws -gt $info.PeakWs) { $info.PeakWs = $ws }
            if ($thr -gt $info.PeakThreads) { $info.PeakThreads = $thr }
            if ($null -ne $cpu) { $info.Cpu = $cpu }
            $info.Cur = $priv
            $info.CurThreads = $thr
        }
        # finished processes -> processes.csv
        foreach ($procId in @($tracked.Keys)) {
            if (-not $seen.ContainsKey($procId)) {
                Write-ProcessRow $procId $tracked[$procId] $t0
                $tracked.Remove($procId)
            }
        }
        # aggregates
        $agg = @{}
        foreach ($n in 'cl', 'link', 'mspdbsrv') { $agg[$n] = @{ N = 0; Sum = 0.0; Thr = 0 } }
        $toolsSum = 0.0
        $toolsThr = 0
        $rows = @()
        foreach ($procId in $tracked.Keys) {
            $i = $tracked[$procId]
            if (-not $i.ContainsKey('Cur')) { continue }
            $toolsSum += $i.Cur
            $toolsThr += $i.CurThreads
            if ($agg.ContainsKey($i.Name)) { $agg[$i.Name].N++; $agg[$i.Name].Sum += $i.Cur; $agg[$i.Name].Thr += $i.CurThreads }
            $rows += [pscustomobject]@{ Name = $i.Name; Id = $procId; Cur = $i.Cur }
        }
        $top = ($rows | Sort-Object Cur -Descending | Select-Object -First 8 |
            ForEach-Object { '{0}:{1}:{2:F0}MB' -f $_.Name, $_.Id, ($_.Cur / $MB) }) -join ' '
        $line = '{0},{1:F1},{2:F2},{3:F2},{4:F2},{5:F2},{6:F2},{7},{8:F2},{9},{10:F2},{11},{12:F2},{13:F2},"{14}",{15},{16},{17}' -f
            [DateTime]::UtcNow.ToString('o'), $t0, ($sys[0] / $GB), ($sys[1] / $GB), ($sys[2] / $GB), ($sys[4] / $GB), ($sys[3] / $GB),
            $agg['cl'].N, ($agg['cl'].Sum / $GB), $agg['link'].N, ($agg['link'].Sum / $GB),
            $agg['mspdbsrv'].N, ($agg['mspdbsrv'].Sum / $GB), ($toolsSum / $GB), $top,
            $agg['cl'].Thr, $agg['link'].Thr, $toolsThr
        $writer.WriteLine($line)

        $sleepMs = [int](1000 * $IntervalSec - 1000 * ($sw.Elapsed.TotalSeconds - $t0))
        if ($sleepMs -gt 0) { Start-Sleep -Milliseconds $sleepMs }
    }
} finally {
    Write-Limits 'stop'
    foreach ($procId in @($tracked.Keys)) {
        Write-ProcessRow $procId $tracked[$procId] $sw.Elapsed.TotalSeconds
    }
    $writer.Dispose()
}
