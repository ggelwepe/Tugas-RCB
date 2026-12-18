$os = Get-CimInstance Win32_OperatingSystem
Write-Output ("RAM bebas={0:N1} GB / total={1:N1} GB" -f ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB))
Write-Output ("Commit bebas={0:N1} GB" -f ($os.FreeSpaceInPagingFiles/1MB))
Write-Output "--- proses python (>100MB atau CPU tinggi) ---"
foreach ($p in (Get-Process python -ErrorAction SilentlyContinue)) {
  if ($p.WorkingSet64/1MB -gt 100 -or $p.CPU -gt 60) {
    $cl = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $p.Id)).CommandLine
    if ($cl.Length -gt 110) { $cl = $cl.Substring(0,110) }
    Write-Output ("pid={0} cpu={1}s mem={2}MB start={3:HH:mm} cmd={4}" -f $p.Id, [int]$p.CPU, [int]($p.WorkingSet64/1MB), $p.StartTime, $cl)
  }
}
