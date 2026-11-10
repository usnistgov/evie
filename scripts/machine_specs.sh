#!/usr/bin/env bash
# machine_specs.sh -- emit machine specifications as key=value text.
#
# Usage:
#   scripts/machine_specs.sh [output_file]
#
# Detects the OS via `uname -s` and dispatches to the right native tool:
#   Linux*           -> lscpu, free, /etc/os-release
#   MINGW*/MSYS*     -> powershell.exe Get-CimInstance (works under Git Bash)
#   Darwin*          -> sysctl, sw_vers
#
# Writes to stdout or to `output_file` if a path argument is supplied.
# Output is one `key=value` per line, intentionally grep-friendly so timing
# scripts can post-process it (e.g. append `python_version=...`).
#
# Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

set -u

OUT="${1:-}"
if [ -n "$OUT" ]; then
    : > "$OUT"  # truncate so callers can append language-specific lines after
fi

emit() {
    if [ -n "$OUT" ]; then
        printf '%s\n' "$*" >> "$OUT"
    else
        printf '%s\n' "$*"
    fi
}

emit "# Machine specifications"
emit "# Generated: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
emit "hostname=$(hostname 2>/dev/null || echo unknown)"

case "$(uname -s)" in
    Linux*)
        emit "os_family=linux"
        if [ -r /etc/os-release ]; then
            # shellcheck disable=SC1091
            . /etc/os-release 2>/dev/null
            emit "os=${PRETTY_NAME:-Linux}"
        fi
        emit "kernel=$(uname -srm)"
        if command -v lscpu >/dev/null 2>&1; then
            cpu_info=$(lscpu 2>/dev/null)
            extract() { echo "$cpu_info" | awk -F: -v key="$1" '$1 ~ key {sub(/^[ \t]+/,"",$2); print $2; exit}'; }
            emit "architecture=$(extract '^Architecture')"
            emit "cpu_model=$(extract '^Model name')"
            emit "cpu_logical=$(extract '^CPU\\(s\\):')"
            emit "cpu_threads_per_core=$(extract '^Thread\\(s\\) per core')"
            emit "cpu_cores_per_socket=$(extract '^Core\\(s\\) per socket')"
            emit "cpu_max_mhz=$(extract '^CPU max MHz')"
        fi
        if command -v free >/dev/null 2>&1; then
            emit "ram_total=$(free -h | awk '/^Mem:/ {print $2}')"
        fi
        ;;

    MINGW*|MSYS*|CYGWIN*)
        emit "os_family=windows"
        if command -v powershell.exe >/dev/null 2>&1; then
            # PowerShell emits key=value lines directly; bash captures stdout.
            # Single-quoted heredoc-like keeps `$()` literal so PowerShell
            # interpolates rather than bash.
            ps_output=$(powershell.exe -NoProfile -Command '
                $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
                $mem = Get-CimInstance Win32_ComputerSystem
                $os  = Get-CimInstance Win32_OperatingSystem
                Write-Output ("os=" + $os.Caption + " " + $os.Version)
                Write-Output ("architecture=" + $os.OSArchitecture)
                Write-Output ("cpu_model=" + $cpu.Name.Trim())
                Write-Output ("cpu_cores=" + $cpu.NumberOfCores)
                Write-Output ("cpu_threads=" + $cpu.NumberOfLogicalProcessors)
                Write-Output ("cpu_max_mhz=" + $cpu.MaxClockSpeed)
                Write-Output ("ram_total_gb=" + [math]::Round($mem.TotalPhysicalMemory/1GB,1))
            ' 2>/dev/null | tr -d '\r')
            while IFS= read -r line; do
                [ -n "$line" ] && emit "$line"
            done <<< "$ps_output"
        else
            emit "warning=powershell.exe not in PATH; cannot collect Windows CPU/RAM details"
            emit "kernel=$(uname -srm)"
        fi
        ;;

    Darwin*)
        emit "os_family=macos"
        prod_name=$(sw_vers -productName 2>/dev/null || echo macOS)
        prod_ver=$(sw_vers -productVersion 2>/dev/null || echo unknown)
        emit "os=${prod_name} ${prod_ver}"
        emit "kernel=$(uname -srm)"
        emit "architecture=$(uname -m)"
        emit "cpu_model=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
        emit "cpu_logical=$(sysctl -n hw.ncpu 2>/dev/null)"
        emit "cpu_physical=$(sysctl -n hw.physicalcpu 2>/dev/null)"
        ram_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
        if [ "$ram_bytes" -gt 0 ] 2>/dev/null; then
            emit "ram_total_gb=$(awk -v b="$ram_bytes" 'BEGIN { printf "%.1f", b/1073741824 }')"
        fi
        ;;

    *)
        emit "os_family=unknown"
        emit "uname=$(uname -a 2>/dev/null || echo unknown)"
        ;;
esac

exit 0
