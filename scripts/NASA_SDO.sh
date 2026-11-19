#!/usr/bin/env bash
# NASA_SDO.sh — fetch Solar Dynamics Observatory imagery.
#
# Two modes:
#   * default    — the LATEST image, from .../assets/img/latest/
#   * --at TIME  — the archived frame nearest a given UTC time, from
#                  .../assets/img/browse/YYYY/MM/DD/
#
# Both apply a soft rate limit so end users don't hammer NASA's servers, and
# default to the repo-relative ./data/sun/ directory so downloads stay inside
# the project tree.
#
# Credit (requested, not a license condition — NASA imagery is generally not
# copyrighted): "NASA/SDO and the AIA, EVE, and HMI science teams."
#   https://sdo.gsfc.nasa.gov/   ·   https://www.nasa.gov/nasa-brand-center/images-and-media/
#
# Usage:
#   ./scripts/NASA_SDO.sh [options]
#
# Options:
#   -d, --dir DIR              Output directory (default: <repo>/data/sun)
#   -c, --channels "C1 C2 ..." Space-separated SDO channel codes
#                              (default: 0193). Examples: 0094 0131 0171 0193
#                              0211 0304 0335 1600 1700 HMIB HMII HMID HMIBC
#                              HMIIF HMIIC
#   -r, --resolutions "R1 R2"  Space-separated resolutions (default: 2048).
#                              Choices: 512 1024 2048 4096
#   -a, --at "YYYY-MM-DD[ HH:MM[:SS]]"
#                              Fetch the archived frame NEAREST this UTC time
#                              instead of the latest image. Time defaults to
#                              00:00:00. The browse archive is kept at roughly
#                              a 10-minute cadence (~144 frames/day), so the
#                              match is nearest-available, not exact — the
#                              chosen frame's real timestamp is printed and is
#                              part of its filename.
#   -f, --force                Bypass rate-limit and per-call caps. Use only if
#                              you understand the impact on NASA's servers and
#                              your local disk usage.
#   -h, --help                 Show this help and exit.
#
# Rate limiting (suppressible with --force):
#   * Max 4 channels and 2 resolutions per invocation.
#   * One invocation per output directory per 10 minutes (tracked via a
#     .last_run lock file inside the output directory).
#
# ⚠ THE BROWSE ARCHIVE IS NOT COMPLETE HISTORY. Retention is patchy: checked
# 2026-09-01, 2026-08-29 and 2025-03-15 held 144 frames of 2048_0193 while
# 2025-09-15, 2026-03-15 and 2024-11-27 held none. `--at` reports what it finds
# and exits non-zero rather than guessing, so a missing day fails loudly. For
# guaranteed historical coverage, request the science data itself from JSOC
# (for example through `sunpy`) instead of these browse renderings.
#
# Reference channel / resolution lists:
#   https://sdo.gsfc.nasa.gov/data/

set -euo pipefail

# -------- defaults --------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_DIR="${REPO_ROOT}/data/sun"

DOWNLOAD_PATH="${DEFAULT_DIR}"
CHANNELS=(0193)
RESOLUTIONS=(2048)
FORCE=0
AT_TIME=""

LATEST_URL="https://sdo.gsfc.nasa.gov/assets/img/latest"
ARCHIVE_URL="https://sdo.gsfc.nasa.gov/assets/img/browse"
MAX_CHANNELS=4
MAX_RESOLUTIONS=2
MIN_INTERVAL_SEC=600     # 10 minutes
LOCKFILE_NAME=".last_run"

# -------- arg parsing --------
print_help() {
    sed -n '2,52p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--dir)         DOWNLOAD_PATH="$2"; shift 2 ;;
        -c|--channels)    read -r -a CHANNELS   <<< "$2"; shift 2 ;;
        -r|--resolutions) read -r -a RESOLUTIONS <<< "$2"; shift 2 ;;
        -a|--at)          AT_TIME="$2"; shift 2 ;;
        -f|--force)       FORCE=1; shift ;;
        -h|--help)        print_help; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; print_help; exit 2 ;;
    esac
done

# -------- soft caps --------
if [[ "${FORCE}" -eq 0 ]]; then
    if [[ ${#CHANNELS[@]} -gt ${MAX_CHANNELS} ]]; then
        echo "Refusing: ${#CHANNELS[@]} channels requested, soft cap is ${MAX_CHANNELS}." >&2
        echo "Use --force if you understand the bandwidth impact." >&2
        exit 3
    fi
    if [[ ${#RESOLUTIONS[@]} -gt ${MAX_RESOLUTIONS} ]]; then
        echo "Refusing: ${#RESOLUTIONS[@]} resolutions requested, soft cap is ${MAX_RESOLUTIONS}." >&2
        echo "Use --force if you understand the bandwidth impact." >&2
        exit 3
    fi
fi

# -------- output dir + rate-limit lock --------
mkdir -p "${DOWNLOAD_PATH}"
LOCKFILE="${DOWNLOAD_PATH}/${LOCKFILE_NAME}"

if [[ "${FORCE}" -eq 0 && -f "${LOCKFILE}" ]]; then
    last=$(cat "${LOCKFILE}" 2>/dev/null || echo 0)
    now=$(date +%s)
    elapsed=$(( now - last ))
    if [[ "${elapsed}" -lt "${MIN_INTERVAL_SEC}" ]]; then
        wait_for=$(( MIN_INTERVAL_SEC - elapsed ))
        echo "Rate-limited: last run ${elapsed}s ago in ${DOWNLOAD_PATH}." >&2
        echo "Try again in ${wait_for}s, or pass --force to override." >&2
        exit 4
    fi
fi

# -------- pick downloader --------
if command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget"
elif command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl"
else
    echo "Neither wget nor curl is installed; install one and retry." >&2
    exit 5
fi

fetch() {
    # Args: <url> <output-path>
    local url="$1" out="$2"
    if [[ "${DOWNLOADER}" == "wget" ]]; then
        # -N: timestamp-based clobber, -nd: don't make directory hierarchy,
        # -q: quiet (let progress show only on errors).
        wget -N -nd -q -O "${out}" "${url}"
    else
        # -fSL: fail on HTTP errors, silent except on error, follow redirects.
        curl -fSL -o "${out}" "${url}"
    fi
}

fetch_stdout() {
    # Args: <url>.  Emits the body on stdout; used for the archive index.
    local url="$1"
    if [[ "${DOWNLOADER}" == "wget" ]]; then
        wget -q -O - "${url}"
    else
        curl -fSL -s "${url}"
    fi
}

# Parse "YYYY-MM-DD[ HH:MM[:SS]]" into the globals AT_Y AT_M AT_D AT_SECS,
# where AT_SECS is seconds past midnight UTC.  Kept as globals rather than a
# return value because bash functions can only return a status.
parse_at_time() {
    local raw="$1"
    local datepart timepart
    datepart="${raw%%[ T]*}"
    if [[ "${raw}" == *[\ T]* ]]; then timepart="${raw#*[ T]}"; else timepart="00:00:00"; fi

    if [[ ! "${datepart}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
        echo "Bad --at date: '${datepart}' (want YYYY-MM-DD)" >&2; exit 6
    fi
    if [[ ! "${timepart}" =~ ^[0-9]{2}:[0-9]{2}(:[0-9]{2})?$ ]]; then
        echo "Bad --at time: '${timepart}' (want HH:MM or HH:MM:SS)" >&2; exit 6
    fi

    AT_Y="${datepart:0:4}"; AT_M="${datepart:5:2}"; AT_D="${datepart:8:2}"
    local hh mm ss
    hh="${timepart:0:2}"; mm="${timepart:3:2}"; ss="${timepart:7:2}"
    [[ -z "${ss}" ]] && ss="00"
    # 10# forces base 10: "08" and "09" are invalid octal and would abort.
    AT_SECS=$(( 10#${hh} * 3600 + 10#${mm} * 60 + 10#${ss} ))
}

# Echo the archive filename nearest AT_SECS for one channel/resolution, or
# return non-zero if the day holds none.
nearest_archive_frame() {
    local channel="$1" resolution="$2"
    local index_url="${ARCHIVE_URL}/${AT_Y}/${AT_M}/${AT_D}/"
    local listing names
    listing=$(fetch_stdout "${index_url}") || return 1
    names=$(printf '%s\n' "${listing}" \
        | grep -o "[0-9]\{8\}_[0-9]\{6\}_${resolution}_${channel}\.jpg" \
        | sort -u)
    [[ -z "${names}" ]] && return 1

    local best="" best_delta=-1 name hh mm ss secs delta
    while IFS= read -r name; do
        hh="${name:9:2}"; mm="${name:11:2}"; ss="${name:13:2}"
        secs=$(( 10#${hh} * 3600 + 10#${mm} * 60 + 10#${ss} ))
        delta=$(( secs - AT_SECS )); (( delta < 0 )) && delta=$(( -delta ))
        if (( best_delta < 0 || delta < best_delta )); then
            best="${name}"; best_delta="${delta}"
        fi
    done <<< "${names}"

    printf '%s %s\n' "${best}" "${best_delta}"
}

# -------- download loop --------
echo "NASA SDO imagery — courtesy of NASA/SDO and the AIA, EVE, and HMI"
echo "science teams.  https://sdo.gsfc.nasa.gov/"
echo "Credit is requested when these images are reproduced."
echo
echo "Output dir:   ${DOWNLOAD_PATH}"
echo "Channels:     ${CHANNELS[*]}"
echo "Resolutions:  ${RESOLUTIONS[*]}"
echo "Downloader:   ${DOWNLOADER}"
if [[ -n "${AT_TIME}" ]]; then
    parse_at_time "${AT_TIME}"
    echo "Mode:         archive, nearest ${AT_Y}-${AT_M}-${AT_D} $(printf '%02d:%02d:%02d' \
        $(( AT_SECS / 3600 )) $(( AT_SECS % 3600 / 60 )) $(( AT_SECS % 60 ))) UT"
else
    echo "Mode:         latest"
fi
echo

stamp=$(date +"%m-%d-%y-%H-%M-%S")
failed=0

for CHANNEL in "${CHANNELS[@]}"; do
    for RESOLUTION in "${RESOLUTIONS[@]}"; do
        if [[ -n "${AT_TIME}" ]]; then
            # Archive mode: the frame keeps its own observation timestamp as
            # its name.  That is the whole point -- a downloaded-at stamp says
            # nothing about when the Sun looked like this.
            if ! read -r NAME DELTA < <(nearest_archive_frame "${CHANNEL}" "${RESOLUTION}"); then
                echo "  ! no ${RESOLUTION}_${CHANNEL} frames archived for ${AT_Y}-${AT_M}-${AT_D}" >&2
                echo "    The browse archive's retention is patchy; try another date." >&2
                failed=1
                continue
            fi
            URL="${ARCHIVE_URL}/${AT_Y}/${AT_M}/${AT_D}/${NAME}"
            OUT="${DOWNLOAD_PATH}/${NAME}"
            echo "Fetching ${URL}"
            echo "  (nearest available, ${DELTA}s from the requested time)"
        else
            FILENAME="latest_${RESOLUTION}_${CHANNEL}.jpg"
            URL="${LATEST_URL}/${FILENAME}"
            OUT="${DOWNLOAD_PATH}/latest_${RESOLUTION}_${CHANNEL}-${stamp}.jpg"
            echo "Fetching ${URL}"
        fi

        TMP_OUT="${OUT}.part"
        # Write to .part first so an interrupted download is never mistaken for
        # a complete one on the next run.
        if fetch "${URL}" "${TMP_OUT}"; then
            mv -f "${TMP_OUT}" "${OUT}"
            echo "  -> ${OUT}"
        else
            rm -f "${TMP_OUT}"
            echo "  ! download failed for ${URL}" >&2
            failed=1
        fi
    done
done

# -------- update rate-limit lock --------
date +%s > "${LOCKFILE}"

echo
if [[ "${failed}" -ne 0 ]]; then
    echo "Finished WITH ERRORS. See messages above." >&2
    exit 7
fi
echo "Done. Files saved to ${DOWNLOAD_PATH}."
