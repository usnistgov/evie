#!/usr/bin/env bash
# fetch_mpeg7.sh — fetch the MPEG-7 CE-Shape-1 silhouettes used by the
# two-sample demos, where the two ensembles differ by shape *class*.
#
# Source:
#   L. J. Latecki, R. Lakämper and U. Eckhardt, "Shape descriptors for
#   non-rigid shapes with a single closed contour", IEEE Conference on Computer
#   Vision and Pattern Recognition (CVPR), 2000, pp. 424-429.
#   Archive: https://www.cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz
#
# WHY THIS IS FETCHED RATHER THAN SHIPPED
#   CE-Shape-1 was released as an MPEG-7 core-experiment dataset under no
#   stated licence, and no grant of redistribution accompanies it: the archive
#   contains no LICENSE, README or copyright notice of any kind, and the
#   author's download page carries no terms. So this repository does not
#   redistribute the images. This script downloads them from the author's own
#   server, which means the copy on your disk comes from the origin rather
#   than from us. Contrast data/ice_ebsd (CC BY 4.0, attribution required) and
#   data/sun (NASA, not copyrighted), which are shipped because their terms
#   are settled.
#
#   Nothing downstream is affected by the indirection. The GIF -> RGB PNG
#   conversion below reproduces the images pixel-for-pixel, so the documented
#   curve counts still hold exactly.
#
# The full archive is 1400 images across 70 classes of 20. Only `apple` and
# `bat` are extracted, because the two-sample workflow consumes exactly two
# ensembles and 40 small silhouettes are enough to demonstrate it.
#
# Usage:
#   ./scripts/fetch_mpeg7.sh [options]
#
# Options:
#   -d, --dir DIR   Output directory (default: <repo>/data/MPEG7)
#   -f, --force     Re-download and re-convert even if the PNGs are present.
#                   See the warning below before using it in a source checkout.
#   -h, --help      Show this help and exit.
#
# Requires: curl, and Python with Pillow — a core dependency of this package,
# so `pip install -e python/` is enough.
#
# WARNING about --force: re-encoding is pixel-identical but NOT byte-identical,
# because the PNG encoder is not the one that wrote any existing files. In a
# checkout where these images are tracked, --force therefore shows up as 40
# modified files that differ only in encoding. The default is to skip anything
# already present, which is what you want.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/data/MPEG7"
ARCHIVE_URL="https://www.cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz"
# SHA-256 of the archive. An archive that does not match is discarded before
# anything is read from it. Recorded from a copy whose 40 images convert to
# pixels identical to the images this project has always used. If the author
# ever replaces the archive, this fails loudly rather than silently using
# different data.
ARCHIVE_SHA256="7b5568548e1eeda7483cddd3c97468a719ca52141a94bf2a57b23d7c2e1d72de"  # pragma: allowlist secret (a public checksum)
FORCE=0

# class name in the archive | destination subdirectory | images per class
CLASSES=(
  "apple|apples|20"
  "bat|bats|20"
)
EXPECTED=40

# Print the leading comment block, stopping at the first non-comment line, so
# this never drifts out of sync with the header the way a line range does.
usage() { sed -n '2,${/^#/!q; s/^# \{0,1\}//; p;}' "${BASH_SOURCE[0]}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--dir)   OUT_DIR="$2"; shift 2 ;;
    -f|--force) FORCE=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }

PY=""
for cand in python3 python; do
  if command -v "${cand}" >/dev/null 2>&1; then PY="${cand}"; break; fi
done
[[ -n "${PY}" ]] || { echo "python3 (or python) is required" >&2; exit 1; }
"${PY}" -c 'import PIL' 2>/dev/null || {
  echo "Pillow is required:  pip install -e python/" >&2; exit 1; }

echo "MPEG-7 CE-Shape-1 silhouettes — Latecki, Lakämper & Eckhardt, CVPR 2000"
echo "Fetched from the author's server; NOT redistributed by this repository."
echo "No licence accompanies this dataset — see data/MPEG7/README.md."
echo "Destination: ${OUT_DIR}"
echo

# Count what is already in place, so a second run is a no-op rather than 40
# rewrites of files that differ only in PNG encoding.
present=0
for entry in "${CLASSES[@]}"; do
  IFS='|' read -r cls sub n <<< "${entry}"
  for ((i = 1; i <= n; i++)); do
    [[ -s "${OUT_DIR}/${sub}/${cls}-${i}.png" ]] && present=$((present + 1))
  done
done

if [[ ${present} -eq ${EXPECTED} && ${FORCE} -eq 0 ]]; then
  echo "  ✓ all ${EXPECTED} images already present — nothing to do"
  echo "    (re-convert with --force; read the warning in --help first)"
  exit 0
fi
[[ ${present} -gt 0 && ${FORCE} -eq 0 ]] &&
  echo "  ${present}/${EXPECTED} already present; fetching the remainder"

TMP_DIR="$(mktemp -d)"
# The archive is an intermediate: 2.2 MB holding 1360 images we do not want.
# Removing it keeps it from sitting untracked in a checkout.
trap 'rm -rf "${TMP_DIR}"' EXIT

archive="${TMP_DIR}/mpeg7shapeB.tar.gz"
echo "  ↓ mpeg7shapeB.tar.gz (~2.2 MB, 1400 images)"
# Write to .part so an interrupted download is never mistaken for a complete
# one, matching scripts/fetch_ice_ebsd.sh.
curl -fSL --progress-bar -o "${archive}.part" "${ARCHIVE_URL}"
if command -v sha256sum >/dev/null 2>&1; then
  got="$(sha256sum "${archive}.part" | cut -d' ' -f1)"
elif command -v shasum >/dev/null 2>&1; then
  got="$(shasum -a 256 "${archive}.part" | cut -d' ' -f1)"
else
  got="$("${PY}" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "${archive}.part")"
fi
if [[ "${got}" != "${ARCHIVE_SHA256}" ]]; then
  echo "  ✗ checksum mismatch (expected ${ARCHIVE_SHA256}, got ${got})." >&2
  echo "    The archive was discarded; no images were written." >&2
  exit 1
fi
mv "${archive}.part" "${archive}"
echo

echo "  converting GIF -> 3-channel RGB PNG"
"${PY}" - "${archive}" "${OUT_DIR}" "${FORCE}" <<'PY'
import io
import os
import sys
import tarfile

from PIL import Image

archive, out_dir, force = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
CLASSES = (("apple", "apples", 20), ("bat", "bats", 20))

written = skipped = 0
with tarfile.open(archive) as tar:
    for cls, sub, count in CLASSES:
        dest_dir = os.path.join(out_dir, sub)
        os.makedirs(dest_dir, exist_ok=True)
        for i in range(1, count + 1):
            member = "original/{}-{}.gif".format(cls, i)
            dest = os.path.join(dest_dir, "{}-{}.png".format(cls, i))
            if os.path.exists(dest) and os.path.getsize(dest) > 0 and not force:
                skipped += 1
                continue
            src = tar.extractfile(member)
            if src is None:
                sys.exit("missing from archive: " + member)
            # convert("RGB"), not "L" or "1": a bilevel PNG reads back as a
            # 3-channel *logical* array under Octave, where rgb2gray rejects
            # it outright, and import_and_segment is written against exactly
            # that. A single-channel file would change what the pipeline sees.
            Image.open(io.BytesIO(src.read())).convert("RGB").save(dest)
            written += 1

print("    {} written, {} already present".format(written, skipped))
PY

echo
echo "Done — ${OUT_DIR} now holds two ensembles (apples, bats)."
echo
echo "Segment it with the mask segmenter, not morph: a top-hat is a texture"
echo "operator and a bilevel silhouette has no texture."
echo
echo "  evie-mmd-g2image --data-path data/MPEG7 \\"
echo "      --seg-type mask --keep-border"
