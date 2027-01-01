#!/bin/bash
# Download the 70 scanned Public Papers volumes (1945 to 1990, 53 GB) from govinfo.gov, one at a
# time, and extract their text layer. Uses the macOS form of stat. Rerunning resumes and skips finished volumes.
# Usage: bash 05_download_scanned_volumes.sh WORKDIR   (WORKDIR holds sizes.txt: "<volume> <bytes>")
set -u
cd "$1" || exit 1; mkdir -p pdf txt
N=$(wc -l < sizes.txt | tr -d ' '); k=0; bad=0
while read -r v bytes; do
  f="pdf/$v.pdf"
  for try in 1 2 3 4 5; do
    have=$(stat -f %z "$f" 2>/dev/null || echo 0)
    [ "$have" = "$bytes" ] && break
    curl -sSL -C - --retry 3 -A research-fetch -o "$f" "https://www.govinfo.gov/content/pkg/$v/pdf/$v.pdf" < /dev/null || sleep 60
  done
  if [ "$(stat -f %z "$f" 2>/dev/null)" = "$bytes" ]; then
    [ -s "txt/$v.txt" ] || pdftotext "$f" "txt/$v.txt" < /dev/null
    k=$((k + 1)); echo "$(date '+%F %T') $k/$N $v ok, $(wc -w < "txt/$v.txt") words"
  else bad=$((bad + 1)); echo "$(date '+%F %T') $v FAILED"; fi
done < sizes.txt
echo "DONE ok=$k failed=$bad"
