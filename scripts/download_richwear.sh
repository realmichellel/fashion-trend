#!/usr/bin/env bash
# Download the RichWear archive (~30.5 GB) using parallel connections.
#
# The dataset is served from a single server in Taiwan. One connection is limited to
# ~1.5 MB/s by network latency (~270 ms round trip from the US), but each extra connection
# gets its own ~1.5 MB/s, so N connections are roughly N times faster.
#
# Resumable: rerun the same command after any interruption. If OUT already holds a partial
# download (e.g. from plain curl), those bytes are kept and only the rest is fetched.
#
#   bash scripts/download_richwear.sh                 # -> data/raw/richwear.tgz, 8 connections
#   N=12 bash scripts/download_richwear.sh some/path.tgz
set -euo pipefail

URL=${URL:-https://www.im.ntu.edu.tw/~lu/data/richwear/richwear.tgz}
OUT=${1:-data/raw/richwear.tgz}
N=${N:-8}
PARTS="$OUT.parts"
mkdir -p "$(dirname "$OUT")"

size() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }

TOTAL=$(curl -sIL "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:" {v=$2} END {print v+0}')
[ "$TOTAL" -gt 0 ] || { echo "could not read archive size from $URL" >&2; exit 1; }
if [ "$(size "$OUT")" -eq "$TOTAL" ] && [ ! -d "$PARTS" ]; then
  echo "already complete: $OUT"; exit 0
fi

# First run: keep any partial download as the head, and remember where the parts start.
if [ ! -d "$PARTS" ]; then
  mkdir -p "$PARTS"
  START=$(size "$OUT")
  [ -f "$OUT" ] || : > "$OUT"
  echo "$START" > "$PARTS/start"
fi
START=$(cat "$PARTS/start")
REST=$((TOTAL - START))
CHUNK=$(((REST + N - 1) / N))
echo "archive: $TOTAL bytes; keeping first $START bytes; fetching the rest in $N parts"

fetch_part() {  # $1 = part index
  local i=$1 a=$((START + $1 * CHUNK)) b=$((START + ($1 + 1) * CHUNK - 1)) f="$PARTS/part_$(printf %03d "$1")"
  [ "$b" -lt "$TOTAL" ] || b=$((TOTAL - 1))
  [ "$a" -le "$b" ] || return 0
  [ "$1" -gt "$(cat "$PARTS/appended" 2>/dev/null || echo -1)" ] || return 0  # already appended to OUT
  local want=$((b - a + 1))
  until [ "$(size "$f")" -ge "$want" ]; do
    local have; have=$(size "$f")
    curl -fsS -L --retry 20 --retry-delay 5 --retry-all-errors -r "$((a + have))-$b" "$URL" >> "$f" || sleep 5
  done
}

for i in $(seq 0 $((N - 1))); do fetch_part "$i" & done
wait

# Append parts to the head in order, verify the size, and clean up.
for i in $(seq 0 $((N - 1))); do
  f="$PARTS/part_$(printf %03d "$i")"
  [ "$i" -gt "$(cat "$PARTS/appended" 2>/dev/null || echo -1)" ] || continue
  cat "$f" >> "$OUT" && echo "$i" > "$PARTS/appended" && rm "$f"
done
if [ "$(size "$OUT")" -ne "$TOTAL" ]; then
  echo "size mismatch: got $(size "$OUT"), expected $TOTAL" >&2; exit 1
fi
rm -rf "$PARTS"
echo "done: $OUT ($TOTAL bytes)"
