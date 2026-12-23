#!/usr/bin/env bash
# Deploy a hosted release built by build_release.sh, from the operator's machine.
#
#   deploy.sh --env FILE [--dry-run] [--no-restart] path/to/release-<name>.tar.gz
#   deploy.sh --env FILE [--dry-run] --rollback <name>   switch back to releases/<name>
#   deploy.sh --env FILE --restart                       restart the units, then --verify
#   deploy.sh --env FILE --verify                        health checks only (read-only)
#
# The env file (see deploy.env.example) names the server, its directories and
# units. Every step runs on the server over ssh (TATOR_DEPLOY_HOST=local runs
# them on this machine). A deploy is: preflight (read-only; it also refuses a
# different commit under the live VERSION number), upload, online
# database backup, unpack beside the live release and check every file against
# the sha256 manifest, atomic switch of the `current` symlink, restart, health
# checks. Any failed check stops the deploy. A release that fails its health
# checks after the switch is switched back and the units are restarted on the
# previous release, so the server is never left half-switched.
set -euo pipefail

die() { echo "deploy: $*" >&2; exit 1; }
usage() { sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

env_file=""; mode=deploy; dry_run=0; restart=1; tarball=""; rollback_to=""
while [ $# -gt 0 ]; do
  case "$1" in
    --env) env_file=${2:-}; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --no-restart) restart=0; shift ;;
    --rollback) mode=rollback; rollback_to=${2:-}; shift 2 ;;
    --restart) mode=restart; shift ;;
    --verify) mode=verify; shift ;;
    -h|--help) usage ;;
    -*) die "unknown option $1" ;;
    *) [ -z "$tarball" ] || die "only one release tarball"; tarball=$1; shift ;;
  esac
done
[ -n "$env_file" ] && [ -f "$env_file" ] || die "--env FILE is required (see deploy.env.example)"
set -a
# shellcheck disable=SC1090
. "$env_file"
set +a

for var in TATOR_DEPLOY_HOST TATOR_DEPLOY_BASE TATOR_DEPLOY_STATE_DIR TATOR_DEPLOY_PYTHON TATOR_DEPLOY_BACKUP_DIR TATOR_DEPLOY_UNITS TATOR_DEPLOY_HEALTH_HOST; do
  [ -n "${!var:-}" ] || die "$var is not set in $env_file"
done
: "${TATOR_DEPLOY_UPLOAD_DIR:=$TATOR_DEPLOY_BASE/release-uploads}"
: "${TATOR_DEPLOY_SYSTEMCTL:=systemctl --user}"
: "${TATOR_DEPLOY_HEALTH_URL:=http://127.0.0.1:8010}"
: "${TATOR_DEPLOY_HEALTH_TIMEOUT:=180}"
: "${TATOR_DEPLOY_MIN_FREE_MB:=2048}"
: "${TATOR_DEPLOY_SSH_OPTS:=-o BatchMode=yes}"
: "${TATOR_DEPLOY_LD_LIBRARY_PATH:=}" "${TATOR_DEPLOY_REQUIRED_FILES:=}" "${TATOR_DEPLOY_OVERLAYS:=}" "${TATOR_DEPLOY_WORKBENCH_SOCKET:=}"

case "$mode" in
  deploy)
    [ -n "$tarball" ] && [ -f "$tarball" ] || die "give the release tarball (release-<name>.tar.gz)"
    base_name=$(basename "$tarball")
    release=${base_name#release-}; release=${release%.tar.gz}
    [ "release-$release.tar.gz" = "$base_name" ] || die "tarball must be named release-<name>.tar.gz"
    manifest="${tarball%.tar.gz}.sha256"
    [ -f "$manifest" ] || die "manifest $manifest is missing"
    ;;
  rollback) [ -n "$rollback_to" ] || die "--rollback needs a release name"; release=$rollback_to ;;
  *) release="" ;;
esac
case "$release" in *[!A-Za-z0-9._-]*|.*) die "invalid release name: $release" ;; esac

if command -v sha256sum >/dev/null 2>&1; then local_sha() { sha256sum "$1" | cut -d' ' -f1; }; else local_sha() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi

# ---------------------------------------------------------------- server side
# One script, run with `bash -s` on the server; PHASE selects the step.
read -r -d '' SERVER_SCRIPT <<'SERVER' || true
set -euo pipefail
umask 077
fail() { echo "FAILED: $*" >&2; exit 1; }
read -r -a SYSTEMCTL <<< "$SYSTEMCTL_CMD"
if [ -n "$LDPATH" ]; then export LD_LIBRARY_PATH="$LDPATH"; fi
if command -v sha256sum >/dev/null 2>&1; then sha_check() { sha256sum -c --quiet "$1"; }; sha_of() { sha256sum "$1" | cut -d' ' -f1; }
else sha_check() { shasum -a 256 -c --quiet "$1"; }; sha_of() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi
free_mb() { df -Pk "$1" | awk 'NR==2 {print int($4/1024)}'; }
db="$STATE/hosted.sqlite3"
uploaded_manifest="$UPLOAD/release-$RELEASE.sha256"

verify_release() {  # $1 release dir; manifest from the upload dir when kept
  [ -f "$uploaded_manifest" ] || { echo "note: no kept manifest for $RELEASE; files not re-checked"; return 0; }
  (cd "$1" && sha_check "$uploaded_manifest") || fail "release $1 does not match its manifest"
  for overlay in $OVERLAYS; do
    diff -rq -x __pycache__ "${overlay#*=}" "$1/${overlay%%=*}" >/dev/null || fail "overlay ${overlay%%=*} differs from ${overlay#*=}"
  done
}

switch_to() {  # atomic: rename(2) of a new symlink over `current`
  [ -d "$BASE/releases/$1" ] || fail "releases/$1 does not exist"
  ln -sfn "releases/$1" "$BASE/current.next"
  "$PY" -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "$BASE/current.next" "$BASE/current"
  [ "$(readlink "$BASE/current")" = "releases/$1" ] || fail "current did not switch"
  echo "current -> releases/$1"
}

http_code() { curl -s -o /dev/null -m 10 -w '%{http_code}' -H "Host: $HEALTH_HOST" "$HEALTH_URL$1" || true; }

verify() {
  local ok=1 unit code
  for unit in $UNITS; do
    state=$("${SYSTEMCTL[@]}" is-active "$unit" || true)
    echo "unit $unit: $state"; [ "$state" = active ] || ok=0
  done
  code=$(http_code /health); echo "GET /health: $code"; [ "$code" = 200 ] || ok=0
  body=$(curl -s -m 10 -H "Host: $HEALTH_HOST" "$HEALTH_URL/health" || true)
  case "$body" in
    *'"status":"ok"'*) ;;
    # Only a low state disk reports this; saving works, and a release may be the cure.
    *'"status":"degraded"'*) echo "warning: /health reports degraded (the state disk is low): $body" ;;
    *) echo "health body: $body"; ok=0 ;;
  esac
  code=$(http_code /); echo "GET / (workspace page): $code"; [ "$code" = 200 ] || ok=0
  code=$(http_code /workbench); echo "GET /workbench signed out: $code (expect 303)"; [ "$code" = 303 ] || ok=0
  if [ -n "$WB_SOCKET" ]; then
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' --unix-socket "$WB_SOCKET" http://workbench/datasets || true)
    echo "workbench socket /datasets: $code"; [ "$code" = 200 ] || ok=0
  fi
  echo "current -> $(readlink "$BASE/current")"
  [ "$ok" = 1 ]
}

wait_healthy() {
  local deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if verify >/dev/null 2>&1; then verify; return 0; fi
    sleep 3
  done
  verify || return 1
}

restart_units() {
  local unit
  for unit in $UNITS; do
    "${SYSTEMCTL[@]}" restart "$unit" || return 1
    echo "restarted $unit"
  done
}

case "$PHASE" in
preflight)
  echo "== preflight on $(hostname) (read-only)"
  [ -d "$BASE/releases" ] || fail "$BASE/releases does not exist"
  [ -L "$BASE/current" ] || fail "$BASE/current is not a symlink"
  echo "current -> $(readlink "$BASE/current")"
  [ -x "$PY" ] || fail "python $PY is not executable"
  "$PY" -c 'import sqlite3, sys; v = sqlite3.sqlite_version_info; print("python", sys.version.split()[0], "sqlite", sqlite3.sqlite_version); sys.exit(v < (3, 51, 3))' \
    || fail "the service python links SQLite older than 3.51.3 (set TATOR_DEPLOY_LD_LIBRARY_PATH)"
  [ -f "$db" ] || fail "$db does not exist"
  command -v curl >/dev/null || fail "curl is missing"
  for unit in $UNITS; do
    "${SYSTEMCTL[@]}" cat "$unit" >/dev/null 2>&1 || fail "unit $unit is unknown"
    echo "unit $unit: $("${SYSTEMCTL[@]}" is-active "$unit" || true)"
  done
  # Every new release raises VERSION, so the number tells which one is live.
  if [ "$MODE" = deploy ]; then
    live_version=$(cat "$BASE/current/VERSION" 2>/dev/null || true)
    live_commit=$(cut -d' ' -f1 "$BASE/current/RELEASE_COMMIT" 2>/dev/null || true)
    echo "version: live ${live_version:-none}, new ${NEW_VERSION:-none}"
    [ -z "$live_version" ] || [ "$live_version" != "$NEW_VERSION" ] || [ "$live_commit" = "$NEW_COMMIT" ] \
      || fail "version $NEW_VERSION is already live from another commit; raise the number in VERSION, commit it and build the release again"
  fi
  for file in $REQUIRED; do [ -f "$file" ] || fail "required file missing: $file"; done
  echo "required files: $(echo "$REQUIRED" | wc -w | tr -d ' ') present"
  for overlay in $OVERLAYS; do [ -d "${overlay#*=}" ] || fail "overlay source missing: ${overlay#*=}"; done
  db_mb=$(( $(wc -c < "$db") / 1048576 + 1 ))
  backup_parent=$BACKUP; while [ ! -d "$backup_parent" ]; do backup_parent=$(dirname "$backup_parent"); done
  [ "$(free_mb "$backup_parent")" -ge $((db_mb + MIN_FREE)) ] || fail "backup disk has $(free_mb "$backup_parent") MB free, needs $((db_mb + MIN_FREE)) MB"
  echo "database ${db_mb} MB; backup disk free $(free_mb "$backup_parent") MB"
  if [ -n "$RELEASE" ]; then
    if [ -e "$BASE/releases/$RELEASE" ]; then
      [ -f "$uploaded_manifest" ] || [ "$MODE" = rollback ] || fail "releases/$RELEASE exists but was not installed by this tool; remove or rename it"
      verify_release "$BASE/releases/$RELEASE"
      echo "release $RELEASE: already present and identical"
    else
      [ "$MODE" = deploy ] || fail "releases/$RELEASE does not exist"
      need=$(( TARBALL_MB * 4 + MIN_FREE ))
      [ "$(free_mb "$BASE")" -ge "$need" ] || fail "release disk has $(free_mb "$BASE") MB free, needs $need MB"
      echo "release $RELEASE: will be installed (release disk free $(free_mb "$BASE") MB)"
    fi
    [ "$(readlink "$BASE/current")" != "releases/$RELEASE" ] || echo "note: $RELEASE is already the current release"
  fi
  echo "preflight ok"
  ;;
prepare-upload)
  # shellcheck disable=SC2174
  mkdir -p -m 700 "$UPLOAD"
  if [ -f "$UPLOAD/release-$RELEASE.tar.gz" ] && [ "$(sha_of "$UPLOAD/release-$RELEASE.tar.gz")" = "$TARBALL_SHA" ]; then echo present; else echo absent; fi
  ;;
install)
  echo "== install $RELEASE"
  [ "$(sha_of "$UPLOAD/release-$RELEASE.tar.gz")" = "$TARBALL_SHA" ] || fail "uploaded tarball checksum differs"
  [ "$(sha_of "$uploaded_manifest")" = "$MANIFEST_SHA" ] || fail "uploaded manifest checksum differs"
  # Online, consistent backup through the SQLite backup API (safe while the service runs).
  # shellcheck disable=SC2174
  mkdir -p -m 700 "$BACKUP"
  backup="$BACKUP/hosted-before-$RELEASE-$(date -u +%Y%m%dT%H%M%SZ).sqlite3"
  "$PY" -I - "$db" "$backup" <<'PY' || fail "database backup failed"
import sqlite3, sys
from pathlib import Path
src = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
assert dst.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "integrity_check failed"
dst.close(); src.close()
PY
  chmod 600 "$backup"
  echo "database backup $backup sha256 $(sha_of "$backup")"
  target="$BASE/releases/$RELEASE"
  if [ ! -e "$target" ]; then
    work="$BASE/releases/.incoming-$RELEASE-$$"
    rm -rf "$work"; mkdir "$work"
    trap 'rm -rf "$work"' EXIT
    tar -xzf "$UPLOAD/release-$RELEASE.tar.gz" -C "$work"
    (cd "$work/release" && sha_check "$uploaded_manifest") || fail "unpacked files do not match the manifest"
    for overlay in $OVERLAYS; do cp -a "${overlay#*=}" "$work/release/${overlay%%=*}"; done
    chmod -R go-w "$work/release"
    mv "$work/release" "$target"
    rmdir "$work"; trap - EXIT
  fi
  verify_release "$target"
  (cd "$target" && env PYTHONPATH="$target" PYTHONDONTWRITEBYTECODE=1 "$PY" -c 'import hosted_app') || fail "the release does not import with the service python"
  echo "release $RELEASE installed and verified ($(wc -l < "$uploaded_manifest" | tr -d ' ') files)"
  ;;
switch)
  previous=$(readlink "$BASE/current"); previous=${previous#releases/}
  echo "previous=$previous"
  switch_to "$RELEASE"
  ;;
restart)
  restart_units || fail "a unit did not restart"
  wait_healthy || fail "health checks failed"
  ;;
verify)
  verify || fail "health checks failed"
  ;;
rename)
  case "$DST" in "$UPLOAD"/*) mv "$SRC" "$DST" ;; *) fail "refusing to write outside $UPLOAD" ;; esac
  ;;
revert)
  echo "== switching back to $PREVIOUS"
  switch_to "$PREVIOUS"
  restart_units || true
  wait_healthy || fail "the previous release is not healthy either; inspect the journal"
  ;;
*) fail "unknown phase $PHASE" ;;
esac
SERVER

server() {  # server PHASE [VAR=value ...]
  local phase=$1; shift
  local prelude="" assignment
  for assignment in "PHASE=$phase" "MODE=$mode" "RELEASE=$release" "BASE=$TATOR_DEPLOY_BASE" "STATE=$TATOR_DEPLOY_STATE_DIR" \
      "PY=$TATOR_DEPLOY_PYTHON" "LDPATH=$TATOR_DEPLOY_LD_LIBRARY_PATH" "BACKUP=$TATOR_DEPLOY_BACKUP_DIR" \
      "UPLOAD=$TATOR_DEPLOY_UPLOAD_DIR" "UNITS=$TATOR_DEPLOY_UNITS" "SYSTEMCTL_CMD=$TATOR_DEPLOY_SYSTEMCTL" \
      "HEALTH_URL=$TATOR_DEPLOY_HEALTH_URL" "HEALTH_HOST=$TATOR_DEPLOY_HEALTH_HOST" "HEALTH_TIMEOUT=$TATOR_DEPLOY_HEALTH_TIMEOUT" \
      "MIN_FREE=$TATOR_DEPLOY_MIN_FREE_MB" "REQUIRED=$TATOR_DEPLOY_REQUIRED_FILES" "OVERLAYS=$TATOR_DEPLOY_OVERLAYS" \
      "WB_SOCKET=$TATOR_DEPLOY_WORKBENCH_SOCKET" "$@"; do
    prelude+="${assignment%%=*}=$(printf '%q' "${assignment#*=}")"$'\n'
  done
  if [ "$TATOR_DEPLOY_HOST" = local ]; then
    printf '%s\n%s\n' "$prelude" "$SERVER_SCRIPT" | bash -s
  else
    # shellcheck disable=SC2086
    printf '%s\n%s\n' "$prelude" "$SERVER_SCRIPT" | ssh $TATOR_DEPLOY_SSH_OPTS "$TATOR_DEPLOY_HOST" bash -s
  fi
}

copy_up() {  # copy_up LOCAL REMOTE_PATH (written beside, then renamed into place)
  if [ "$TATOR_DEPLOY_HOST" = local ]; then cp "$1" "$2.part" && mv "$2.part" "$2"
  else
    # shellcheck disable=SC2086
    scp -q $TATOR_DEPLOY_SSH_OPTS "$1" "$TATOR_DEPLOY_HOST:$2.part" && server rename "SRC=$2.part" "DST=$2"
  fi
}

rollback_hint() {
  echo "To go back: $0 --env $env_file --rollback $1"
}

case "$mode" in
verify) server verify; exit 0 ;;
restart)
  [ "$dry_run" = 0 ] || { server preflight; echo "dry run: would restart $TATOR_DEPLOY_UNITS"; exit 0; }
  server restart; exit 0 ;;
esac

tarball_sha=""; manifest_sha=""; tarball_mb=0; new_version=""; new_commit=""
if [ "$mode" = deploy ]; then
  tarball_sha=$(local_sha "$tarball"); manifest_sha=$(local_sha "$manifest")
  tarball_mb=$(( $(wc -c < "$tarball") / 1048576 + 1 ))
  # A release from before VERSION existed has neither file.
  new_version=$(tar -xOzf "$tarball" release/VERSION 2>/dev/null || true)
  new_commit=$(tar -xOzf "$tarball" release/RELEASE_COMMIT 2>/dev/null | cut -d' ' -f1 || true)
  echo "release $release: tarball sha256 $tarball_sha, $(wc -l < "$manifest" | tr -d ' ') files"
fi
server preflight "TARBALL_MB=$tarball_mb" "NEW_VERSION=$new_version" "NEW_COMMIT=$new_commit"

if [ "$dry_run" = 1 ]; then
  if [ "$mode" = deploy ]; then
    echo "dry run: would upload, back up the database, install releases/$release, switch current$([ "$restart" = 1 ] && echo ", restart $TATOR_DEPLOY_UNITS and run the health checks")."
  else
    echo "dry run: would switch current to releases/$release$([ "$restart" = 1 ] && echo ", restart $TATOR_DEPLOY_UNITS and run the health checks")."
  fi
  exit 0
fi

if [ "$mode" = deploy ]; then
  state=$(server prepare-upload "TARBALL_SHA=$tarball_sha")
  if [ "$state" != present ]; then
    echo "uploading $(basename "$tarball") (${tarball_mb} MB)"
    copy_up "$tarball" "$TATOR_DEPLOY_UPLOAD_DIR/release-$release.tar.gz"
  fi
  copy_up "$manifest" "$TATOR_DEPLOY_UPLOAD_DIR/release-$release.sha256"
  server install "TARBALL_SHA=$tarball_sha" "MANIFEST_SHA=$manifest_sha"
fi

previous=$(server switch | sed -n 's/^previous=//p')
[ -n "$previous" ] || die "could not read the previous release"
echo "switched: $previous -> $release"
if [ "$restart" = 0 ]; then
  echo "units not restarted (--no-restart). Start them and check with: $0 --env $env_file --restart"
  rollback_hint "$previous"
  exit 0
fi
if server restart; then
  echo "$mode of $release complete"
  rollback_hint "$previous"
  exit 0
fi
echo "deploy: $release failed its health checks; switching back to $previous" >&2
server revert "PREVIOUS=$previous" || die "automatic switch back to $previous failed: run $0 --env $env_file --rollback $previous"
die "$release was not kept; the server runs $previous again"
