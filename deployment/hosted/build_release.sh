#!/usr/bin/env bash
# Build a hosted release tarball of one commit from tracked files only.
#
#   deployment/hosted/build_release.sh <commit> [output-directory]
#
# Writes <output>/release-<short>.tar.gz (every file under release/) and
# <output>/release-<short>.sha256 (sha256 of every file, paths ./relative to
# release/, the format `sha256sum -c` reads). Untracked and ignored files, local
# weights and uncommitted edits never enter the release. The same commit always
# gives the same bytes: git archive fixes file order and times, gzip -n drops the
# name and time stamp. Large vendored runtimes that are not tracked (the SAM3
# runtime) are added on the server by deploy.sh (TATOR_DEPLOY_OVERLAYS).
set -euo pipefail

usage() { echo "usage: $0 <commit> [output-directory]" >&2; exit 2; }
[ $# -ge 1 ] && [ $# -le 2 ] || usage
commit_ref=$1
out_dir=${2:-.}

repo=$(git rev-parse --show-toplevel)
full=$(git -C "$repo" rev-parse --verify --quiet "${commit_ref}^{commit}") || { echo "unknown commit: $commit_ref" >&2; exit 1; }
short=$(git -C "$repo" rev-parse --short=7 "$full")
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)
tarball="$out_dir/release-$short.tar.gz"
manifest="$out_dir/release-$short.sha256"
for path in "$tarball" "$manifest"; do
  [ ! -e "$path" ] || { echo "already exists, remove it first: $path" >&2; exit 1; }
done

if command -v sha256sum >/dev/null 2>&1; then sha() { sha256sum "$@"; }; else sha() { shasum -a 256 "$@"; }; fi

work=$(mktemp -d "${TMPDIR:-/tmp}/tator-release.XXXXXX")
trap 'rm -rf "$work"' EXIT

git -C "$repo" archive --format=tar --prefix=release/ "$full" > "$work/release.tar"
gzip -n -9 -c "$work/release.tar" > "$work/release.tar.gz"

# Manifest from the extracted archive, so it describes exactly what ships.
mkdir "$work/x"
tar -xf "$work/release.tar" -C "$work/x"
(cd "$work/x/release" && find . -type f -print | LC_ALL=C sort | while IFS= read -r file; do sha "$file"; done) > "$work/release.sha256"
files=$(wc -l < "$work/release.sha256" | tr -d ' ')
tracked=$(git -C "$repo" ls-tree -r --name-only "$full" | wc -l | tr -d ' ')
# Symlinks are tracked but are not regular files; everything else must match.
links=$(git -C "$repo" ls-tree -r "$full" | awk '$1 == "120000"' | wc -l | tr -d ' ')
[ "$files" -eq $((tracked - links)) ] || { echo "manifest has $files files, commit tracks $tracked" >&2; exit 1; }

mv "$work/release.tar.gz" "$tarball"
mv "$work/release.sha256" "$manifest"
echo "commit   $full"
echo "release  $tarball ($files files)"
echo "manifest $manifest"
echo "tarball sha256 $(sha "$tarball" | cut -d' ' -f1)"
