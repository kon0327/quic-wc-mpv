#!/bin/bash
# Local: upload the current code (src, configs, external/openvla, deploy/leonardo) to $Q/code/<id> and the deploy
# scripts to $Q/deploy (mirrored, --delete). <id> = git short SHA, plus -dirty-<hash of the diff> for an uncommitted tree. Prints <id>.
set -euo pipefail
LSSHOPT=${LSSHOPT:?path to the ssh-options wrapper (see LEONARDO_AGENT_GUIDE.md)}
REMOTE=jkonecny@login.leonardo.cineca.it:/leonardo_work/AIFAC_P02_1601/jkonecny/quic-wc
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
id=$(git rev-parse --short=7 HEAD)
if [[ -n $(git status --porcelain -- src configs external/openvla deploy/leonardo) ]]; then
    id=$id-dirty-$( { git diff HEAD -- src configs external/openvla deploy/leonardo; \
        git ls-files --others --exclude-standard -- src configs external/openvla deploy/leonardo | xargs -r cat; } | sha256sum | cut -c1-8)
fi
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/$id/external"
rsync -a --exclude __pycache__ --exclude '*.pyc' src configs "$stage/$id/"
rsync -a --exclude __pycache__ --exclude '*.pyc' external/openvla "$stage/$id/external/"
rsync -a deploy/leonardo/ "$stage/$id/deploy/"
git rev-parse HEAD > "$stage/$id/GIT_COMMIT"
rsync -a -e "$LSSHOPT" "$stage/$id" "$REMOTE/code/"
# $Q/deploy mirrors deploy/leonardo exactly (files removed locally are removed there). --delete is limited to
# this one directory of this project; the snapshot code/<id> is a new directory and is never overwritten.
rsync -a --delete -e "$LSSHOPT" deploy/leonardo/ "$REMOTE/deploy/"
# Keep only the newest two snapshots (the current one and one version back; user 2026-11-23). Jobs copy their snapshot
# at start (fits, M4) or submission (packs), so only a job still waiting to start can lose its snapshot; it then fails
# fast. Only directories named <sha7>[-dirty-<hash8>] are touched.
"$LSSHOPT" jkonecny@login.leonardo.cineca.it 'bash -s' <<'PRUNE'
set -euo pipefail
cd /leonardo_work/AIFAC_P02_1601/jkonecny/quic-wc/code
ls -1t | grep -E '^[0-9a-f]{7}(-dirty-[0-9a-f]{8})?$' | tail -n +3 | while read -r old; do
    rm -rf -- "/leonardo_work/AIFAC_P02_1601/jkonecny/quic-wc/code/$old"; echo "pruned code/$old" >&2
done
PRUNE
echo "$id"
