#!/bin/sh
# Install (or reinstall) the daily collection job for the current user. Collection only: no retraining.
set -eu
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/com.natgas.collect.plist"
mkdir -p "$REPO/data/raw/collector" "$HOME/Library/LaunchAgents"
sed "s#__REPO__#$REPO#g" "$REPO/scripts/collector/com.natgas.collect.plist.template" > "$PLIST"
launchctl bootout "gui/$(id -u)/com.natgas.collect" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $PLIST (runs 11:05 and 23:05 local); logs in $REPO/data/raw/collector/"
