#!/bin/sh
# Stop and remove the daily collection job. Collected data under data/raw/ is kept.
set -eu
launchctl bootout "gui/$(id -u)/com.natgas.collect" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/com.natgas.collect.plist"
echo "removed com.natgas.collect"
