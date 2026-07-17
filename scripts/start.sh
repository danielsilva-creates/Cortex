#!/bin/bash
# Waits for the Docker daemon, then brings up the Cortex stack via docker compose.
# Invoked by ~/Library/LaunchAgents/com.cortex.server.plist on login/boot.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') $*"
}

log "Waiting for Docker daemon..."
until [ -S /var/run/docker.sock ]; do
    sleep 2
done
log "Docker daemon is ready."

log "Starting Cortex stack (docker compose up -d)..."
docker compose up -d
log "Cortex stack started."
