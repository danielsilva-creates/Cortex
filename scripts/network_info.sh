#!/bin/bash
# Prints local IP, container status, and a /health check. Run on the Mac Mini itself.
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "== Local IP =="
ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "unavailable"

echo
echo "== Docker containers =="
(cd "$PROJECT_DIR" && docker compose ps)

echo
echo "== Cortex API health check =="
curl -s http://localhost:8000/health || echo "unreachable"
echo
