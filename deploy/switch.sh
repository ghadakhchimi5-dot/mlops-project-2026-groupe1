#!/usr/bin/env bash
# Blue/Green traffic switch. Run from anywhere:
#   deploy/switch.sh up              start proxy, Prometheus and the active color (default blue)
#   deploy/switch.sh blue|green      recreate that idle color, check it, then send traffic to it
#   deploy/switch.sh rollback        send traffic back to the previous color (container kept as is)
#   deploy/switch.sh status
#   deploy/switch.sh down
# Traffic only moves once the target passes /health and a sample /predict.
# Images are not built here: docker compose -f deploy/docker-compose.yml build
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"
STATE="$DEPLOY_DIR/state"
export REPO_DIR="$(dirname "$DEPLOY_DIR")"
export COMPOSE_FILE="${COMPOSE_FILE:-$DEPLOY_DIR/docker-compose.yml}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-60}"

die() { echo "ERROR: $*" >&2; exit 1; }
compose() { docker compose "$@"; }
active() { sed -n 's/.*server api-\([a-z]*\):.*/\1/p' "$STATE/active.conf" 2>/dev/null || true; }

# Run inside the target container, so the check never goes through the proxy.
check_color() {
  compose exec -T "api-$1" python -c '
import json, sys, urllib.request
base = "http://127.0.0.1:8000"
urllib.request.urlopen(base + "/health", timeout=3)
request = urllib.request.Request(
    base + "/predict", sys.stdin.buffer.read(), {"Content-Type": "application/json"}
)
body = json.load(urllib.request.urlopen(request, timeout=10))
assert 0.0 <= body["risk_score"] <= 1.0, body
print("sample prediction:", body)
' < "$DEPLOY_DIR/sample_encounter.json"
}

wait_ready() {
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  until check_color "$1" 2>/dev/null; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      check_color "$1" || true
      return 1
    fi
    sleep 1
  done
}

# Atomically install a color's upstream and gracefully reload nginx.
point_to() {
  cp "$DEPLOY_DIR/nginx/$1.conf" "$STATE/active.conf.tmp"
  mv "$STATE/active.conf.tmp" "$STATE/active.conf"
  compose exec -T proxy nginx -t -q && compose exec -T proxy nginx -s reload
}

# The reload is asynchronous: wait until the proxy answers with the new color.
served_by() {
  local i
  for i in $(seq 1 50); do
    if compose exec -T proxy wget -S -q -O /dev/null http://127.0.0.1/health 2>&1 |
      grep -qi "x-active-color: $1"; then
      return 0
    fi
    sleep 0.2
  done
  return 1
}

switch_to() {
  local target="$1" mode="$2" current
  current="$(active)"
  [ -n "$current" ] || die "no active color; run '$0 up' first"
  [ "$target" != "$current" ] || die "$target already serves the traffic"

  echo "Preparing $target ($current keeps serving)"
  # Deploying replaces the version held by the idle color: it can no longer be rolled back to.
  [ "$mode" != "--force-recreate" ] || rm -f "$STATE/previous"
  compose up -d --no-deps "$mode" "api-$target"
  wait_ready "$target" || die "$target failed its checks; traffic stays on $current"

  if ! point_to "$target" || ! served_by "$target"; then
    point_to "$current" || true
    die "proxy did not switch; restored $current"
  fi
  echo "$current" > "$STATE/previous"
  echo "Traffic now on $target (rollback: $0 rollback)"
}

lock() {
  mkdir -p "$STATE"
  mkdir "$STATE/lock" 2>/dev/null || die "another switch is running (else remove $STATE/lock)"
  trap 'rmdir "$STATE/lock"' EXIT
}

case "${1:-}" in
  up)
    lock
    color="$(active)"
    color="${color:-blue}"
    cp "$DEPLOY_DIR/nginx/$color.conf" "$STATE/active.conf"
    compose up -d "api-$color"
    wait_ready "$color" || die "$color failed its checks"
    compose up -d proxy prometheus
    served_by "$color" || die "proxy is not answering"
    echo "Stack up, traffic on $color"
    ;;
  blue | green)
    lock
    switch_to "$1" --force-recreate
    ;;
  rollback)
    lock
    [ -f "$STATE/previous" ] || die "nothing to roll back to"
    switch_to "$(cat "$STATE/previous")" --no-recreate
    ;;
  status)
    echo "active: $(active)"
    echo "previous: $(cat "$STATE/previous" 2>/dev/null || echo none)"
    compose ps
    ;;
  down)
    compose down
    rm -f "$STATE/active.conf" "$STATE/previous"
    ;;
  *)
    die "usage: $0 up|blue|green|rollback|status|down"
    ;;
esac
