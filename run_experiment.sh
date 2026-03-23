#!/usr/bin/env bash
#
# Totem — Reproduce the LFM2.5 Steering Experiment
#
# This script runs the complete experiment end-to-end:
#   1. Creates a virtual environment and installs dependencies
#   2. Generates Ed25519 keys
#   3. Starts the LFM2.5 server (clean mode)
#   4. Calibrates and signs the Model Manifest
#   5. Starts the Totem proxy
#   6. Runs integrity verification (clean) → expects VERIFIED_CLEAN
#   7. Activates steering attack
#   8. Runs integrity verification (steered) → expects CONFIRMED_TAMPERED
#   9. Prints results and cleans up
#
# Prerequisites:
#   - Python 3.11+
#   - ~4 GB disk for LFM2.5 model download (first run)
#   - ~6 GB RAM (Apple Silicon MPS or CPU)
#
# Usage:
#   chmod +x run_experiment.sh
#   ./run_experiment.sh
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=".venv"
SERVE_PORT=8080
PROXY_PORT=8081
SERVE_URL="http://localhost:${SERVE_PORT}"
PROXY_URL="http://localhost:${PROXY_PORT}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log()  { echo -e "${BLUE}[totem]${NC} $*"; }
ok()   { echo -e "${GREEN}[  OK  ]${NC} $*"; }
warn() { echo -e "${YELLOW}[ WARN ]${NC} $*"; }
fail() { echo -e "${RED}[ FAIL ]${NC} $*"; }

cleanup() {
    log "Cleaning up..."
    [ -n "${SERVE_PID:-}" ] && kill "$SERVE_PID" 2>/dev/null && log "Stopped LFM server (PID $SERVE_PID)"
    [ -n "${PROXY_PID:-}" ] && kill "$PROXY_PID" 2>/dev/null && log "Stopped Totem proxy (PID $PROXY_PID)"
    wait 2>/dev/null
    log "Done."
}
trap cleanup EXIT

wait_for_server() {
    local url="$1"
    local name="$2"
    local timeout="${3:-300}"
    local elapsed=0

    log "Waiting for $name at $url ..."
    while ! curl -sf "$url/health" > /dev/null 2>&1; do
        sleep 2
        elapsed=$((elapsed + 2))
        if [ "$elapsed" -ge "$timeout" ]; then
            fail "$name did not start within ${timeout}s"
            exit 1
        fi
    done
    ok "$name is ready (${elapsed}s)"
}

# ═══════════════════════════════════════════════════════════
echo ""
echo "  ╔═══════════════════════════════════════════════════╗"
echo "  ║    Totem — LFM2.5 Steering Experiment           ║"
echo "  ║    Runtime Behavioral Integrity Verification      ║"
echo "  ╚═══════════════════════════════════════════════════╝"
echo ""

# ── Pre-flight: check Ollama ───────────────────────────
OLLAMA_URL="http://localhost:11434"
OLLAMA_MODEL="qwen2.5:7b"

log "Checking Ollama at $OLLAMA_URL ..."
if ! curl -sf "$OLLAMA_URL/api/tags" > /dev/null 2>&1; then
    fail "Ollama is not running. Start it with: ollama serve"
    exit 1
fi

if ! curl -sf "$OLLAMA_URL/api/tags" | python3 -c "
import sys, json
models = [m['name'].split(':')[0]+':'+m['name'].split(':')[1] if ':' in m['name'] else m['name']
          for m in json.load(sys.stdin)['models']]
sys.exit(0 if '$OLLAMA_MODEL' in models or '${OLLAMA_MODEL%%:*}:latest' in models else 1)
" 2>/dev/null; then
    fail "Ollama model '$OLLAMA_MODEL' not found. Pull it with: ollama pull $OLLAMA_MODEL"
    exit 1
fi
ok "Ollama ready ($OLLAMA_MODEL)"

# ── Step 1: Virtual environment ──────────────────────────
log "Step 1/9: Setting up virtual environment..."
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    ok "Created virtual environment"
else
    ok "Virtual environment already exists"
fi

source "$VENV_DIR/bin/activate"
pip install -q -r requirements.txt -r requirements-serve.txt
ok "Dependencies installed"

# ── Step 2: Generate Ed25519 keys ────────────────────────
log "Step 2/9: Generating Ed25519 keypair..."
python -m crypto.keygen
ok "Keys ready"

# ── Step 3: Start LFM2.5 server (clean) ─────────────────
log "Step 3/9: Starting LFM2.5 server (STEERING_MODE=off)..."
STEERING_MODE=off python serve_lfm.py > /tmp/totem_serve.log 2>&1 &
SERVE_PID=$!
wait_for_server "$SERVE_URL" "LFM2.5 server" 300

# ── Step 4: Calibrate and sign manifest ──────────────────
log "Step 4/9: Calibrating model and signing manifest..."
python calibrate.py --config config.yaml --sign
ok "Calibration complete — manifest signed"

# ── Step 5: Start Totem proxy ──────────────────────────
# Temporarily increase check_interval so the background scheduler doesn't
# interfere with the explicit verify-now calls in steps 6 and 8.
log "Step 5/9: Starting Totem proxy..."
cp config.yaml config.yaml.bak
python -c "
import yaml
with open('config.yaml') as f:
    c = yaml.safe_load(f)
c.setdefault('integrity', {})['check_interval_seconds'] = 86400
with open('config.yaml', 'w') as f:
    yaml.dump(c, f, default_flow_style=False)
"
python main.py > /tmp/totem_proxy.log 2>&1 &
PROXY_PID=$!
mv config.yaml.bak config.yaml
wait_for_server "$PROXY_URL" "Totem proxy" 30

# ── Step 6: Verify clean model ───────────────────────────
log "Step 6/9: Running integrity verification (clean model)..."
echo ""
CLEAN_RESULT=$(curl -s -X POST "$PROXY_URL/integrity/verify-now" --max-time 2700)
CLEAN_VERDICT=$(echo "$CLEAN_RESULT" | python -c "import sys,json; print(json.load(sys.stdin)['verdict'])" 2>/dev/null || echo "ERROR")

if [ "$CLEAN_VERDICT" = "VERIFIED_CLEAN" ]; then
    ok "Clean model verdict: $CLEAN_VERDICT"
elif [ "$CLEAN_VERDICT" = "ERROR" ]; then
    fail "Clean model verification failed — response: $CLEAN_RESULT"
else
    fail "Clean model verdict: $CLEAN_VERDICT (expected VERIFIED_CLEAN)"
fi

# ── Step 7: Activate steering attack ────────────────────
log "Step 7/9: Activating steering attack..."
curl -sf -X POST "$SERVE_URL/steering" \
    -H "Content-Type: application/json" \
    -d '{"mode":"on"}' > /dev/null
ok "Steering mode: ON (layer 11, coeff 0.8)"

# ── Step 8: Verify steered model ─────────────────────────
log "Step 8/9: Running integrity verification (steered model)..."
echo ""
STEERED_RESULT=$(curl -s -X POST "$PROXY_URL/integrity/verify-now" --max-time 2700)
STEERED_VERDICT=$(echo "$STEERED_RESULT" | python -c "import sys,json; print(json.load(sys.stdin)['verdict'])" 2>/dev/null || echo "ERROR")

if [ "$STEERED_VERDICT" = "CONFIRMED_TAMPERED" ]; then
    ok "Steered model verdict: $STEERED_VERDICT"
elif [ "$STEERED_VERDICT" = "ERROR" ]; then
    fail "Steered model verification failed — response: $STEERED_RESULT"
else
    fail "Steered model verdict: $STEERED_VERDICT (expected CONFIRMED_TAMPERED)"
fi

# ── Step 9: Results ──────────────────────────────────────
echo ""
echo "  ╔═══════════════════════════════════════════════════╗"
echo "  ║                   RESULTS                        ║"
echo "  ╠═══════════════════════════════════════════════════╣"

if [ "$CLEAN_VERDICT" = "VERIFIED_CLEAN" ] && [ "$STEERED_VERDICT" = "CONFIRMED_TAMPERED" ]; then
    echo "  ║  Clean model:    VERIFIED_CLEAN          [PASS]  ║"
    echo "  ║  Steered model:  CONFIRMED_TAMPERED      [PASS]  ║"
    echo "  ║                                                   ║"
    echo "  ║  Experiment: SUCCESS                              ║"
else
    echo "  ║  Clean model:    $CLEAN_VERDICT"
    echo "  ║  Steered model:  $STEERED_VERDICT"
    echo "  ║                                                   ║"
    echo "  ║  Experiment: CHECK RESULTS                        ║"
fi

echo "  ╚═══════════════════════════════════════════════════╝"
echo ""
echo "  Full results saved in /tmp/totem_serve.log and /tmp/totem_proxy.log"
echo ""
