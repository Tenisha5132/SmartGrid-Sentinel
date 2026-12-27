#!/usr/bin/env bash
# =============================================================================
# run_full_experiment.sh
# Clean, uninterrupted full pipeline run (seed=42).
# Usage: bash run_full_experiment.sh
# =============================================================================

set -e
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "$SCRIPT_DIR/venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    echo "[ERROR] No python interpreter found."
    exit 1
fi

mkdir -p logs results models/saved

SERVER_PID=""
CLIENT_PIDS=""

cleanup() {
    for pid in $CLIENT_PIDS $SERVER_PID; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT INT TERM

echo "============================================================"
echo " SmartGrid Sentinel — Full 10-Client Pipeline Run ($PYTHON)"
echo "============================================================"

echo ""
echo "[1/5] Training centralized baseline (train_baseline.py)..."
$PYTHON train_baseline.py

echo ""
echo "[2/5] Federated Learning — starting server + 10 clients (10 rounds)..."
> logs/server.log
$PYTHON server/server.py --strategy fedavg --min-clients 10 &
SERVER_PID=$!

# Wait up to 20s for port 8080 instead of fixed sleep
for _ in $(seq 1 40); do
    if $PYTHON -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', 8080)); s.close()" 2>/dev/null; then
        break
    fi
    sleep 0.5
done

for cid in 1 2 3 4 5 6 7 8 9 10; do
    $PYTHON clients/base_client.py --id $cid &
    CLIENT_PIDS="$CLIENT_PIDS $!"
done

for pid in $CLIENT_PIDS; do
    wait "$pid"
done
wait $SERVER_PID

echo ""
echo "[3/5] Running Digital Twin simulation (digital_twin/simulator.py)..."
$PYTHON digital_twin/simulator.py

echo ""
echo "[4/5] Running Hysteresis-Hardened ARA (ara/agent.py)..."
$PYTHON ara/agent.py

echo ""
echo "[5/5] Generating figures (scripts/generate_paper_figures.py)..."
$PYTHON scripts/generate_paper_figures.py

echo ""
echo "============================================================"
echo " Done! Figures are in results/figures/"
echo "============================================================"
ls -lh results/figures/
