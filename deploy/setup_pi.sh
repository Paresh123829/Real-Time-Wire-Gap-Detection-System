#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CURRENT_USER="$(whoami)"

echo "========================================================"
echo "  WireVision: Raspberry Pi 5 Setup (Debian Trixie arm64)"
echo "========================================================"
echo "App Directory : $APP_DIR"
echo "Running User  : $CURRENT_USER"
echo ""

echo "[1/5] Installing system prerequisites..."
sudo apt-get update
sudo apt-get install -y git python3-venv python3-pip libgl1 libglib2.0-0 curl

echo ""
echo "[2/5] Creating Python virtual environment..."
if [ ! -d "$APP_DIR/venv" ]; then
    python3 -m venv --system-site-packages "$APP_DIR/venv"
fi

echo ""
echo "[3/5] Installing Python dependencies..."
"$APP_DIR/venv/bin/python" -m pip install --upgrade pip
"$APP_DIR/venv/bin/python" -m pip install -r "$APP_DIR/requirements.txt"

echo ""
echo "[4/5] Running verification tests..."
cd "$APP_DIR"
"$APP_DIR/venv/bin/python" tests/test_detection.py

echo ""
echo "[5/5] Configuring systemd service & CI/CD permissions..."
sudo mkdir -p /etc/wirevision
echo "$APP_DIR" | sudo tee /etc/wirevision/app_dir >/dev/null

sed -e "s|__USER__|$CURRENT_USER|g" -e "s|__APP_DIR__|$APP_DIR|g" \
    "$APP_DIR/deploy/wirevision.service.template" | sudo tee /etc/systemd/system/wirevision.service >/dev/null

# Allow passwordless systemctl restart/status for the GitHub Actions runner
echo "$CURRENT_USER ALL=(ALL) NOPASSWD: /usr/bin/systemctl restart wirevision.service, /usr/bin/systemctl is-active --quiet wirevision.service, /usr/bin/systemctl status wirevision.service, /bin/systemctl restart wirevision.service, /bin/systemctl is-active --quiet wirevision.service, /bin/systemctl status wirevision.service" | \
    sudo tee /etc/sudoers.d/wirevision-deploy >/dev/null
sudo chmod 0440 /etc/sudoers.d/wirevision-deploy

sudo systemctl daemon-reload
sudo systemctl enable wirevision.service
sudo systemctl restart wirevision.service

PI_IP=$(hostname -I | awk '{print $1}')
echo ""
echo "========================================================"
echo "  Setup Complete! WireVision is running."
echo "  Local URL   : http://localhost:8501"
echo "  Network URL : http://${PI_IP}:8501"
echo "========================================================"
