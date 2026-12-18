#!/usr/bin/env bash
# Install and run the Petroleum Station SOP Monitor upload site on an Oracle Cloud Ubuntu VM.
# Run as root from the cloned repo after copying models/sop_yolo_best_v4.onnx
# into ./models/:
#   sudo bash scripts/oracle_vm_setup.sh
set -euo pipefail

APP_DIR="${GOPETROL_APP_DIR:-/opt/gopetrol/app}"
PORT="${GOPETROL_PORT:-80}"
SERVICE_NAME="gopetrol"
REPO_URL="${GOPETROL_REPO_URL:-https://github.com/manaal6/petroleum-sop-monitor.git}"
BRANCH="${GOPETROL_BRANCH:-master}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo bash $0" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
  python3 python3-venv python3-pip git ffmpeg libgl1 libglib2.0-0 curl ca-certificates

if id -u ubuntu >/dev/null 2>&1; then
  SERVICE_USER="ubuntu"
elif id -u opc >/dev/null 2>&1; then
  SERVICE_USER="opc"
else
  SERVICE_USER="${SUDO_USER:-root}"
fi

mkdir -p "$(dirname "$APP_DIR")"
if [[ -d "$APP_DIR/.git" ]]; then
  git -C "$APP_DIR" fetch --depth 1 origin "$BRANCH"
  git -C "$APP_DIR" reset --hard "origin/$BRANCH"
else
  git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

cd "$APP_DIR"
mkdir -p models runs/demo
MODEL_DST="$APP_DIR/models/sop_yolo_best_v4.onnx"
if [[ ! -f "$MODEL_DST" ]]; then
  for candidate in \
    "${GOPETROL_ONNX_PATH:-}" \
    "$(pwd)/models/sop_yolo_best_v4.onnx" \
    "/home/${SERVICE_USER}/sop_yolo_best_v4.onnx" \
    "/tmp/sop_yolo_best_v4.onnx"; do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
      cp -f "$candidate" "$MODEL_DST"
      break
    fi
  done
fi
if [[ ! -f "$MODEL_DST" ]]; then
  echo "Missing $MODEL_DST. Upload the ONNX model there or set GOPETROL_ONNX_PATH." >&2
  exit 1
fi

python3 -m venv .venv
.venv/bin/pip install --upgrade pip wheel
.venv/bin/pip install -r requirements-serve.txt

chown -R "$SERVICE_USER":"$SERVICE_USER" "$APP_DIR"

cat >"/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=Petroleum Station SOP Monitor SOP Monitor
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
WorkingDirectory=${APP_DIR}
Environment=GOPETROL_INFERENCE_BACKEND=onnx
Environment=GOPETROL_DEMO_IMGSZ=960
Environment=GOPETROL_MAX_UPLOAD_MB=250
EnvironmentFile=-${APP_DIR}/.env
ExecStart=${APP_DIR}/.venv/bin/uvicorn app.api:app --host 0.0.0.0 --port ${PORT}
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"
systemctl restart "${SERVICE_NAME}"

# Open the web port in the VM firewall (Oracle Cloud Security List also needs
# an ingress rule for TCP ${PORT}).
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  ufw allow "${PORT}/tcp" || true
fi
if command -v firewall-cmd >/dev/null 2>&1 && firewall-cmd --state >/dev/null 2>&1; then
  firewall-cmd --permanent --add-port="${PORT}/tcp" || true
  firewall-cmd --reload || true
fi
if command -v iptables >/dev/null 2>&1; then
  iptables -C INPUT -p tcp --dport "${PORT}" -j ACCEPT 2>/dev/null \
    || iptables -I INPUT 6 -m state --state NEW -p tcp --dport "${PORT}" -j ACCEPT || true
  if command -v netfilter-persistent >/dev/null 2>&1; then
    netfilter-persistent save || true
  fi
fi

sleep 2
systemctl --no-pager --full status "${SERVICE_NAME}" | sed -n '1,18p' || true
curl -fsS "http://127.0.0.1:${PORT}/health" || {
  echo "Service did not answer /health; check: journalctl -u ${SERVICE_NAME} -n 80 --no-pager" >&2
  exit 1
}
