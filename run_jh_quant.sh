#!/bin/zsh
set -e

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
RUNTIME_DIR="$HOME/.jh_quant_runtime"

mkdir -p "$RUNTIME_DIR/app" "$RUNTIME_DIR/src" "$RUNTIME_DIR/config" "$RUNTIME_DIR/data"
cp -f "$SRC_DIR/app/"*.py "$RUNTIME_DIR/app/"
if [ -d "$SRC_DIR/src" ]; then
  cp -f "$SRC_DIR/src/"*.py "$RUNTIME_DIR/src/"
fi
if [ -d "$SRC_DIR/config" ]; then
  cp -f "$SRC_DIR/config/"*.py "$RUNTIME_DIR/config/"
fi
cp -f "$SRC_DIR/requirements.txt" "$RUNTIME_DIR/"

cd "$RUNTIME_DIR"
if ! python3 -c "import streamlit, yfinance, plotly, pandas, numpy, requests, pyarrow" >/dev/null 2>&1; then
  echo "📦 首次啟動，正在安裝必要 Python 套件..."
  python3 -m pip install -r requirements.txt
fi

# 若 8501 埠已有舊伺服器在執行，先平滑關閉以避免埠口衝突並確保載入最新版程式
OLD_PIDS=$(lsof -tiTCP:8501 -sTCP:LISTEN 2>/dev/null || true)
if [ -n "$OLD_PIDS" ]; then
  echo "🔄 偵測到舊版服務執行中，正在自動重啟以載入最新程式..."
  echo "$OLD_PIDS" | xargs kill 2>/dev/null || true
  sleep 1
fi

LAN_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "127.0.0.1")
echo "=================================================="
echo "🚀 朱家泓技術分析量化交易系統 (JH Quant System)"
echo "   💻 本機網址：http://localhost:8501"
echo "   📱 手機區網：http://${LAN_IP}:8501"
echo "   ⏹️  停止方式：在此視窗按 Control + C 或關閉視窗"
echo "=================================================="

# 等待服務就緒後自動開啟瀏覽器
(
  for _i in {1..30}; do
    if nc -z 127.0.0.1 8501 >/dev/null 2>&1; then
      open "http://localhost:8501" >/dev/null 2>&1 || true
      break
    fi
    sleep 0.5
  done
) &

exec python3 -m streamlit run app/dashboard.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true
