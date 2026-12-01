# 朱家泓技術分析量化交易系統 (JH Quant Trading System)

一套完整遵循朱家泓《抓住飆股輕鬆賺》與《抓住線圖 股民變贏家》技術分析原則的台股量化交易與選股系統，支援 **MacBook (macOS)**、**Windows** 與 **iOS 手機 (Safari 區網連線)**。

## 快速啟動方式

### 1. MacBook (macOS / zsh)
1. 開啟終端機進入 `JH_Quant_System` 資料夾，賦予腳本執行權限並一鍵啟動：
   ```zsh
   chmod +x run_jh_quant.sh
   ./run_jh_quant.sh
   ```
   腳本會自動將程式同步至 `~/.jh_quant_runtime`、檢查必要 Python 套件，並顯示本機與區網連線網址。
2. 或直接於專案目錄手動啟動：
   ```zsh
   pip3 install -r requirements.txt
   python3 -m streamlit run app/dashboard.py --server.address 0.0.0.0 --server.port 8501
   ```

### 2. iOS 手機 (iPhone / iPad)
1. 確認 iPhone 與 MacBook 連上同一個 Wi-Fi（或開啟 iPhone 個人熱點讓 MacBook 連線）。
2. 開啟 iPhone Safari 輸入終端機顯示的 `http://192.168.x.x:8501`，並可點擊「加入主畫面」建立 App 圖示。
3. 支援 URL 參數快速指定個股，例如：`http://192.168.x.x:8501/?stock=2330`。

### 3. Windows
1. 安裝套件：`pip install -r requirements.txt`
2. 執行：`python -m streamlit run app/dashboard.py --server.address 0.0.0.0 --server.port 8501`
