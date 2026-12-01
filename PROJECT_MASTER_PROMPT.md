# 朱家泓技術分析量化交易系統（JH Quant Trading System）— 完整專案開發提示詞

請在 macOS（MacBook Air + zsh）環境下，使用 Python 與 Streamlit 建置一套支援本機快取與區網 iOS Safari 操作的「朱家泓技術分析量化交易系統（JH Quant Trading System）」。

## 一、系統架構與運行環境
1. 技術棧：Python 3.10+、Streamlit、Plotly、pandas、numpy、yfinance、FinMind、pyarrow、requests。
2. 執行方式：透過 `run_jh_quant.sh` 將 `app/` 與 `src/` 同步至 `~/.jh_quant_runtime` 執行，綁定 `--server.address 0.0.0.0 --server.port 8501`，並支援網址參數（如 `?stock=2618`）。
3. 模組架構：`app/dashboard.py`（主介面）、`app/screener_ext.py`（選股擴充）、`app/_tm_core.py`（時光機核心），以及 `src/` 下的 `data.py`、`indicators.py`、`trend.py`、`volume.py`、`stage.py`、`strategy.py`、`screener.py`、`backtest.py`、`performance.py`。

## 二、核心技術分析與選股規則（朱家泓派別）
1. 均線系統：5/10/20/60MA 多頭排列與向上斜率確認。
2. 波段轉折（模組 A）：可調「左右確認 K 線數 (N)」與「最小波段轉折幅度 (%)」，偵測頭頭高／底底高結構並標示於 K 線圖。
3. 動能與量價：KD(9,3,3)、RSI(14)、OBV 能量潮與 20 日均量比。
4. 風控與評分：Bar-by-Bar 移動停利、7% 停損門檻校準風報比與 100 分制評分、策略三＋六買訊與明日開盤賣出警戒。

## 三、UI/UX 功能分頁與操作設計
1. 左側邊欄：台股代號輸入（按 Enter 切換不中斷背景掃描）、我的觀察名單與手機同步、背景選股掃描器、兩段式「階段一下載／階段二純本機掃描」面板（支援全市場上市櫃／本地已快取／觀察名單與即時進度條）、2020～2026 起始年選單與波段參數滑桿。
2. 三大分頁：個股技術診斷與懸浮 K 線圖、歷史回測與績效分析、每日選股排行榜（支援最新交易日與時光機指定歷史日、智慧量能初篩、CSV 匯出）。
3. 下方獨立模組：多檔相關係數熱力圖與 5:3:2／2:3:5／自訂權重投資組合配置回測。

## 四、高併發效能與穩定性防呆
1. 背景掃描獨立於 Streamlit rerun 生命週期並以全域鎖保護資料 I/O，所有跨區變數具備安全預設值。
2. 階段一下載採 50 檔分批、12 執行緒併發，單檔逾時 3.5 秒、單批上限 22 秒並使用 `shutdown(wait=False, cancel_futures=True)` 防止卡死；階段二優先讀取本機 `data/` 快取並以 20 日均量預篩加速全市場掃描。
