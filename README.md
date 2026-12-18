# 手勢相簿

以瀏覽器攝影機偵測手勢並控制圖片播放，後端使用 FastAPI 提供靜態網頁，可部署到 Render。攝影機影像只在使用者的瀏覽器中處理。

## 功能

- 左側顯示攝影機與即時手部關鍵點，右側顯示相簿。
- 大拇指朝向畫面左側：上一張；朝向畫面右側：下一張。
- 只伸出食指：第一張；只伸出小指：最後一張。
- OK 手勢切換圖片上下翻轉，再做一次即可恢復。
- 握拳時圖片展示區變成白屏，張開手或移出鏡頭後恢復。
- 可切換開心、難過、生氣三種表情偵測項目。
- 難過以雙側嘴角下垂為主；生氣依皺眉或瞇眼特徵判斷。
- 除錯模式可查看三類表情特徵分數、判斷依據與臉部特徵點，也可校正個人自然表情。
- 提供上一張、下一張、第一張、最後一張按鈕、縮圖選擇與方向鍵操作。
- 可一次加入多張本機圖片；重新整理網頁後，上傳圖片不會保留。
- 內附五張範例圖片，依 1.png 到 5.png 順序播放。

## 規劃流程

1. 以 FastAPI 建立網頁服務與健康檢查端點。
2. 在瀏覽器用 `getUserMedia` 取得攝影機權限，並用 MediaPipe Tasks Vision 偵測手部關鍵點與臉部表情 blendshape。
3. 以大拇指朝向畫面左／右側切換前後圖片；食指和小指跳至相簿首尾，OK 手勢翻轉圖片，握拳時顯示白屏。
4. 以三個切換按鈕選擇開心、難過或生氣；依嘴角、眉毛與眼睛特徵顯示目前偵測結果。
5. 加上按鈕、縮圖、鍵盤操作和圖片上傳作為輔助控制。
6. 以 Render Blueprint 設定安裝指令、啟動指令與健康檢查路徑。

## 套件安裝清單

Python 套件列於 `requirements.txt`，也同步列在 `pyproject.toml`：

- `fastapi`：提供網頁與健康檢查 API。
- `uvicorn[standard]`：啟動 FastAPI 服務。

MediaPipe Tasks Vision 透過瀏覽器 ES module 從 jsDelivr 載入，手部與臉部模型從 Google MediaPipe 模型儲存位置載入，不需要安裝 Python MediaPipe 套件。瀏覽器需能連線至這些 CDN 位置。

Face Landmarker 輸出臉部特徵點與 52 個表情 blendshape 分數，不會直接輸出「開心／難過／生氣」類別。本專案用嘴角、眉眼與嘴唇特徵組合成表情估計分數，並用連續影格穩定結果；分數不是經校準的心理情緒機率。此模型提供所需的臉部動作線索，因此目前沿用，不另換成情緒分類模型。

在有 Node.js 的開發環境可執行表情規則測試：

```bash
node --test tests/expression.test.mjs
```

## 本機執行

```bash
python -m venv .venv
# Windows PowerShell：.venv\Scripts\Activate.ps1
# macOS / Linux：source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn main:app --reload
```

開啟 `http://127.0.0.1:8000`，按「啟動攝影機」並允許瀏覽器存取攝影機。部署環境需使用 HTTPS，Render Web Service 預設提供 HTTPS。

## 部署到 Render

1. 將專案推送到 GitHub。
2. 在 Render 選擇 **New + → Blueprint**，連結此 GitHub repository。
3. Render 讀取根目錄的 `render.yaml`，建立 `gesture-image-player` Web Service。
4. 部署完成後用 Render 提供的 HTTPS 網址開啟，允許攝影機權限。

Render 設定使用 `pip install -r requirements.txt` 安裝套件，並以 `uvicorn main:app --host 0.0.0.0 --port $PORT` 啟動服務。
