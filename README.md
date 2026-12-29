# 本地 CLIP 自動圖片歸類工具

使用本地端執行的 OpenCLIP 零樣本（Zero-Shot）影像分類模型，自動辨識圖片內容並**直接移動**至對應的分類資料夾。完全離線運作，不需要任何雲端 API 金鑰。

## 問題洞察與動機

### 生活中看到的痛點

在日常生活與學習過程中，手機、電腦與下載資料夾常累積大量命名雜亂的圖片（例如 `IMG_0012.jpg`、`Screenshot_2026...png`），混雜了人物合照、風景照、美食照片、寵物、街景、上課筆記、簡報截圖與發票收據。常見問題包括：

1. **手動整理耗時費力**：逐張開啟、判斷內容並拖曳進不同資料夾，當圖片數量達數百張時非常繁瑣，導致資料夾長期處於混亂狀態，需要某張圖時難以搜尋。
2. **雲端 AI 工具的隱私與費用疑慮**：許多現成的影像辨識服務需要將照片上傳至雲端或申請付費 API 金鑰，對於包含個人合照、文件或截圖等敏感資料存在隱私外洩風險，也難以在無網路環境下使用。
3. **傳統分類器彈性不足**：一般影像分類模型只能辨識訓練時固定的類別，若使用者想新增「發票與收據」或「筆記與白板」等個人化分類，通常需要重新蒐集資料與訓練模型。

### 本作品如何解決

本專題打造一套**「完全離線、可自訂類別、所見即所得」的本地 CLIP 自動圖片歸類工具**：

- **零樣本（Zero-Shot）彈性分類**：採用 OpenCLIP 多模態模型，只要在 `categories.yaml` 中修改文字描述（提示詞），不用重新訓練模型即可任意新增或調整分類資料夾名稱（支援中文資料夾名稱）。
- **本地離線執行，兼顧隱私與免費**：模型權重下載快取後即可全程於本機運作，不需要上傳任何圖片至雲端，也不用付費 API。
- **安全防呆與可視化驗證**：提供 `--dry-run` 預覽模式、低信心門檻保護（自動歸入 `未分類/`）、檔名衝突自動重新命名與 `flatten_images.py` 一鍵還原功能，並搭配 `web_server.py` + `index.html` 即時同步展示網頁，讓分類結果一目了然。

## 專題報告（iClass 報告內容）

### 1. 作品發想動機

源自整理大量日常照片與螢幕截圖的親身困擾，希望運用開源視覺語言模型（OpenCLIP）將「看圖分類」自動化，同時守住個人影像隱私，並設計友善的設定檔與即時展示網頁，讓不懂深度學習的使用者也能輕鬆完成圖片自動歸類。

### 2. 使用的創作工具

| 類別 | 工具／套件 | 用途說明 |
| --- | --- | --- |
| 程式語言 | Python | 撰寫圖片分類主程式、還原腳本與本地網頁伺服器 |
| AI 視覺語言模型 | OpenCLIP (`open-clip-torch`, `ViT-B-32` / `laion2b_s34b_b79k`) | 零樣本影像與文字特徵比對，辨識圖片所屬類別 |
| 深度學習框架 | PyTorch (`torch`, `torchvision`) | 執行本地端模型推論與影像張量運算 |
| 影像與設定處理 | Pillow (`pillow`)、PyYAML (`PyYAML`)、`tqdm` | 讀取圖片、解析 `categories.yaml` 分類設定與顯示進度條 |
| 互動展示介面 | HTML / CSS / JavaScript + Python 內建伺服器 | 建置 `index.html` 與 `web_server.py`，即時同步顯示資料夾圖片與信心分數 |
| 測試工具 | Python `unittest` | 撰寫離線單元測試（`test_sort_images.py`、`test_flatten_images.py`） |

### 3. 步驟與方法

1. **問題分析與系統規劃**：盤點整理圖片時的痛點（耗時、隱私、固定類別限制），規劃「命令列歸類工具 + YAML 自訂設定 + 一鍵還原 + 網頁即時同步」的整體架構。
2. **設計分類設定檔 (`categories.yaml`)**：預設規劃 6 大常見分類（人物與人像、風景與自然、美食與飲料、動物與寵物、建築與街景、文件與截圖），採用多組英文提示詞（Prompt Ensembling）搭配中文資料夾名稱提升準確率，並設定最低信心門檻 `min_confidence: 0.25` 保護誤分類。
3. **實作核心歸類程式 (`sort_images.py`)**：載入本地 OpenCLIP 模型，掃描指定資料夾的常見圖片格式，計算每張圖與各分類提示詞的相似度（Softmax 機率），支援 `--dry-run` 預覽、`--copy` 複製模式、檔名衝突自動加後綴，以及 `--report result.csv` 匯出分類報表。
4. **實作一鍵還原腳本 (`flatten_images.py`)**：可將分類資料夾中的圖片移回根目錄並刪除空資料夾，保留非圖片檔案並避免覆蓋同名檔，方便反覆測試與 Demo。
5. **開發即時同步展示網頁 (`web_server.py` + `index.html`)**：透過 `/api/images` 介面即時掃描資料夾圖片數量與分類結果，並讀取 `result.csv` 顯示每張圖的 CLIP 信心分數；亦支援直接開啟 `index.html` 手動選擇資料夾同步。
6. **驗證與測試**：透過 `unittest` 執行離線單元測試，並搭配 `--dry-run` 與網頁展示介面確認歸類準確度、檔名衝突處理與資料夾同步狀況。

### 4. 成果與展示

- **已完成功能成果**：
  - 完成全離線運作的 CLIP 圖片自動歸類系統，無須雲端 API 即可依據文字描述自動建立中文資料夾並移動圖片。
  - 內建 6 大生活常見分類與低信心門檻保護機制，並支援 `--labels` 臨時標籤、`-t` 門檻調整與 CSV 報表輸出。
  - 完成 `index.html` 互動展示網頁與 `web_server.py` 即時同步機制，資料夾圖片數量與網頁 1:1 對應，並可透過 `flatten_images.py` 一鍵還原反覆演示。
  - 通過離線單元測試（`test_sort_images.py`、`test_flatten_images.py`），確保歸類、衝突保護與還原邏輯正確可靠。
- **作品檢視方式（繳交 iClass 可搭配附件）**：
  - **互動展示網頁**：執行 `python web_server.py` 後瀏覽 `http://127.0.0.1:8000/`，或直接上傳／提供本專案的 `index.html` 檔案。
  - **執行畫面截圖（建議補附）**：可在此貼上分類前／分類後資料夾對比截圖、終端機 `--dry-run` 預覽畫面截圖，以及 `index.html` 網頁展示畫面截圖。
  - **報表與連結（選填）**：可附上執行 `--report result.csv` 產出的分類報表或作品專案網址連結。

## 功能特色

- **自訂分類與中文資料夾名稱**：透過 `categories.yaml` 設定任意分類資料夾名稱與多組描述提示詞（Prompt Ensembling）。
- **低信心門檻保護**：辨識信心分數低於門檻時，自動歸入 `未分類/` 資料夾，避免誤分類。
- **支援預覽模式 (`--dry-run`)**：實際移動檔案前，可先預覽每張圖片的分類結果與統計數量。
- **檔名衝突保護**：若目標資料夾已有同名檔案，會自動加上 `_1`、`_2` 後綴，不會覆蓋既有檔案。
- **支援多種常見圖片格式**：`.jpg`、`.jpeg`、`.png`、`.webp`、`.bmp`、`.gif`、`.tiff`。
- **一鍵還原資料夾 (`flatten_images.py`)**：可隨時將分類資料夾內的圖片全數拿回根目錄並刪除空資料夾，方便反覆測試與 Demo。
- **即時同步展示網頁 (`web_server.py` + `index.html`)**：啟動本地伺服器即可自動掃描資料夾內的所有圖片，確保網頁顯示的圖片張數與內容與資料夾 1:1 同步。

## 專案檔案說明

| 檔案 | 說明 |
| --- | --- |
| `sort_images.py` | 主程式：載入本地 OpenCLIP 模型辨識圖片並移動至分類資料夾 |
| `categories.yaml` | 分類設定檔：自訂中文資料夾名稱、英文提示詞與最低信心門檻 |
| `flatten_images.py` | 還原腳本：將子資料夾內圖片移回根目錄並刪除空資料夾 |
| `web_server.py` | 本地網頁伺服器：提供 `/api/images` 讓 `index.html` 即時同步資料夾圖片 |
| `index.html` | 專題互動展示網頁（支援伺服器自動同步或離線手動選擇資料夾同步） |
| `test_sort_images.py` / `test_flatten_images.py` | 離線單元測試 |

## 安裝套件

請先於專案資料夾內安裝相依套件：

```powershell
pip install -r requirements.txt
```

> 首次執行腳本時，會自動從 Hugging Face 下載 CLIP 模型權重（預設 `ViT-B-32` 約 600 MB）並快取於本機，之後即可完全離線使用。

## 快速開始

1. **先用預覽模式確認分類效果（建議）**：

```powershell
python sort_images.py "C:\你的圖片資料夾" --dry-run
```

2. **確認無誤後，正式執行歸類並移動檔案**：

```powershell
python sort_images.py "C:\你的圖片資料夾"
```

## 常用指令範例

- **指定不同的輸出資料夾**（預設會在來源資料夾內直接建立分類子資料夾）：
  ```powershell
  python sort_images.py "C:\未整理圖片" -o "C:\已整理圖片"
  ```

- **包含子資料夾遞迴搜尋**：
  ```powershell
  python sort_images.py "C:\未整理圖片" -r
  ```

- **直接在命令列自訂臨時分類標籤**（覆蓋 `categories.yaml`）：
  ```powershell
  python sort_images.py "C:\寵物照片" --labels "貓咪=a photo of a cat" "狗狗=a photo of a dog" "其他動物=a photo of another animal"
  ```

- **調整信心門檻與輸出 CSV 報表**：
  ```powershell
  python sort_images.py "C:\未整理圖片" -t 0.30 --report result.csv
  ```

- **改為複製而非移動**（保留原檔）：
  ```powershell
  python sort_images.py "C:\未整理圖片" --copy
  ```

## 自訂分類設定 (`categories.yaml`)

編輯 `categories.yaml` 即可新增或調整分類：

```yaml
categories:
  發票與收據:
    - "a photo of a receipt, invoice, or bill"
  筆記與白板:
    - "a photo of handwritten notes or whiteboard"
```

建議目標資料夾名稱可使用中文，而提示詞使用英文描述，對預設 CLIP 模型的辨識準確率最佳。若希望直接使用多語言提示詞，可將 `model` 與 `pretrained` 改為支援多語言的 OpenCLIP 模型（例如 `xlm-roberta-base-ViT-B-32` / `laion5b_s13b_b90k`）。

## 網頁即時展示與圖片數量同步 (`web_server.py` + `index.html`)

啟動本地網頁伺服器後，`index.html` 會自動偵測資料夾根目錄與分類子資料夾內的所有圖片（資料夾有幾張圖，網頁就顯示幾張）：

```powershell
python web_server.py
```

- 執行後會自動開啟 `http://127.0.0.1:8000/`。
- 若先執行過 `python sort_images.py . --report result.csv`，網頁也會一併讀取 `result.csv` 顯示每張圖的 CLIP 信心分數。
- 在資料夾內新增、刪除或分類圖片後，只要重新整理網頁、切回瀏覽器分頁，或點擊畫面上的「🔄 重新掃描資料夾」即可立即更新。
- 若直接雙擊開啟 `index.html`（未啟動 `web_server.py`），也可點擊網頁上的「📂 選擇資料夾同步圖片」手動選取資料夾載入所有圖片。

## 還原／取出圖片並刪除資料夾 (`flatten_images.py`)

若要將已歸類到子資料夾的圖片重新全部移回根目錄，並刪除變空的分類資料夾（例如重新整理或反覆 Demo）：

```powershell
# 先預覽會移出的圖片與刪除的資料夾
python flatten_images.py . --dry-run

# 正式將圖片移回根目錄並刪除空資料夾
python flatten_images.py .
```

> 若子資料夾內留有非圖片檔案，該資料夾會自動保留不會誤刪；遇同名檔案衝突時會自動加上 `_1`、`_2` 後綴。

## 執行單元測試

```powershell
python -m unittest discover -v -p "test_*.py"
```
# -
