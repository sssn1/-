# 本地 CLIP 自動圖片歸類工具

使用本地端執行的 OpenCLIP 零樣本（Zero-Shot）影像分類模型，自動辨識圖片內容並**直接移動**至對應的分類資料夾。完全離線運作，不需要任何雲端 API 金鑰。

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
