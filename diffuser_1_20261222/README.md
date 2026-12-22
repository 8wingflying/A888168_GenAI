# diffuser_1_20261222

使用 **Hugging Face Diffusers** 與 **Gradio** 建立的文生圖（Text-to-Image）生成式 AI 應用程式示範。

## 專案結構

```text
diffuser_1_20261222/
├── app.py              # Gradio 互動式網頁介面
├── generate.py         # 命令列 (CLI) 文生圖工具
├── pipeline.py         # Hugging Face Diffusers 核心封裝與模型管理
├── requirements.txt    # Python 相依套件清單
├── outputs/            # 自動儲存的生成圖片目錄（執行後自動建立）
└── README.md           # 專案說明文件
```

## 環境安裝

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\diffuser_1_20261222
pip install -r requirements.txt
```

> 若電腦配備 NVIDIA GPU，請改安裝支援 CUDA 的 PyTorch 版本以大幅加速推論。

## 使用方式

### 1. 啟動 Gradio 互動式網頁介面（推薦）

```powershell
python app.py --inbrowser
```

啟動後於瀏覽器開啟 `http://127.0.0.1:7860` 即可操作：
- 選擇擴散模型（預設為 `stabilityai/sd-turbo`，1~4 步即可出圖，適合 CPU 示範）
- 輸入正向 / 負向提示詞，或直接點擊下方範例提示詞
- 調整步數（Steps）、導引強度（Guidance Scale）、解析度與隨機種子（Seed）
- 生成完成的圖片會自動存檔至 `outputs/`

### 2. 命令列 (CLI) 快速生成

```powershell
# 查看內建推薦模型
python generate.py --list-models

# 使用預設 SD-Turbo 模型生成圖片
python generate.py "a cute corgi astronaut walking on the moon, digital art" --steps 2 --seed 42

# 切換其他模型與解析度
python generate.py "watercolor cat in a coffee shop" --model segmind/tiny-sd --steps 15 --guidance-scale 7.5
```

## 核心參數說明

| 參數 | 說明 |
| :--- | :--- |
| **Model ID** | Hugging Face Hub 上的擴散模型名稱，首次執行時會自動下載並快取於本機。 |
| **Inference Steps** | 去噪步數。`SD-Turbo` 僅需 `1~4` 步；經典 Stable Diffusion 通常設為 `20~30` 步。 |
| **Guidance Scale (CFG)** | 控制圖片貼合提示詞的程度。`SD-Turbo` 需設為 `0.0`；一般 SD 模型建議 `7.0~8.5`。 |
| **Seed** | 隨機種子。設為 `-1` 每次產生不同結果；輸入固定正整數可重現相同構圖。 |
