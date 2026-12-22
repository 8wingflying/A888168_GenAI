# VideoGeneration — Hugging Face Diffusers Wan2.1（Colab A100 示範）

參考官方文件 [Hugging Face Diffusers — Text / Image-to-Video (Wan2.1)](https://huggingface.co/docs/diffusers/using-diffusers/text-img2vid?popular+models=Wan2.1) 建立的生成式 AI 影片產生示範專案，專為 **Google Colab A100 GPU** 最佳化。

## 專案結構

```text
VideoGeneration/
├── t2v_wan21.py           # Wan2.1 文生影片 (Text-to-Video, WanPipeline)
├── i2v_wan21.py           # Wan2.1 圖生影片 (Image-to-Video, WanImageToVideoPipeline)
├── run_on_colab_a100.ps1  # 透過 colab-cli 自動於 Colab A100 執行的 PowerShell 腳本
├── requirements.txt       # 專案相依套件清單
├── outputs/               # 下載回本機的 MP4 影片目錄（執行後自動建立）
└── README.md              # 說明文件
```

## 核心技術重點（依官方 Wan2.1 指南）

1. **高精度 VAE 解碼**：以 `torch.float32` 載入 `AutoencoderKLWan`，主模型（DiT Transformer）在 A100 上以原生 `torch.bfloat16` 推論，兼顧速度與畫質。
2. **排程器 `flow_shift` 調校**：採用 `UniPCMultistepScheduler`，依解析度自動設定官方建議值：
   - `480p`（`832 x 480`）：`flow_shift = 3.0`
   - `720p`（`1280 x 720`）：`flow_shift = 5.0`
3. **A100 VRAM 智慧管理**：
   - `Wan2.1-T2V-1.3B-Diffusers`：直接常駐 A100 GPU 全速推論。
   - `Wan2.1-T2V-14B` / `Wan2.1-I2V-14B`：在 40GB A100 上自動啟用 `enable_model_cpu_offload()` 與 VAE tiling，穩定生成不爆 VRAM。
4. **幀數規則 (`--num-frames`)**：Wan2.1 要求總幀數滿足 `4k + 1`（例如 `33` ≈ 2 秒、`49` ≈ 3 秒、`81` ≈ 5 秒，搭配 `16 fps`）。

## 模型選型建議（Colab A100）

| 模式 | Hugging Face Model ID | 建議解析度 | 說明 |
| :--- | :--- | :---: | :--- |
| **T2V（預設快速）** | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | `480p` | 權重較小、A100 上生成快速，最適合初次實測 |
| **T2V（旗艦畫質）** | `Wan-AI/Wan2.1-T2V-14B-Diffusers` | `480p` / `720p` | 最高畫質與動態細節，下載體積較大 |
| **I2V（圖生影片）** | `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` | `480p` | 輸入單張圖片生成動態影片（自動等比例縮放對齊） |
| **I2V（720P）** | `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` | `720p` | 高解析度圖生影片 |

## 使用方式（透過 `colab-cli` 在 Colab A100 執行）

### 方式 A：使用一鍵腳本 `run_on_colab_a100.ps1`（推薦）

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\VideoGeneration

# 1. 文生影片（預設使用 Wan2.1-T2V-1.3B, 480p, 49 幀約 3 秒）
.\run_on_colab_a100.ps1 -Mode t2v -Prompt "A cat and a dog baking a cake together in a sunlit cozy kitchen, cinematic"

# 2. 文生影片（使用 14B 旗艦模型 + 720p + 81 幀，完成後自動關機省點數）
.\run_on_colab_a100.ps1 -Mode t2v -Model "Wan-AI/Wan2.1-T2V-14B-Diffusers" -Resolution 720p -NumFrames 81 -StopAfterRun

# 3. 圖生影片（拿前面生成的柯基太空人圖片來動起來！）
.\run_on_colab_a100.ps1 -Mode i2v -ImagePath "..\diffuser_1_20261222\outputs\20261222_064027_sd-turbo_seed42.png" -Prompt "The cute corgi astronaut walks forward happily on the moon surface, slow cinematic camera pan"
```

### 方式 B：手動逐步以 `colab-cli` 執行

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\VideoGeneration

# 1. 建立 Colab A100 工作階段
colab new --gpu A100 --high-mem -s wan21-a100

# 2. 安裝額外套件
colab install -s wan21-a100 ftfy imageio imageio-ffmpeg sentencepiece

# 3. 上傳程式
colab upload -s wan21-a100 t2v_wan21.py /content/t2v_wan21.py

# 4. 在遠端 A100 執行生成
"import subprocess, sys; subprocess.run([sys.executable, '/content/t2v_wan21.py', '--num-frames', '49', '--steps', '30'], check=True)" | colab exec -s wan21-a100 --timeout 1800

# 5. 下載輸出 MP4（依實際輸出檔名替換）
colab download -s wan21-a100 /content/outputs/<檔名>.mp4 .\outputs\<檔名>.mp4

# 6. 使用完畢立即釋放 A100（A100 算力扣點速率較 T4 高，務必記得關閉！）
colab stop -s wan21-a100
```

> **算力提醒**：Colab A100 的算力點數消耗速率明顯高於 T4，測試完畢請務必執行 `colab stop -s wan21-a100`（或在腳本加上 `-StopAfterRun`）釋放執行階段。
