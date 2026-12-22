# Wan2.1 影片生成（VideoGeneration）完整執行指令與除錯紀錄

本文件完整記錄 2026/12/22 參考 Hugging Face Diffusers 官方 [Wan2.1 Text/Image-to-Video 指南](https://huggingface.co/docs/diffusers/using-diffusers/text-img2vid?popular+models=Wan2.1)，建立 `VideoGeneration` 專案、透過 `colab-cli` 調度雲端 GPU，以及過程中遭遇的各項錯誤、排查指令與修復方案。

---

## 一、建立專案前：檢查 Diffusers Wan2.1 API 簽名

於本機環境（`diffusers 0.43.0`）確認 `WanPipeline` 與 `WanImageToVideoPipeline` 的真實呼叫參數：

```powershell
python -c "import inspect; from diffusers import AutoencoderKLWan, WanPipeline, WanImageToVideoPipeline, UniPCMultistepScheduler; print('WanPipeline.__call__:', inspect.signature(WanPipeline.__call__)); print('WanI2V.__call__:', inspect.signature(WanImageToVideoPipeline.__call__))"
```

**關鍵規格確認**：
- 支援 `prompt_embeds` / `negative_prompt_embeds`（後續用來實作分段低記憶體載入的關鍵）。
- 預設 `height=480, width=832, num_frames=81, num_inference_steps=50, guidance_scale=5.0`。
- 官方建議：`AutoencoderKLWan` 以 `torch.float32` 載入維持畫質、DiT 主模型以 `bfloat16`（Ampere+）或 `float16`（T4）推論，並搭配 `UniPCMultistepScheduler`（480P 設 `flow_shift=3.0`、720P 設 `flow_shift=5.0`）。

---

## 二、建立專案檔案與靜態驗證

於 `D:\Project_20261222\生成式AI應用程式開發\VideoGeneration\` 建立：
- `t2v_wan21.py`（Wan2.1 文生影片）
- `i2v_wan21.py`（Wan2.1 圖生影片）
- `run_on_colab_a100.ps1`（Colab GPU 一鍵自動化腳本）
- `requirements.txt` 與 `README.md`

### 靜態語法、CLI 參數與圖片縮放邏輯驗證

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\VideoGeneration

# 1. Python 語法編譯檢查
python -m py_compile t2v_wan21.py i2v_wan21.py

# 2. CLI 參數說明檢查
python t2v_wan21.py --help
python i2v_wan21.py --help

# 3. PowerShell 腳本 AST 語法檢查
$errs = $null
[System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path 'run_on_colab_a100.ps1').Path, [ref]$null, [ref]$errs) | Out-Null
if ($errs.Count -gt 0) { $errs; exit 1 } else { Write-Output 'PowerShell AST parse OK: run_on_colab_a100.ps1' }

# 4. 驗證 Wan2.1 幀數規則 (4k+1) 與 I2V 等比例對齊縮放
python -c "import t2v_wan21, i2v_wan21; from PIL import Image; assert t2v_wan21._validate_num_frames(49) == 49; img, w, h = i2v_wan21.resize_for_wan_i2v(Image.new('RGB', (512, 512)), 480*832, 16); print('resize_for_wan_i2v 512x512 ->', w, h); assert w % 16 == 0 and h % 16 == 0"
# 輸出：resize_for_wan_i2v 512x512 -> 624 624
```

---

## 三、除錯紀錄 #1 & #2：執行腳本的遠端串流與 PowerShell 錯誤處理

在正式送往 Colab 前，先行修正了兩個實務上會導致腳本異常的細節：

### 問題 #1：`colab exec` 內直接呼叫 `subprocess.run()` 看不到子程序輸出
- **原因**：`colab exec` 是在遠端 Jupyter/IPython Kernel 中執行程式碼；IPython 只會把 Python 層 `sys.stdout` 轉發至 ZMQ IOPub，若直接呼叫 `subprocess.run(cmd)`，子程序輸出寫入 OS 檔案描述符 `fd 1` 不會即時回傳到本機終端機，會導致遺失進度條與 `SAVED_VIDEO=` 路徑；另外在 IPython 內呼叫 `sys.exit()` 也會引發不必要的 `SystemExit` 警告。
- **解法**：在 `run_on_colab_a100.ps1` 改用 `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)` 逐行讀取並 `print(line, end="", flush=True)`，失敗時改以 `raise RuntimeError(...)` 回報。

### 問題 #2：PowerShell 5.1 中 `$ErrorActionPreference = "Stop"` 搭配 `2>&1` 提早中斷
- **原因**：當原生指令（例如 `colab status -s wan21-a100` 查無工作階段）將訊息寫入 `stderr` 且加上 `2>&1` 時，Windows PowerShell 5.1 會將其視為 `ErrorRecord`，在 `Stop` 模式下直接中斷腳本，無法進入 `if ($LASTEXITCODE -ne 0)` 分支自動建立新工作階段。
- **解法**：改設 `$ErrorActionPreference = "Continue"`，並於每個 `colab` 指令執行後明確檢查 `$LASTEXITCODE`。

---

## 四、除錯紀錄 #3：Colab A100 / L4 / G4 均回傳 `HTTP 503`

### 1. 首次申請 `A100 --high-mem` 失敗

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\VideoGeneration
.\run_on_colab_a100.ps1 -Mode t2v -Resolution 480p -NumFrames 49 -Steps 30 -Seed 42 -StopAfterRun
```

**錯誤輸出（重試約 3 分 19 秒後失敗）**：
```text
[colab] Backend returned HTTP 503 while allocating A100.
Otherwise, capacity for this runtime may be temporarily unavailable; wait and retry, try another accelerator or omit --high-mem, or check `colab sessions`.
```

### 2. 排查：移除 `--high-mem`、檢查 `colab.log` 並交叉測試多種 GPU

```powershell
# 嘗試 1：移除 --high-mem 申請標準 A100（同時將 run_on_colab_a100.ps1 改為預設不加 --high-mem 並新增 -Gpu 參數）
colab sessions
colab new --gpu A100 -s wan21-a100

# 檢視 colab-cli 底層 HTTP 除錯日誌
Get-Content "$env:USERPROFILE\.config\colab-cli\colab.log" -Tail 30

# 嘗試 2：測試 L4 GPU
colab new --gpu L4 -s wan21-l4

# 嘗試 3：測試 --public-api 參數申請 A100
colab --public-api new --gpu A100 -s wan21-a100

# 檢查帳號算力與可用 GPU 清單
colab sessions
colab usage

# 嘗試 4：測試 G4 GPU
colab new --gpu G4 -s wan21-g4
```

**從 `colab.log` 查得的關鍵證據**：
1. 帳號權限與餘額正常（並非資格問題）：
   ```json
   {
     "currentBalance": 1128.6951344637582,
     "consumptionRateHourly": 0.08,
     "assignmentsCount": 1,
     "eligibleGpus": ["G4", "A100", "L4", "T4"],
     "ineligibleGpus": ["H100"],
     "eligibleTpus": ["V6E1", "V5E1"]
   }
   ```
2. `GET /tun/m/assign?...&accelerator=A100|L4|G4` 皆回傳 `200 OK`，但隨後的 `POST /tun/m/assign` 皆於約 31 秒後回傳 `503 Service Unavailable`，確認為當下 Google Colab 高階 GPU 機台池暫時無空餘容量。

### 3. 改測 `T4`（15 GB VRAM）立即成功

```powershell
colab new --gpu T4 -s wan21-t4
colab status -s wan21-t4
```

**輸出（約 3 秒即就緒）**：
```text
[colab] Creating session 'wan21-t4'...
[colab] Session READY.
[wan21-t4] gpu-t4-s-euw4b0-2w5lpk07xf5f7 | Hardware: T4 | Shape: Standard | Variant: GPU | Status: IDLE
```

---

## 五、除錯紀錄 #4：Standard T4 上載入模型發生 `Exit code -9`（CPU RAM OOM）

### 1. 安裝遠端套件並執行首次 T4 測試

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\VideoGeneration

# 安裝 Wan2.1 所需套件並上傳腳本
colab install -s wan21-t4 ftfy imageio imageio-ffmpeg sentencepiece
colab upload -s wan21-t4 t2v_wan21.py /content/t2v_wan21.py

# 首次執行（標準載入 + --cpu-offload）
@'
import subprocess, sys
cmd = [
    sys.executable, "-u", "/content/t2v_wan21.py",
    "--model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "--resolution", "480p",
    "--num-frames", "33",
    "--steps", "20",
    "--guidance-scale", "5.0",
    "--seed", "42",
    "--cpu-offload",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"Exit code {ret}")
'@ | colab exec -s wan21-t4 --timeout 1200
```

### 2. 錯誤現象與根因分析
- **現象**：17 個模型檔下載完成（耗時 6 分鐘），載入 UMT5（242/242 權重）完畢後，於 `Loading checkpoint shards: 0/2` 載入 DiT 時行程被強制終止：
  ```text
  RuntimeError: Exit code -9
  ```
- **根因**：`Exit code -9` 為 Linux OOM Killer 送出的 `SIGKILL`。Colab Standard T4 雖有 `14.6 GB` VRAM，但**系統 CPU RAM 僅 `12.7 GB`**。呼叫 `WanPipeline.from_pretrained()` 時會先將所有元件載入 CPU RAM（UMT5-XXL 約 `11.3 GB` + DiT 1.3B 約 `2.6 GB` + VAE 約 `0.5 GB` ≈ `14.4 GB` > `12.7 GB`），還沒執行到 `pipe.enable_model_cpu_offload()` 就已爆 RAM。

### 3. 檢查 `WanPipeline` 原始碼以設計分段載入

```powershell
# 檢查 encode_prompt 介面
python -c "import inspect; from diffusers import WanPipeline; print(inspect.getsource(WanPipeline.encode_prompt))"

# 檢查 diffusers 支援的 device_map 與 _get_t5_prompt_embeds 實作
python -c "import inspect; from diffusers import WanPipeline; from diffusers.pipelines.pipeline_utils import SUPPORTED_DEVICE_MAP; print('SUPPORTED_DEVICE_MAP:', SUPPORTED_DEVICE_MAP); print(inspect.getsource(WanPipeline._get_t5_prompt_embeds))"
```

**關鍵發現**：
- `diffusers` 的 `SUPPORTED_DEVICE_MAP` 僅支援 `['balanced', 'cpu']`（不支援直接傳 `device_map="cuda"` 給 `WanPipeline`），但 `transformers.UMT5EncoderModel.from_pretrained(..., device_map="auto", dtype=compute_dtype)` 原生支援將權重逐片直接載入 GPU，幾乎不佔 CPU RAM！
- 同時發現舊版 `_dtype_kwarg` 用 `inspect.signature` 檢查 `**kwargs` 失效而觸發 `torch_dtype` 棄用警告，改以 `diffusers.__version__ >= (0, 35)` 判斷並改用 `dtype=`。
- 新增 `torch.cuda.get_device_capability(0)[0] >= 8` 判斷，確保 Ampere+（A100 / L4）用原生 `bfloat16`，Turing（T4, SM 7.5）用 Tensor Core `float16`。

### 4. 解法：於 `t2v_wan21.py` 實作分段低記憶體載入（`--staged-load`）
系統偵測 `/proc/meminfo` 的 `MemTotal < 24 GB` 時自動啟用：
1. **Stage 1**：單獨以 `UMT5EncoderModel.from_pretrained(..., device_map="auto")` + `WanPipeline.from_pretrained(..., transformer=None, vae=None)` 載入文字編碼器至 GPU，編碼出 `prompt_embeds` 與 `negative_prompt_embeds` 後移至 CPU，隨即 `del text_pipe, text_encoder; gc.collect(); torch.cuda.empty_cache()` 釋放全部 `11.3 GB`。
2. **Stage 2**：以 `text_encoder=None, tokenizer=None` 僅載入 `AutoencoderKLWan`（`fp32`）與 `DiT Transformer`（`fp16`），總體積僅約 `3.1 GB`，直接 `pipe.to("cuda")` 全速常駐 GPU 推論（完全不需 CPU offload）。

---

## 六、除錯紀錄 #5：OOM 後遠端 Kernel 斷線（`Connection was lost.`）

### 1. 錯誤現象
上傳新版 `t2v_wan21.py` 並立即執行時，因前一次 OOM 導致遠端 kernel WebSocket 異常，出現：

```text
RuntimeError: Connection was lost.
```

### 2. 排查與恢復指令

```powershell
# 1. 檢查工作階段是否仍存活
colab sessions
colab status -s wan21-t4

# 2. 重啟遠端 Jupyter Kernel 恢復乾淨連線
colab restart-kernel -s wan21-t4

# 3. 確認先前下載的 Wan2.1 權重仍快取於遠端磁碟（免重載 6 分鐘）
"import os; print('cached:', os.listdir('/root/.cache/huggingface/hub') if os.path.exists('/root/.cache/huggingface/hub') else None)" | colab exec -s wan21-t4 --timeout 60
# 輸出：cached: ['blobs', 'CACHEDIR.TAG', '.locks', 'models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers']
```

---

## 七、最終成功執行、下載影片與釋放 GPU

### 1. 執行分段載入版 `t2v_wan21.py`（改設 `--timeout 0` 不限時）

```powershell
@'
import subprocess, sys
cmd = [
    sys.executable, "-u", "/content/t2v_wan21.py",
    "--model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "--resolution", "480p",
    "--num-frames", "33",
    "--steps", "20",
    "--guidance-scale", "5.0",
    "--seed", "42",
]
print("[Colab T4] Running staged Wan2.1 T2V:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"Exit code {ret}")
'@ | colab exec -s wan21-t4 --timeout 0
```

### 2. 實測輸出摘要

```text
=== Wan2.1 Text-to-Video (Colab GPU) ===
[GPU] Tesla T4 (14.6 GB VRAM) | RAM=12.7 GB | dtype=torch.float16
[模型] Wan-AI/Wan2.1-T2V-1.3B-Diffusers | staged_load=True | cpu_offload=False
[參數] 832x480, frames=33, steps=20, guidance=5.0, flow_shift=3.0, fps=16, seed=42
[分段載入 1/2] 載入 UMT5 Text Encoder 至 GPU 並編碼提示詞...
[分段載入 2/2] 已釋放 Text Encoder，開始載入 VAE (fp32) 與 DiT Transformer...
[載入完成] 耗時 126.84 秒
20/20 [04:02<00:00, 12.15s/it]
[完成] 推論耗時：312.56 秒 | Seed：42 | 峰值 VRAM：12.59 GB
SAVED_VIDEO=/content/outputs/20261222_080506_wan2.1-t2v-1.3b-diffusers_480p_seed42.mp4
```

### 3. 下載 MP4 回本機並釋放 Colab GPU

```powershell
# 建立本機輸出目錄並下載影片
New-Item -ItemType Directory -Path 'D:\Project_20261222\生成式AI應用程式開發\VideoGeneration\outputs' -Force | Out-Null
colab download -s wan21-t4 /content/outputs/20261222_080506_wan2.1-t2v-1.3b-diffusers_480p_seed42.mp4 'D:\Project_20261222\生成式AI應用程式開發\VideoGeneration\outputs\20261222_080506_wan2.1-t2v-1.3b-diffusers_480p_seed42.mp4'

# 立即終止工作階段停止扣點
colab stop -s wan21-t4
```

**最終成果驗證**：
- 檔案：`VideoGeneration\outputs\20261222_080506_wan2.1-t2v-1.3b-diffusers_480p_seed42.mp4`（`135,608 bytes`）
- 抽幀檢查：480P 畫質清晰連貫，呈現陽光廚房中貓咪與狗狗一起攪拌麵粉的動態影片。

---

## 八、經驗總結與日後切換 A100 建議

| 問題類型 | 症狀 | 最佳解方 |
| :--- | :--- | :--- |
| Colab GPU 503 | `POST /tun/m/assign` 回傳 `503` | 查 `colab.log` 確認機台容量；省略 `--high-mem` 或於離峰時段重試 A100，或降級用 `T4`（搭配分段載入跑 1.3B） |
| CPU RAM OOM (`Exit code -9`) | 載入 UMT5 + DiT 時行程被殺 | 使用 `t2v_wan21.py` 內建的 `--staged-load`（`RAM < 24GB` 自動啟用），先編碼文字再釋放 UMT5 |
| `colab exec` 漏輸出 / 逾時 | 子程序輸出消失或 30 秒逾時 | 透過 `Popen(..., PIPE)` 逐行 `print(..., flush=True)`，並加上 `--timeout 0` 或 `--timeout 1800` |
| OOM 後斷線 | `RuntimeError: Connection was lost.` | 先執行 `colab restart-kernel -s <session>` 重啟核心，磁碟上的 HF 快取仍可重複利用 |

日後當 Colab **A100** 有空餘容量時，只需執行原本的單行指令即可在 A100 上以 `bfloat16` 全速執行（480P / 720P / 14B 皆適用）：

```powershell
cd D:\Project_20261222\生成式AI應用程式開發\VideoGeneration
.\run_on_colab_a100.ps1 -Mode t2v -Gpu A100 -Resolution 480p -NumFrames 49 -Steps 30 -StopAfterRun
```
