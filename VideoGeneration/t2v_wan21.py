"""
Wan2.1 文生影片 (Text-to-Video) 示範程式 — 適用 Google Colab A100 GPU

參考文件：
https://huggingface.co/docs/diffusers/using-diffusers/text-img2vid?popular+models=Wan2.1

使用範例（在 Colab A100 上執行）：
    # 快速測試（Wan2.1-T2V-1.3B，480P，約 3 秒 49 幀）
    python t2v_wan21.py --prompt "A cat and a dog baking a cake together in a sunlit cozy kitchen, cinematic lighting"

    # 高品質旗艦模型（Wan2.1-T2V-14B，720P，81 幀）
    python t2v_wan21.py --model Wan-AI/Wan2.1-T2V-14B-Diffusers --resolution 720p --num-frames 81 --prompt "..."
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from datetime import datetime
from pathlib import Path

import diffusers
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from transformers import UMT5EncoderModel

DEFAULT_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

DEFAULT_PROMPT = (
    "A cat and a dog baking a cake together in a kitchen. "
    "The cat is carefully measuring flour, while the dog is stirring the batter with a wooden spoon. "
    "The kitchen is cozy, with warm sunlight streaming through the window, cinematic 4k quality."
)

# 官方 Wan2.1 建議負向提示詞
DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)

# 官方建議解析度與對應 flow_shift（480P -> 3.0，720P -> 5.0）
RESOLUTION_PRESETS = {
    "480p": {"width": 832, "height": 480, "flow_shift": 3.0},
    "720p": {"width": 1280, "height": 720, "flow_shift": 5.0},
}


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    """diffusers >= 0.35 使用 dtype，舊版使用 torch_dtype。"""
    ver = tuple(int(x) for x in diffusers.__version__.split(".")[:2] if x.isdigit())
    if ver >= (0, 35):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def _system_ram_gb() -> float:
    """讀取本機系統記憶體總量（GB），於 Linux/Colab 用來判斷是否啟用分段低記憶體載入。"""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024 * 1024)
    except OSError:
        pass
    return 64.0


def _validate_num_frames(num_frames: int) -> int:
    """Wan2.1 要求總幀數滿足 4k + 1（例如 33、49、65、81）。"""
    if num_frames < 5 or (num_frames - 1) % 4 != 0:
        raise ValueError(
            f"Wan2.1 的 --num-frames 必須滿足 4k + 1（例如 33, 49, 65, 81），目前輸入為 {num_frames}。"
        )
    return num_frames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wan2.1 Text-to-Video (Diffusers) — 專為 Colab A100 GPU 設計"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=(
            f"Hugging Face 模型 ID（預設：{DEFAULT_MODEL_ID}；"
            "旗艦版可選 Wan-AI/Wan2.1-T2V-14B-Diffusers）"
        ),
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="正向文字提示詞")
    parser.add_argument(
        "--negative-prompt",
        default=DEFAULT_NEGATIVE_PROMPT,
        help="負向文字提示詞（預設為 Wan2.1 官方建議）",
    )
    parser.add_argument(
        "--resolution",
        choices=list(RESOLUTION_PRESETS.keys()),
        default="480p",
        help="輸出解析度預設：480p (832x480, flow_shift=3.0) 或 720p (1280x720, flow_shift=5.0)",
    )
    parser.add_argument("--width", type=int, default=None, help="自訂寬度（覆蓋 resolution 預設）")
    parser.add_argument("--height", type=int, default=None, help="自訂高度（覆蓋 resolution 預設）")
    parser.add_argument(
        "--flow-shift",
        type=float,
        default=None,
        help="UniPCMultistepScheduler flow_shift（預設依解析度自動套用 3.0 或 5.0）",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=49,
        help="生成幀數，須為 4k+1（49≈3秒、81≈5秒，預設 49 以利快速示範）",
    )
    parser.add_argument("--steps", type=int, default=30, help="去噪推論步數（預設 30，官方最高 50）")
    parser.add_argument("--guidance-scale", type=float, default=5.0, help="CFG 導引強度（預設 5.0）")
    parser.add_argument("--fps", type=int, default=16, help="輸出影片 FPS（Wan2.1 建議 16）")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子（-1 代表每次隨機）")
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="強制啟用 enable_model_cpu_offload() 以節省 VRAM（14B 模型於 40GB GPU 會自動啟用）",
    )
    parser.add_argument(
        "--staged-load",
        action="store_true",
        help="分段載入：先載入 UMT5 編碼提示詞並釋放記憶體，再載入 DiT+VAE（系統 RAM < 24GB 自動啟用）",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="輸出 MP4 路徑（未指定時自動存於 outputs/ 目錄）",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    _validate_num_frames(args.num_frames)

    if not torch.cuda.is_available():
        print("[錯誤] 未偵測到 CUDA GPU！Wan2.1 影片生成需要 GPU（建議 Google Colab A100）。")
        return 1

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major, _ = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16

    preset = RESOLUTION_PRESETS[args.resolution]
    width = args.width if args.width is not None else preset["width"]
    height = args.height if args.height is not None else preset["height"]
    flow_shift = args.flow_shift if args.flow_shift is not None else preset["flow_shift"]

    # 系統 RAM < 24GB（如 Colab Standard T4 的 12.7GB）時自動啟用分段載入，避免 UMT5+DiT 同時佔滿 CPU RAM
    sys_ram_gb = _system_ram_gb()
    use_staged_load = args.staged_load or (sys_ram_gb < 24.0)
    is_14b = "14B" in args.model
    use_cpu_offload = args.cpu_offload or (is_14b and total_vram_gb < 60.0)
    if use_staged_load and not is_14b:
        # 分段載入釋放 UMT5 後，1.3B DiT + VAE 僅約 3.1GB，可直接全速常駐 GPU
        use_cpu_offload = False

    print("=== Wan2.1 Text-to-Video (Colab GPU) ===")
    print(
        f"[GPU] {gpu_name} ({total_vram_gb:.1f} GB VRAM) | "
        f"RAM={sys_ram_gb:.1f} GB | dtype={compute_dtype}"
    )
    print(f"[模型] {args.model} | staged_load={use_staged_load} | cpu_offload={use_cpu_offload}")
    print(
        f"[參數] {width}x{height}, frames={args.num_frames}, steps={args.steps}, "
        f"guidance={args.guidance_scale}, flow_shift={flow_shift}, fps={args.fps}, seed={args.seed}"
    )

    load_start = time.perf_counter()
    prompt_embeds = None
    negative_prompt_embeds = None

    if use_staged_load:
        print("[分段載入 1/2] 載入 UMT5 Text Encoder 至 GPU 並編碼提示詞...")
        text_encoder = UMT5EncoderModel.from_pretrained(
            args.model,
            subfolder="text_encoder",
            device_map="auto",
            dtype=compute_dtype,
        )
        text_pipe = WanPipeline.from_pretrained(
            args.model,
            text_encoder=text_encoder,
            transformer=None,
            vae=None,
            **_dtype_kwarg(compute_dtype),
        )
        with torch.no_grad():
            prompt_embeds, negative_prompt_embeds = text_pipe.encode_prompt(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                do_classifier_free_guidance=args.guidance_scale > 1.0,
                max_sequence_length=512,
                device="cpu",
                dtype=compute_dtype,
            )
        del text_pipe, text_encoder
        gc.collect()
        torch.cuda.empty_cache()
        print("[分段載入 2/2] 已釋放 Text Encoder，開始載入 VAE (fp32) 與 DiT Transformer...")

        vae = AutoencoderKLWan.from_pretrained(
            args.model,
            subfolder="vae",
            **_dtype_kwarg(torch.float32),
        )
        pipe = WanPipeline.from_pretrained(
            args.model,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            **_dtype_kwarg(compute_dtype),
        )
    else:
        # 1. 依官方建議以 float32 載入 AutoencoderKLWan，維持最佳影片解碼畫質
        vae = AutoencoderKLWan.from_pretrained(
            args.model,
            subfolder="vae",
            **_dtype_kwarg(torch.float32),
        )

        # 2. 載入 WanPipeline（A100 原生支援 bfloat16）
        pipe = WanPipeline.from_pretrained(
            args.model,
            vae=vae,
            **_dtype_kwarg(compute_dtype),
        )

    # 3. 設定官方推薦的 UniPCMultistepScheduler 與 flow_shift
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config,
        flow_shift=flow_shift,
    )

    if use_cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    print(f"[載入完成] 耗時 {time.perf_counter() - load_start:.2f} 秒")

    # 4. 設定隨機種子並開始生成影片幀
    used_seed = torch.seed() % (2**32) if args.seed < 0 else args.seed
    generator = torch.Generator(device="cuda").manual_seed(used_seed)

    pipe_kwargs = {
        "height": height,
        "width": width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "generator": generator,
    }
    if use_staged_load:
        exec_dev = "cuda" if not use_cpu_offload else "cpu"
        pipe_kwargs["prompt_embeds"] = prompt_embeds.to(exec_dev)
        if negative_prompt_embeds is not None:
            pipe_kwargs["negative_prompt_embeds"] = negative_prompt_embeds.to(exec_dev)
    else:
        pipe_kwargs["prompt"] = args.prompt
        pipe_kwargs["negative_prompt"] = args.negative_prompt

    gen_start = time.perf_counter()
    frames = pipe(**pipe_kwargs).frames[0]
    elapsed = time.perf_counter() - gen_start

    # 5. 匯出 MP4 影片
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(__file__).resolve().parent / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_tag = args.model.split("/")[-1].lower()
        output_path = out_dir / f"{ts}_{model_tag}_{args.resolution}_seed{used_seed}.mp4"

    export_to_video(frames, str(output_path), fps=args.fps)

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"[完成] 推論耗時：{elapsed:.2f} 秒 | Seed：{used_seed} | 峰值 VRAM：{peak_vram_gb:.2f} GB")
    print(f"SAVED_VIDEO={output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
