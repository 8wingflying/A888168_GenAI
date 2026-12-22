"""
Wan2.1 圖生影片 (Image-to-Video) 示範程式 — 適用 Google Colab A100 GPU

參考文件：
https://huggingface.co/docs/diffusers/using-diffusers/text-img2vid?popular+models=Wan2.1

使用範例（在 Colab A100 上執行）：
    # 使用官方範例圖片（預設）
    python i2v_wan21.py --prompt "A cinematic shot of an astronaut walking on Mars, dust floating in the air"

    # 使用本機或上傳的圖片
    python i2v_wan21.py --image /content/corgi.png --prompt "The cute corgi astronaut gently waves its paw and walks forward on the moon"
"""

from __future__ import annotations

import argparse
import inspect
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_image
from transformers import CLIPVisionModel

DEFAULT_MODEL_ID = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
DEFAULT_IMAGE_URL = (
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
)
DEFAULT_PROMPT = (
    "A cinematic shot of an astronaut slowly walking forward, gentle camera movement, "
    "subtle dust particles floating in the sunlight, realistic motion, high detail."
)
DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)

RESOLUTION_CONFIG = {
    "480p": {"max_area": 480 * 832, "flow_shift": 3.0},
    "720p": {"max_area": 720 * 1280, "flow_shift": 5.0},
}


def _dtype_kwarg(loader_fn, dtype: torch.dtype) -> dict:
    params = inspect.signature(loader_fn).parameters
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def _validate_num_frames(num_frames: int) -> int:
    if num_frames < 5 or (num_frames - 1) % 4 != 0:
        raise ValueError(
            f"Wan2.1 的 --num-frames 必須滿足 4k + 1（例如 33, 49, 65, 81），目前輸入為 {num_frames}。"
        )
    return num_frames


def resize_for_wan_i2v(image, max_area: int, mod_value: int):
    """依 Wan2.1 官方公式保持長寬比縮放輸入圖片，並對齊 patch/VAE 倍數。"""
    aspect_ratio = image.height / image.width
    height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
    width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
    height = max(mod_value, int(height))
    width = max(mod_value, int(width))
    return image.resize((width, height)), width, height


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wan2.1 Image-to-Video (Diffusers) — 專為 Colab A100 GPU 設計"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=(
            f"Hugging Face I2V 模型 ID（預設：{DEFAULT_MODEL_ID}；"
            "720P 可選 Wan-AI/Wan2.1-I2V-14B-720P-Diffusers）"
        ),
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE_URL,
        help="輸入圖片本機路徑或 URL（預設使用 Hugging Face 官方範例圖）",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="動態描述正向提示詞")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, help="負向提示詞")
    parser.add_argument(
        "--resolution",
        choices=list(RESOLUTION_CONFIG.keys()),
        default="480p",
        help="目標面積上限：480p (480x832) 或 720p (720x1280)",
    )
    parser.add_argument("--num-frames", type=int, default=49, help="生成幀數（須為 4k+1，預設 49）")
    parser.add_argument("--steps", type=int, default=30, help="去噪推論步數（預設 30）")
    parser.add_argument("--guidance-scale", type=float, default=5.0, help="CFG 導引強度（預設 5.0）")
    parser.add_argument("--fps", type=int, default=16, help="輸出影片 FPS（預設 16）")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子（-1 代表每次隨機）")
    parser.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="關閉 CPU offload（僅建議在 A100 80GB 上使用）",
    )
    parser.add_argument("--output", default=None, help="輸出 MP4 路徑（未指定時存於 outputs/）")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    _validate_num_frames(args.num_frames)

    if not torch.cuda.is_available():
        print("[錯誤] 未偵測到 CUDA GPU！Wan2.1 I2V 需要高 VRAM GPU（建議 Google Colab A100）。")
        return 1

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_cpu_offload = (not args.no_cpu_offload) and (total_vram_gb < 60.0)

    res_cfg = RESOLUTION_CONFIG[args.resolution]
    flow_shift = res_cfg["flow_shift"]

    print("=== Wan2.1 Image-to-Video (Colab A100) ===")
    print(f"[GPU] {gpu_name} ({total_vram_gb:.1f} GB VRAM) | dtype={compute_dtype}")
    print(f"[模型] {args.model} | cpu_offload={use_cpu_offload}")
    print(f"[輸入圖片] {args.image}")

    load_start = time.perf_counter()

    # 1. 依官方建議以 float32 載入 image_encoder 與 VAE
    image_encoder = CLIPVisionModel.from_pretrained(
        args.model,
        subfolder="image_encoder",
        **_dtype_kwarg(CLIPVisionModel.from_pretrained, torch.float32),
    )
    vae = AutoencoderKLWan.from_pretrained(
        args.model,
        subfolder="vae",
        **_dtype_kwarg(AutoencoderKLWan.from_pretrained, torch.float32),
    )

    # 2. 載入 WanImageToVideoPipeline
    pipe = WanImageToVideoPipeline.from_pretrained(
        args.model,
        vae=vae,
        image_encoder=image_encoder,
        **_dtype_kwarg(WanImageToVideoPipeline.from_pretrained, compute_dtype),
    )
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

    # 3. 讀取並依官方規則等比例縮放輸入圖
    raw_image = load_image(args.image)
    mod_value = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    image, width, height = resize_for_wan_i2v(raw_image, res_cfg["max_area"], mod_value)
    print(f"[圖片調整] 原始 {raw_image.size} -> 推論尺寸 {width}x{height} (mod={mod_value})")

    used_seed = torch.seed() % (2**32) if args.seed < 0 else args.seed
    generator = torch.Generator(device="cuda").manual_seed(used_seed)

    gen_start = time.perf_counter()
    frames = pipe(
        image=image,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=height,
        width=width,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    ).frames[0]
    elapsed = time.perf_counter() - gen_start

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
