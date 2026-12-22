"""
命令列 (CLI) 文生圖示範腳本 (diffuser_1_20261222)

使用範例：
    python generate.py "a cute corgi astronaut on the moon, digital art"
    python generate.py "taipei 101 at sunset, cyberpunk style" --steps 4 --seed 42
    python generate.py --list-models
"""

from __future__ import annotations

import argparse
import sys

from pipeline import DEFAULT_MODEL_ID, MODEL_PRESETS, TextToImageEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="diffuser_1_20261222 - Hugging Face Diffusers 命令列文生圖工具"
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="要生成圖片的英文或中文提示詞（英文效果通常較佳）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face 模型 ID（預設：{DEFAULT_MODEL_ID}）",
    )
    parser.add_argument(
        "--negative-prompt",
        default="",
        help="負向提示詞（僅在 guidance-scale > 1.0 時生效）",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="推論步數（未指定時會依模型預設自動套用）",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="CFG 導引強度（SD-Turbo 建議 0.0，一般 SD 建議 7.5）",
    )
    parser.add_argument("--width", type=int, default=512, help="圖片寬度（需為 8 的倍數，預設 512）")
    parser.add_argument("--height", type=int, default=512, help="圖片高度（需為 8 的倍數，預設 512）")
    parser.add_argument("--seed", type=int, default=-1, help="隨機種子（-1 代表每次隨機）")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="列出內建推薦模型清單後結束",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_models:
        print("=== 內建推薦模型 ===")
        for preset in MODEL_PRESETS.values():
            print(f"- {preset.model_id}")
            print(f"  說明：{preset.description}")
            print(
                f"  建議參數：steps={preset.default_steps}, guidance_scale={preset.default_guidance}"
            )
        return 0

    if not args.prompt:
        parser.print_help()
        print("\n錯誤：請提供提示詞 (prompt)，或加上 --list-models 查看模型清單。")
        return 1

    preset = MODEL_PRESETS.get(args.model)
    steps = args.steps if args.steps is not None else (preset.default_steps if preset else 4)
    guidance = (
        args.guidance_scale
        if args.guidance_scale is not None
        else (preset.default_guidance if preset else 0.0)
    )

    engine = TextToImageEngine()
    print(f"[裝置資訊] {engine.device_summary()}")
    print(f"[載入模型] {args.model}（首次執行會自動從 Hugging Face 下載權重）...")
    print(
        f"[生成參數] steps={steps}, guidance={guidance}, size={args.width}x{args.height}, seed={args.seed}"
    )

    _, saved_path, used_seed, elapsed = engine.generate(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        model_id=args.model,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=args.width,
        height=args.height,
        seed=args.seed,
        save_output=True,
    )

    print(f"[完成] 耗時 {elapsed:.2f} 秒 | Seed: {used_seed}")
    print(f"[輸出檔案] {saved_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
