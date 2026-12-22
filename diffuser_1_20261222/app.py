"""
Hugging Face Diffusers + Gradio 互動式文生圖 Web 應用程式 (diffuser_1_20261222)

啟動方式：
    python app.py
    python app.py --port 7860 --inbrowser
"""

from __future__ import annotations

import argparse
from typing import Tuple

import gradio as gr

from pipeline import DEFAULT_MODEL_ID, MODEL_PRESETS, TextToImageEngine

engine = TextToImageEngine()


def on_model_change(model_id: str) -> Tuple[int, float, str]:
    """切換模型時自動套用建議的推論步數、CFG 強度與說明文字。"""
    preset = MODEL_PRESETS[model_id]
    return preset.default_steps, preset.default_guidance, f"**模型說明**：{preset.description}"


def generate_image(
    prompt: str,
    negative_prompt: str,
    model_id: str,
    steps: int,
    guidance_scale: float,
    width: int,
    height: int,
    seed: int,
    progress=gr.Progress(track_tqdm=True),
):
    """Gradio 按鈕回呼：呼叫 Diffusers Pipeline 生成圖片。"""
    if not prompt or not prompt.strip():
        raise gr.Error("請先輸入正向提示詞 (Prompt)！")

    progress(0.1, desc=f"載入模型 {model_id}（首次執行需下載權重）...")
    try:
        image, saved_path, used_seed, elapsed = engine.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            model_id=model_id,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            width=int(width),
            height=int(height),
            seed=int(seed),
            save_output=True,
        )
    except Exception as exc:
        raise gr.Error(f"生成失敗：{exc}") from exc

    info = (
        f"### 生成完成\n"
        f"- **模型**：`{model_id}`\n"
        f"- **耗時**：`{elapsed:.2f}` 秒\n"
        f"- **Seed**：`{used_seed}`（固定此數值可重現相同構圖）\n"
        f"- **解析度**：`{int(width)} x {int(height)}`\n"
        f"- **存檔路徑**：`{saved_path}`"
    )
    return image, info


def build_ui() -> gr.Blocks:
    default_preset = MODEL_PRESETS[DEFAULT_MODEL_ID]
    model_choices = [(preset.label, preset.model_id) for preset in MODEL_PRESETS.values()]

    with gr.Blocks(title="diffuser_1_20261222 - Hugging Face Diffusers 生成式 AI 示範") as demo:
        gr.Markdown(
            f"""
            # diffuser_1_20261222 — Hugging Face Diffusers 文生圖應用程式
            使用 Hugging Face `diffusers` (`AutoPipelineForText2Image`) 打造的本地生成式 AI 繪圖示範。

            **偵測到的推論環境**：`{engine.device_summary()}`
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value=DEFAULT_MODEL_ID,
                    label="選擇擴散模型 (Hugging Face Model ID)",
                )
                model_desc = gr.Markdown(f"**模型說明**：{default_preset.description}")

                prompt_input = gr.Textbox(
                    label="正向提示詞 (Prompt)",
                    placeholder="例如：a cute corgi astronaut walking on the moon, cinematic lighting, digital art",
                    lines=3,
                )

                with gr.Accordion("進階生成參數", open=True):
                    negative_prompt_input = gr.Textbox(
                        label="負向提示詞 (Negative Prompt，僅在 Guidance Scale > 1.0 時生效)",
                        placeholder="例如：blurry, low quality, distorted, watermark",
                        lines=2,
                    )
                    with gr.Row():
                        steps_slider = gr.Slider(
                            minimum=1,
                            maximum=50,
                            step=1,
                            value=default_preset.default_steps,
                            label="推論步數 (Inference Steps)",
                        )
                        guidance_slider = gr.Slider(
                            minimum=0.0,
                            maximum=15.0,
                            step=0.5,
                            value=default_preset.default_guidance,
                            label="提示詞導引強度 (Guidance Scale / CFG)",
                        )
                    with gr.Row():
                        width_slider = gr.Slider(
                            minimum=256,
                            maximum=768,
                            step=64,
                            value=default_preset.default_width,
                            label="寬度 (Width)",
                        )
                        height_slider = gr.Slider(
                            minimum=256,
                            maximum=768,
                            step=64,
                            value=default_preset.default_height,
                            label="高度 (Height)",
                        )
                    seed_input = gr.Number(
                        value=-1,
                        precision=0,
                        label="隨機種子 (Seed，-1 表示每次隨機)",
                    )

                generate_btn = gr.Button("開始生成圖像", variant="primary", size="lg")

            with gr.Column(scale=5):
                output_image = gr.Image(label="生成結果", type="pil", height=512)
                output_info = gr.Markdown("尚未生成圖片，請輸入提示詞並點擊「開始生成圖像」。")

        gr.Examples(
            label="範例提示詞（點擊可直接套用）",
            examples=[
                ["a cute corgi astronaut walking on the moon, cinematic lighting, digital art"],
                ["Taipei 101 at sunset in cyberpunk neon style, futuristic city, highly detailed"],
                ["a cozy watercolor illustration of a cat sleeping in a sunlit coffee shop"],
                ["a magical floating island with waterfalls and glowing crystals, studio ghibli style"],
            ],
            inputs=[prompt_input],
        )

        model_dropdown.change(
            fn=on_model_change,
            inputs=[model_dropdown],
            outputs=[steps_slider, guidance_slider, model_desc],
        )

        generate_btn.click(
            fn=generate_image,
            inputs=[
                prompt_input,
                negative_prompt_input,
                model_dropdown,
                steps_slider,
                guidance_slider,
                width_slider,
                height_slider,
                seed_input,
            ],
            outputs=[output_image, output_info],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="啟動 diffuser_1_20261222 Gradio Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="監聽主機位址（預設 127.0.0.1）")
    parser.add_argument("--port", type=int, default=7860, help="監聽連接埠（預設 7860）")
    parser.add_argument("--inbrowser", action="store_true", help="啟動後自動開啟瀏覽器")
    parser.add_argument("--share", action="store_true", help="建立公開的 Gradio 暫時連結")
    args = parser.parse_args()

    demo = build_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=args.inbrowser,
        share=args.share,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
