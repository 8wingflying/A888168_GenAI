"""
Hugging Face Diffusers 文生圖核心模組 (diffuser_1_20261222)

封裝 AutoPipelineForText2Image，支援：
- 自動偵測裝置（CUDA GPU / Apple MPS / CPU）與精度
- 多模型預設切換（含適合 CPU 的快速模型 SD-Turbo）
- 隨機種子重現（Seed）與自動儲存生成結果
"""

from __future__ import annotations

import gc
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from diffusers import AutoPipelineForText2Image
from PIL import Image


@dataclass(frozen=True)
class ModelPreset:
    model_id: str
    label: str
    description: str
    default_steps: int
    default_guidance: float
    default_width: int = 512
    default_height: int = 512


MODEL_PRESETS: Dict[str, ModelPreset] = {
    "stabilityai/sd-turbo": ModelPreset(
        model_id="stabilityai/sd-turbo",
        label="SD-Turbo（推薦：1~4 步快速生圖，適合 CPU / 教學示範）",
        description="Stability AI 蒸餾快速模型，僅需 1~4 步即可生成圖像，Guidance Scale 建議設為 0.0。",
        default_steps=2,
        default_guidance=0.0,
        default_width=512,
        default_height=512,
    ),
    "segmind/tiny-sd": ModelPreset(
        model_id="segmind/tiny-sd",
        label="Tiny-SD（輕量版 SD，檔案較小約 1.1GB）",
        description="精簡版 Stable Diffusion，下載體積較小，適合記憶體有限的環境。",
        default_steps=15,
        default_guidance=7.5,
        default_width=512,
        default_height=512,
    ),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": ModelPreset(
        model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        label="Stable Diffusion v1.5（經典模型，建議搭配 GPU）",
        description="經典的開源文生圖模型，細節與社群相容性佳，建議在 GPU 上使用 20~30 步。",
        default_steps=25,
        default_guidance=7.5,
        default_width=512,
        default_height=512,
    ),
}

DEFAULT_MODEL_ID = "stabilityai/sd-turbo"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def detect_device_and_dtype() -> Tuple[str, torch.dtype]:
    """自動選擇最佳推論裝置與張量精度。"""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class TextToImageEngine:
    """管理 Hugging Face Diffusers Pipeline 的載入與圖像生成。"""

    def __init__(self, output_dir: Path = OUTPUT_DIR) -> None:
        self.device, self.dtype = detect_device_and_dtype()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._current_model_id: Optional[str] = None
        self._pipe = None

    @property
    def current_model_id(self) -> Optional[str]:
        return self._current_model_id

    def device_summary(self) -> str:
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            return f"CUDA GPU ({gpu_name}, dtype={self.dtype})"
        if self.device == "mps":
            return f"Apple Silicon MPS (dtype={self.dtype})"
        return f"CPU 模式 (dtype={self.dtype}) — 建議使用 SD-Turbo 搭配 1~4 步以加快速度"

    def load_model(self, model_id: str = DEFAULT_MODEL_ID):
        """延遲載入模型；若與目前載入模型相同則直接重複使用。"""
        if self._pipe is not None and self._current_model_id == model_id:
            return self._pipe

        # 釋放先前模型佔用的記憶體
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

        load_kwargs = {"torch_dtype": self.dtype}
        if self.dtype == torch.float16 and model_id == "stabilityai/sd-turbo":
            load_kwargs["variant"] = "fp16"

        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **load_kwargs)
        pipe = pipe.to(self.device)

        # 降低記憶體使用量
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        self._pipe = pipe
        self._current_model_id = model_id
        return self._pipe

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        model_id: str = DEFAULT_MODEL_ID,
        num_inference_steps: int = 2,
        guidance_scale: float = 0.0,
        width: int = 512,
        height: int = 512,
        seed: int = -1,
        save_output: bool = True,
    ) -> Tuple[Image.Image, Optional[Path], int, float]:
        """依據文字提示詞生成圖片，回傳 (PIL.Image, 檔案路徑, 使用的 seed, 耗時秒數)。"""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("請輸入正向提示詞 (Prompt)！")

        pipe = self.load_model(model_id)

        used_seed = random.randint(0, 2**32 - 1) if seed is None or int(seed) < 0 else int(seed)
        generator_device = self.device if self.device == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(used_seed)

        call_kwargs = {
            "prompt": clean_prompt,
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "width": int(width),
            "height": int(height),
            "generator": generator,
        }

        # 只有在啟用 CFG (guidance_scale > 1.0) 時傳入 negative_prompt，避免 SD-Turbo 警告
        if negative_prompt and negative_prompt.strip() and float(guidance_scale) > 1.0:
            call_kwargs["negative_prompt"] = negative_prompt.strip()

        start_time = time.perf_counter()
        result = pipe(**call_kwargs)
        elapsed = time.perf_counter() - start_time

        image: Image.Image = result.images[0]
        saved_path: Optional[Path] = None

        if save_output:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_model = model_id.split("/")[-1].replace(" ", "_")
            filename = f"{timestamp}_{safe_model}_seed{used_seed}.png"
            saved_path = self.output_dir / filename
            image.save(saved_path)

        return image, saved_path, used_seed, elapsed
