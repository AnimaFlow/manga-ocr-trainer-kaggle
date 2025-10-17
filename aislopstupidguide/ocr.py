import re
from pathlib import Path

import jaconv
import torch
from PIL import Image
from loguru import logger
from transformers import ViTImageProcessor, AutoTokenizer, VisionEncoderDecoderModel, GenerationMixin


class MangaOcrModel(VisionEncoderDecoderModel, GenerationMixin):
    pass

class MangaOcr:
    def __init__(self, pretrained_model_name_or_path=None, force_cpu=False):
        # Default to local trained model if available
        if pretrained_model_name_or_path is None:
            from envpath.env import TRAIN_ROOT
            local_model = TRAIN_ROOT / "final_model"
            if local_model.exists():
                pretrained_model_name_or_path = str(local_model)
                logger.info(f"Using local trained model from {pretrained_model_name_or_path}")
            else:
                pretrained_model_name_or_path = "riqalter/manga-ocr-deit-tiny"
                logger.warning(f"Local model not found, falling back to {pretrained_model_name_or_path}")
        
        logger.info(f"Loading OCR model from {pretrained_model_name_or_path}")
        self.processor = ViTImageProcessor.from_pretrained(pretrained_model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)
        self.model = MangaOcrModel.from_pretrained(pretrained_model_name_or_path)

        # Set special tokens for generation
        if self.tokenizer.bos_token_id is None:
            if self.tokenizer.cls_token_id is not None:
                self.tokenizer.bos_token_id = self.tokenizer.cls_token_id
            else:
                self.tokenizer.bos_token_id = 0
        if self.tokenizer.eos_token_id is None:
            self.tokenizer.eos_token_id = self.tokenizer.sep_token_id

        # Set decoder_start_token_id for generation
        if self.tokenizer.bos_token_id is not None:
            self.model.config.decoder_start_token_id = self.tokenizer.bos_token_id
        else:
            self.model.config.decoder_start_token_id = self.tokenizer.cls_token_id

        # Also set bos_token_id and eos_token_id on model config
        self.model.config.bos_token_id = self.tokenizer.bos_token_id
        self.model.config.eos_token_id = self.tokenizer.eos_token_id

        # Also set on decoder config
        self.model.decoder.config.bos_token_id = self.tokenizer.bos_token_id
        self.model.decoder.config.eos_token_id = self.tokenizer.eos_token_id

        if not force_cpu and torch.cuda.is_available():
            logger.info("Using CUDA")
            self.model.cuda()
        elif not force_cpu and torch.backends.mps.is_available():
            logger.info("Using MPS")
            self.model.to("mps")
        else:
            logger.info("Using CPU")

        example_path = Path(__file__).parent / "assets/example.jpg"
        if not example_path.is_file():
            raise FileNotFoundError(f"Missing example image {example_path}")
        self(example_path)

        logger.info("OCR ready")

    def __call__(self, img_or_path):
        if isinstance(img_or_path, str) or isinstance(img_or_path, Path):
            img = Image.open(img_or_path)
        elif isinstance(img_or_path, Image.Image):
            img = img_or_path
        else:
            raise ValueError(f"img_or_path must be a path or PIL.Image, instead got: {img_or_path}")

        img = img.convert("L").convert("RGB")

        x = self._preprocess(img)
        x = self.generate_with_proper_config(x, max_length=300)
        x = self.tokenizer.decode(x, skip_special_tokens=True)
        x = post_process(x)
        return x

    def _preprocess(self, img):
        pixel_values = self.processor(img, return_tensors="pt").pixel_values
        return pixel_values.squeeze()
    
    def generate_with_proper_config(self, pixel_values, max_length=300):
        """Generate text with proper configuration to avoid repetition and garbage output"""
        return self.model.generate(
            pixel_values[None].to(self.model.device),
            max_length=max_length,
            decoder_start_token_id=self.tokenizer.bos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,  # Penalize repetition
            temperature=1.0,
        )[0].cpu()


def post_process(text):
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda x: (x.end() - x.start()) * ".", text)
    text = jaconv.h2z(text, ascii=True, digit=True)

    return text
