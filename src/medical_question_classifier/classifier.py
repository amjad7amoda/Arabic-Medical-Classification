"""Inference using the three fine-tuned checkpoints and the original preprocessing."""

from dataclasses import dataclass
from pathlib import Path
import re
from threading import Lock


LABELS = (
    "أمراض العيون",
    "الأمراض الجلدية",
    "الطب العام",
    "أمراض نسائية",
    "أمراض الغدد الصماء",
    "أمراض الأطفال",
    "ارتفاع ضغط الدم",
    "صحة الأسنان",
    "أمراض الدم",
    "أمراض الجهاز التنفسي",
)
MAX_TEXT_LENGTH = 2000
MAX_TOKENS = 160


@dataclass(frozen=True)
class ModelSpec:
    repository: str

    @property
    def tag(self) -> str:
        return self.repository.rsplit("/", 1)[-1]


MODELS = (
    ModelSpec("aubmindlab/bert-base-arabertv02"),
    ModelSpec("UBC-NLP/MARBERTv2"),
    ModelSpec("CAMeL-Lab/bert-base-arabic-camelbert-mix"),
)


@dataclass(frozen=True)
class Score:
    category_id: int
    category: str
    probability: float


@dataclass(frozen=True)
class Prediction:
    scores: tuple[Score, ...]

    @property
    def top(self) -> Score:
        return self.scores[0]


def light_clean(text: str) -> str:
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\xad]", "", text)
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text, flags=re.I)
    text = re.sub(r"[ً-ْٰ]", "", text).replace("ـ", "")
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
    text = re.sub(r"([ء-ي])\1{2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


class Classifier:
    """Load trained weights lazily and classify questions locally."""

    def __init__(self, models_dir: str | Path = "trained_models", device: str = "cpu"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.device = device
        self._models = None
        self._lock = Lock()

    @property
    def missing_models(self) -> tuple[str, ...]:
        bundled = (self.models_dir / "bundled").exists() or any(
            (self.models_dir / spec.tag).is_dir() for spec in MODELS
        )
        missing = []
        for spec in MODELS:
            required = [self._checkpoint(spec)]
            if bundled:
                required.extend(self.models_dir / spec.tag / name for name in
                                ("config.json", "vocab.txt", "tokenizer_config.json",
                                 "special_tokens_map.json"))
                if spec == MODELS[0]:
                    required.append(self.models_dir / spec.tag / "tokenizer.json")
            if any(not path.is_file() or not path.stat().st_size for path in required):
                missing.append(spec.tag)
        return tuple(missing)

    def _checkpoint(self, spec: ModelSpec) -> Path:
        return self.models_dir / f"{spec.tag}_best.pt"

    def _load_models(self, torch):
        from arabert.preprocess import ArabertPreprocessor
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Start the app with --device cpu.")
        if self.device == "cpu" and torch.get_num_threads() > 4:
            torch.set_num_threads(4)

        id2label = dict(enumerate(LABELS))
        label2id = {label: index for index, label in id2label.items()}
        arabert = ArabertPreprocessor(model_name=MODELS[0].repository)
        models = []
        for spec in MODELS:
            local_assets = self.models_dir / spec.tag
            source = str(local_assets) if (local_assets / "config.json").is_file() else spec.repository
            offline = source != spec.repository
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=offline)
            config = AutoConfig.from_pretrained(
                source, id2label=id2label, label2id=label2id, local_files_only=offline
            )
            model = AutoModelForSequenceClassification.from_config(config)
            model.load_state_dict(torch.load(
                self._checkpoint(spec), map_location="cpu", weights_only=True
            ))
            model.eval()
            preprocess = arabert.preprocess if spec == MODELS[0] else light_clean
            models.append((model, tokenizer, preprocess))
        return models

    def predict(self, text: str) -> Prediction:
        """Return all categories ranked by mean model probability."""
        text = text.strip()
        if not text or len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"Enter a question of 1–{MAX_TEXT_LENGTH} characters.")
        if missing := self.missing_models:
            raise FileNotFoundError("Incomplete model files: " + ", ".join(missing))

        import torch

        scores = []
        with self._lock:
            if self._models is None:
                self._models = self._load_models(torch)
            with torch.inference_mode():
                for model, tokenizer, preprocess in self._models:
                    inputs = tokenizer(
                        preprocess(text), truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
                    ).to(self.device)
                    model.to(self.device)
                    try:
                        with torch.autocast(
                            device_type=self.device, dtype=torch.float16, enabled=self.device == "cuda"
                        ):
                            logits = model(**inputs).logits[0].float()
                        scores.append(logits.cpu().softmax(dim=-1))
                    finally:
                        if self.device == "cuda":
                            model.to("cpu")

        average = torch.stack(scores).mean(dim=0).tolist()
        ranking = sorted(range(len(LABELS)), key=average.__getitem__, reverse=True)
        return Prediction(tuple(Score(i, LABELS[i], average[i]) for i in ranking))
