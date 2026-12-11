"""Sequence classifier for DeBERTa-v3 (full fine-tune) or a decoder LLM such as Qwen3 (LoRA).

One code path for both: AutoModelForSequenceClassification. Decoders use the last
non-pad token (HF handles it when pad_token_id is set). Plain PyTorch loop with fp16
autocast, gradient accumulation and optional 4-bit (QLoRA via bitsandbytes).
Works on CPU too (tiny models, used by scripts/smoke_test.sh).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import N_CLASSES, SEED


@dataclass
class TrainConfig:
    exp_id: str = "exp_debug"
    model_name: str = "microsoft/deberta-v3-base"  # HF id or local dir (Kaggle input)
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    load_in_4bit: bool = False
    max_len: int = 512
    batch_size: int = 8
    eval_batch_size: int = 16
    grad_accum: int = 2
    epochs: int = 4
    lr: float = 2e-5
    head_lr: float = 1e-3     # classifier head (score / classifier) learning rate
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.05
    grad_checkpointing: bool = False
    fp16: bool = True
    max_grad_norm: float = 1.0
    select_best: bool = True  # keep the epoch with best val BA (else keep last epoch)
    eval_every_epoch: bool = True
    seed: int = SEED
    num_workers: int = 2

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        unknown = set(d) - set(known)
        if unknown:
            print(f"[config] ignoring unknown keys: {sorted(unknown)}")
        return cls(**known)


def seed_everything(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_enabled(cfg: TrainConfig) -> bool:
    return cfg.fp16 and torch.cuda.is_available()


# ---------------------------------------------------------------- model / tokenizer
def load_tokenizer(name_or_dir: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.unk_token
    return tok


def _dtype_kw(dtype):
    """transformers>=4.56 prefers `dtype`, older versions want `torch_dtype`."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def is_decoder_model(name_or_dir: str) -> bool:
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(name_or_dir)
    return any("CausalLM" in a for a in (c.architectures or [])) or c.model_type in {
        "qwen2", "qwen3", "llama", "mistral", "gemma", "gemma2", "gemma3", "phi3", "glm", "glm4"}


def build_model(cfg: TrainConfig, tok, for_training: bool = True):
    from transformers import AutoModelForSequenceClassification
    kw = {"num_labels": N_CLASSES, "ignore_mismatched_sizes": True}
    decoder = is_decoder_model(cfg.model_name)
    on_gpu = torch.cuda.is_available()
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    elif cfg.use_lora and on_gpu:
        # Frozen base in fp16 halves memory; LoRA + head are cast to fp32 below.
        kw.update(_dtype_kw(torch.float16))
    else:
        # Full fine-tune: master weights must be fp32 (autocast does fp16 compute). transformers>=5
        # loads the checkpoint dtype by default (deberta-v3 ships fp16), which breaks GradScaler.
        kw.update(_dtype_kw(torch.float32))
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, **kw)
    model.config.pad_token_id = tok.pad_token_id
    if decoder:
        model.config.use_cache = False

    if cfg.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        if cfg.load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.grad_checkpointing)
        names = {n.split(".")[-1] for n, _ in model.named_modules()}
        targets = [t for t in cfg.lora_target_modules if t in names]
        if not targets:
            raise ValueError(f"None of lora_target_modules {cfg.lora_target_modules} found in model")
        lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                          lora_dropout=cfg.lora_dropout, target_modules=targets)
        model = get_peft_model(model, lcfg)  # SEQ_CLS keeps the score/classifier head trainable
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()
    if for_training and not cfg.load_in_4bit:
        for p in model.parameters():  # safety net: GradScaler refuses fp16 trainable params
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    if cfg.grad_checkpointing and for_training:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if cfg.use_lora:
            model.enable_input_require_grads()
    if not cfg.load_in_4bit:
        model.to(device())
    return model


# ---------------------------------------------------------------- data
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels=None):
        self.texts, self.labels = list(texts), (None if labels is None else list(labels))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return i


def make_collate(tok, texts, labels, max_len):
    def collate(idx):
        enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in idx], dtype=torch.long)
        enc["idx"] = torch.tensor(idx, dtype=torch.long)
        return enc
    return collate


def _loader(tok, texts, labels, cfg, train: bool):
    texts = list(texts)
    labels = None if labels is None else list(labels)
    ds = TextDataset(texts, labels)
    if train:
        sampler = None
        shuffle = True
        bs = cfg.batch_size
    else:
        # Sort by length so batches have little padding (order restored via idx).
        order = np.argsort([len(t) for t in texts])
        sampler, shuffle, bs = list(order), False, cfg.eval_batch_size
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, sampler=sampler,
                      collate_fn=make_collate(tok, texts, labels, cfg.max_len),
                      num_workers=0 if os.name == "nt" else min(cfg.num_workers, 2))


@torch.no_grad()
def predict_logits(model, tok, texts, cfg: TrainConfig) -> np.ndarray:
    model.eval()
    out = np.zeros((len(texts), N_CLASSES), dtype=np.float32)
    dev = device() if not cfg.load_in_4bit else torch.device("cuda:0")
    for batch in _loader(tok, texts, None, cfg, train=False):
        idx = batch.pop("idx").numpy()
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled(cfg)):
            logits = model(**batch).logits
        out[idx] = logits.float().cpu().numpy()
    return out


def softmax_np(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------- training
def _param_groups(model, cfg):
    head_keys = ("score", "classifier", "pooler")
    head, body_decay, body_nodecay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in head_keys):
            head.append(p)
        elif p.ndim < 2 or "norm" in n.lower() or n.endswith(".bias"):
            body_nodecay.append(p)
        else:
            body_decay.append(p)
    groups = [{"params": body_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
              {"params": body_nodecay, "lr": cfg.lr, "weight_decay": 0.0},
              {"params": head, "lr": cfg.head_lr, "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def save_model(model, tok, out_dir: Path, cfg: TrainConfig):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)  # LoRA -> adapter (+ head) only; full model otherwise
    tok.save_pretrained(out_dir)
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))


def load_trained(fold_dir: Path, cfg: TrainConfig, base_model_dir: str | None = None):
    """Load a fold checkpoint for inference. For LoRA, base_model_dir overrides cfg.model_name."""
    from transformers import AutoModelForSequenceClassification
    fold_dir = Path(fold_dir)
    tok = load_tokenizer(str(fold_dir))
    if cfg.use_lora:
        from peft import PeftModel
        base_cfg = TrainConfig(**{**asdict(cfg), "model_name": base_model_dir or cfg.model_name,
                                  "use_lora": False, "grad_checkpointing": False})
        if not cfg.load_in_4bit and torch.cuda.is_available():
            kw = {"num_labels": N_CLASSES, **_dtype_kw(torch.float16)}
            base = AutoModelForSequenceClassification.from_pretrained(base_cfg.model_name, **kw)
            base.config.pad_token_id = tok.pad_token_id
            base.to(device())
        else:
            base = build_model(base_cfg, tok, for_training=False)
        model = PeftModel.from_pretrained(base, str(fold_dir))
    else:
        kw = _dtype_kw(torch.float16) if torch.cuda.is_available() else {}
        model = AutoModelForSequenceClassification.from_pretrained(str(fold_dir), **kw).to(device())
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    return model, tok


def train_fold(cfg: TrainConfig, tr_texts, tr_labels, va_texts, va_labels, out_dir: Path,
               log=print) -> np.ndarray:
    """Train one fold, save best checkpoint to out_dir, return val logits of that checkpoint."""
    from sklearn.metrics import balanced_accuracy_score
    from transformers import get_cosine_schedule_with_warmup

    seed_everything(cfg.seed)
    tok = load_tokenizer(cfg.model_name)
    model = build_model(cfg, tok)
    dl = _loader(tok, tr_texts, tr_labels, cfg, train=True)
    opt = torch.optim.AdamW(_param_groups(model, cfg))
    steps = math.ceil(len(dl) / cfg.grad_accum) * cfg.epochs
    sch = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    use_amp = amp_enabled(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    dev = device() if not cfg.load_in_4bit else torch.device("cuda:0")
    va_labels = np.asarray(va_labels)

    best_ba, best_logits = -1.0, None
    for ep in range(cfg.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for it, batch in enumerate(dl):
            batch.pop("idx")
            labels = batch.pop("labels").to(dev)
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = F.cross_entropy(logits.float(), labels, label_smoothing=cfg.label_smoothing)
            scaler.scale(loss / cfg.grad_accum).backward()
            run_loss += loss.item()
            if (it + 1) % cfg.grad_accum == 0 or it + 1 == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                               cfg.max_grad_norm)
                scaler.step(opt); scaler.update(); sch.step()
                opt.zero_grad(set_to_none=True)
        msg = f"epoch {ep + 1}/{cfg.epochs} loss={run_loss / len(dl):.4f} time={time.time() - t0:.0f}s"
        last = ep + 1 == cfg.epochs
        if cfg.eval_every_epoch or last:
            vl = predict_logits(model, tok, va_texts, cfg)
            ba = balanced_accuracy_score(va_labels, vl.argmax(1))
            msg += f" val_BA={ba:.4f}"
            if (cfg.select_best and ba > best_ba) or (not cfg.select_best and last):
                best_ba, best_logits = ba, vl
                save_model(model, tok, out_dir, cfg)
                msg += " (saved)"
        log(msg)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_logits
