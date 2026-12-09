"""Layer-wise representations of language and vision models.

Pooling follows the reference code of Huh et al. (2024): language models give the
mean over real tokens of every hidden state, vision transformers give the CLS token
after every block.
"""

import inspect
import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

Progress = Callable[[Iterable], Iterable]


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of token states over non-padding positions: (B, T, D), (B, T) -> (B, D)."""
    m = mask.to(hidden.device).unsqueeze(-1).float()
    return (hidden.float() * m).sum(dim=1) / m.sum(dim=1)


def bits_per_byte(
    logits: torch.Tensor, input_ids: torch.Tensor, mask: torch.Tensor, texts: Sequence[str]
) -> list[float]:
    """Next-token cross-entropy summed over each text, in bits per UTF-8 byte."""
    values = []
    for b, text in enumerate(texts):
        lg = logits[b, :-1].float()
        target = input_ids[b, 1:].to(lg.device)
        m = mask[b, :-1].to(lg.device).float()
        nats = (F.cross_entropy(lg, target, reduction="none") * m).sum().item()
        values.append(nats / math.log(2) / max(1, len(text.encode("utf-8"))))
    return values


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    import transformers

    major, minor = (int(v) for v in transformers.__version__.split(".")[:2])
    # transformers 4.56 renamed torch_dtype to dtype
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def load_language_model(name: str, dtype: torch.dtype = torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        name, device_map="auto", low_cpu_mem_usage=True, **_dtype_kwarg(dtype)
    )
    return model.eval(), tokenizer


@torch.no_grad()
def language_features(
    model,
    tokenizer,
    texts: Sequence[str],
    batch_size: int = 8,
    progress: Progress | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Pooled hidden states (N, L, D) in float32 and bits-per-byte of every text."""
    device = model.get_input_embeddings().weight.device
    feats, bpb = [], []
    starts = range(0, len(texts), batch_size)
    for start in progress(starts) if progress else starts:
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(batch, padding="longest", return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        # with device_map="auto" the hidden states may live on different GPUs
        layers = [masked_mean(h, mask).cpu() for h in out.hidden_states]
        feats.append(torch.stack(layers, dim=1))
        bpb.extend(bits_per_byte(out.logits, ids, mask, batch))
    return torch.cat(feats), np.array(bpb)


# PromptEOL (Jiang et al., 2023): the prompt asks the model to compress the text into the
# next token, so the state of the last prompt token describes the whole text
PROMPT = 'This movie: "{text}" means in one word:"'


class NonFiniteFeatures(RuntimeError):
    """Hidden states with inf or nan, as float16 overflow produces."""


def text_token_mask(
    offsets: torch.Tensor, mask: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor
) -> torch.Tensor:
    """(B, T) mask of the real tokens whose characters overlap [lo, hi) of their prompt.

    ``offsets`` (B, T, 2) are character spans from the tokenizer, ``lo`` and ``hi`` (B, 1)
    the span of the text in each prompt. A token that also holds a template character
    (such as an opening quote merged with the first word) counts as text.
    """
    return (offsets[..., 1] > lo) & (offsets[..., 0] < hi) & mask.bool()


def _accepts_position_ids(module) -> bool:
    return "position_ids" in inspect.signature(module.forward).parameters


def encode_prompts(
    tokenizer, texts: Sequence[str], template: str = PROMPT
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Tokenised prompts (input_ids, attention_mask), the (B, T) mask of the tokens of each
    text and the (B,) index of the last real token."""
    start = template.index("{text}")
    enc = tokenizer(
        [template.format(text=t) for t in texts],
        padding="longest",
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    mask = enc["attention_mask"]
    lo = torch.full((len(texts), 1), start)
    hi = lo + torch.tensor([len(t) for t in texts]).unsqueeze(1)
    in_text = text_token_mask(enc["offset_mapping"], mask, lo, hi)
    last = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)
    return {"input_ids": enc["input_ids"], "attention_mask": mask}, in_text, last


@torch.no_grad()
def prompt_features(
    model,
    tokenizer,
    texts: Sequence[str],
    template: str = PROMPT,
    batch_size: int = 8,
    progress: Progress | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every hidden layer of ``texts`` read inside ``template``, as two (N, L, D) float16
    tensors on the CPU: the state of the last prompt token, and the mean over the tokens
    of the text itself (the pooling of Huh et al., 2024, without the template).

    Raises ``NonFiniteFeatures`` if a hidden state overflows.
    """
    base = model.base_model  # hidden states only: no language-model head, no logits
    device = model.get_input_embeddings().weight.device
    # with left padding, positions count from the first real token, as without padding
    use_positions = _accepts_position_ids(base)
    last_out, mean_out = [], []
    starts = range(0, len(texts), batch_size)
    for first in progress(starts) if progress else starts:
        batch = list(texts[first : first + batch_size])
        enc, in_text, last = encode_prompts(tokenizer, batch, template)
        mask = enc["attention_mask"]
        inputs = {
            "input_ids": enc["input_ids"].to(device),
            "attention_mask": mask.to(device),
            "output_hidden_states": True,
        }
        if use_positions:
            inputs["position_ids"] = (mask.cumsum(dim=1) - 1).clamp(min=0).to(device)
        out = base(**inputs)
        layers_last, layers_mean = [], []
        for h in out.hidden_states:
            rows = torch.arange(h.shape[0], device=h.device)
            layers_last.append(h[rows, last.to(h.device)].float().cpu())
            layers_mean.append(masked_mean(h, in_text).cpu())
        lt, mn = torch.stack(layers_last, dim=1), torch.stack(layers_mean, dim=1)
        if not (torch.isfinite(lt).all() and torch.isfinite(mn).all()):
            raise NonFiniteFeatures(f"non-finite hidden states in batch at {first}")
        # outliers are clamped far below this before any comparison
        last_out.append(lt.clamp(-6e4, 6e4).half())
        mean_out.append(mn.clamp(-6e4, 6e4).half())
    return torch.cat(last_out), torch.cat(mean_out)


def load_vision_model(name: str, device: str | torch.device = "cuda"):
    import timm
    from timm.data import create_transform, resolve_data_config

    model = timm.create_model(name, pretrained=True).to(device).eval()
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    return model, transform


@torch.no_grad()
def vision_features(
    model,
    transform,
    image: Callable[[int], Image.Image],
    n: int,
    batch_size: int = 8,
    device: str | torch.device = "cuda",
    progress: Progress | None = None,
) -> torch.Tensor:
    """CLS token after every transformer block: (N, L, D) in float32.

    ``image(j)`` returns the j-th image.
    """
    cls = {}
    hooks = [
        block.register_forward_hook(lambda _m, _i, out, idx=idx: cls.__setitem__(idx, out[:, 0]))
        for idx, block in enumerate(model.blocks)
    ]
    feats = []
    try:
        starts = range(0, n, batch_size)
        for start in progress(starts) if progress else starts:
            stop = min(start + batch_size, n)
            batch = torch.stack([transform(image(j).convert("RGB")) for j in range(start, stop)])
            model.forward_features(batch.to(device))
            feats.append(torch.stack([cls[i].float().cpu() for i in range(len(hooks))], dim=1))
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(feats)
