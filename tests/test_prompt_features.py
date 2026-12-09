import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    BloomConfig,
    BloomForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from repconv.features import (
    PROMPT,
    NonFiniteFeatures,
    encode_prompts,
    prompt_features,
    text_token_mask,
)

WORDS = [f"w{i}" for i in range(7)]
TEXTS = ["w1 w2 w3", "w4", "w5 w6 w0 w1 w2", "w3 w3"]


def word_tokenizer():
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2} | {w: i + 3 for i, w in enumerate(WORDS)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    tokenizer.padding_side = "left"
    return tokenizer


def tiny_models(vocab_size: int):
    torch.manual_seed(0)
    bloom = BloomForCausalLM(
        BloomConfig(vocab_size=vocab_size, hidden_size=32, n_layer=2, n_head=4)
    ).eval()
    qwen = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    ).eval()
    return {"bloom": bloom, "qwen": qwen}


def test_text_token_mask_takes_overlapping_tokens():
    # prompt 'ab "xyz" c': tokens 'ab', '"x' (quote merged with the text), 'yz', '"', 'c'
    offsets = torch.tensor([[[0, 2], [3, 5], [5, 7], [7, 8], [9, 10]]])
    mask = torch.ones(1, 5, dtype=torch.long)
    got = text_token_mask(offsets, mask, torch.tensor([[4]]), torch.tensor([[7]]))
    assert got.tolist() == [[False, True, True, False, False]]


def test_encode_prompts_marks_the_text_and_the_last_token():
    tokenizer = word_tokenizer()
    enc, in_text, last = encode_prompts(tokenizer, TEXTS, PROMPT)
    width = enc["input_ids"].shape[1]
    assert last.tolist() == [width - 1] * len(TEXTS)  # left padding
    assert in_text.sum(dim=1).tolist() == [len(t.split()) for t in TEXTS]
    for b, text in enumerate(TEXTS):
        ids = enc["input_ids"][b][in_text[b]].tolist()
        assert tokenizer.convert_ids_to_tokens(ids) == text.split()


@pytest.mark.parametrize("name", ["bloom", "qwen"])
def test_prompt_features_shapes_and_padding(name):
    tokenizer = word_tokenizer()
    model = tiny_models(len(tokenizer))[name]
    last, mean = prompt_features(model, tokenizer, TEXTS, batch_size=3)
    n_layers = model.config.num_hidden_layers + 1
    assert last.shape == mean.shape == (len(TEXTS), n_layers, 32)
    assert last.dtype == mean.dtype == torch.float16
    # a text read alone gives the same features as inside a padded batch
    alone_last, alone_mean = prompt_features(model, tokenizer, TEXTS[1:2], batch_size=1)
    assert torch.allclose(alone_last[0].float(), last[1].float(), atol=2e-3)
    assert torch.allclose(alone_mean[0].float(), mean[1].float(), atol=2e-3)
    # the two readings differ: the last token is not the mean of the text
    assert not torch.allclose(last.float(), mean.float())


def test_prompt_features_reject_overflow():
    tokenizer = word_tokenizer()
    model = tiny_models(len(tokenizer))["qwen"]
    with torch.no_grad():
        model.get_input_embeddings().weight[5] = float("inf")
    with pytest.raises(NonFiniteFeatures):
        prompt_features(model, tokenizer, TEXTS, batch_size=2)
