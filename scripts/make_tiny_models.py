"""Build tiny random DeBERTa-v2 and Qwen3 checkpoints offline, for CPU smoke tests only.

Usage: python scripts/make_tiny_models.py data/raw/train.csv /tmp/tiny_models
"""
import sys
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import (DebertaV2Config, DebertaV2ForSequenceClassification,
                          PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM)

texts = pd.read_csv(sys.argv[1]).text.tolist()
out = Path(sys.argv[2])
tk = Tokenizer(models.BPE(unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "<eos>"]))

def tok(cls_sep: bool):
    t = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]",
                                **({"pad_token": "[PAD]", "cls_token": "[CLS]", "sep_token": "[SEP]"} if cls_sep else {"eos_token": "<eos>"}))
    return t

V = tk.get_vocab_size()
d = out / "tiny-deberta"
DebertaV2ForSequenceClassification(DebertaV2Config(vocab_size=V, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
    intermediate_size=64, max_position_embeddings=512, pad_token_id=0)).save_pretrained(d)
tok(True).save_pretrained(d)
q = out / "tiny-qwen3"
Qwen3ForCausalLM(Qwen3Config(vocab_size=V, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    head_dim=16, intermediate_size=64, max_position_embeddings=1024, eos_token_id=4)).save_pretrained(q)
tok(False).save_pretrained(q)
print("saved", d, q)
