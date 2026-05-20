import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("MODEL_PATH", r"E:\Qwen3-0.6B")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

_cache = {"model": None, "tokenizer": None}


def load_model():
    if _cache["model"] is not None:
        return _cache["model"], _cache["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=DTYPE,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    if DEVICE == "cpu":
        model = model.float()
    model.eval()
    _cache["model"] = model
    _cache["tokenizer"] = tokenizer
    return model, tokenizer


class AttentionHook:
    def __init__(self, model):
        self.model = model
        self.q_data = {}
        self.k_data = {}
        self.h_data = {}
        self.q_weights = {}
        self.k_weights = {}
        self.v_weights = {}
        self.hooks = []

    def attach(self):
        for i, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn

            def make_q_hook(idx):
                def hook(module, inputs, output):
                    self.q_data[idx] = output.detach().cpu()
                return hook

            def make_k_hook(idx):
                def hook(module, inputs, output):
                    self.k_data[idx] = output.detach().cpu()
                return hook

            def make_h_prehook(idx):
                def hook(module, args):
                    self.h_data[idx] = args[0].detach().cpu()
                return hook

            self.hooks.append(attn.q_proj.register_forward_hook(make_q_hook(i)))
            self.hooks.append(attn.k_proj.register_forward_hook(make_k_hook(i)))
            self.hooks.append(attn.q_proj.register_forward_pre_hook(make_h_prehook(i)))
            self.q_weights[i] = attn.q_proj.weight.detach().cpu()
            self.k_weights[i] = attn.k_proj.weight.detach().cpu()
            self.v_weights[i] = attn.v_proj.weight.detach().cpu()

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def run_and_collect(self, tokens):
        self.q_data.clear()
        self.k_data.clear()
        self.h_data.clear()
        input_ids = tokens["input_ids"] if hasattr(tokens, "input_ids") else tokens
        with torch.no_grad():
            self.model(input_ids=input_ids.to(self.model.device), use_cache=False)
        return dict(self.q_data), dict(self.k_data)


def get_model_info(model):
    cfg = model.config
    return {
        "model_type": cfg.model_type,
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_hidden_layers,
        "num_q_heads": cfg.num_attention_heads,
        "num_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "intermediate_size": cfg.intermediate_size,
    }
