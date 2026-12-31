"""Self-contained fast NomicBert (CodeRankEmbed) with fused SDPA and length bucketing."""
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

_BACKEND_LOG = set()


@dataclass
class NomicBertConfig:
    vocab_size: int = 30528
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    n_inner: int = 3072
    n_positions: int = 8192
    max_trained_positions: int = 2048
    pad_token_id: int = 0
    type_vocab_size: int = 2
    layer_norm_epsilon: float = 1e-12
    qkv_proj_bias: bool = False
    mlp_fc1_bias: bool = False
    mlp_fc2_bias: bool = False
    activation_function: str = "swiglu"
    prenorm: bool = False
    attn_pdrop: float = 0.0
    embd_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    rotary_emb_base: float = 1000.0
    rotary_emb_fraction: float = 1.0
    rotary_emb_interleaved: bool = False
    rotary_emb_scale_base: float | None = None
    rotary_scaling_factor: float | None = None
    causal: bool = False
    pad_vocab_size_multiple: int = 64
    use_rms_norm: bool = False

    @property
    def hidden_size(self) -> int:
        return self.n_embd

    @classmethod
    def from_pretrained(cls, path):
        data = json.loads((Path(path) / "config.json").read_text())
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class NomicBertOutput:
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor | None = None


try:
    from torch.utils._pytree import register_dataclass
    register_dataclass(NomicBertOutput, field_names=["last_hidden_state", "pooler_output"])
except Exception:
    pass


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rope_cos_sin(seq_len, head_dim, base, dtype, device):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1).to(dtype)
    sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1).to(dtype)
    return cos[None, None, :, :], sin[None, None, :, :]


def _apply_rotary(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


def _build_attn_mask(attention_mask, dtype):
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        return attention_mask.to(dtype=dtype).contiguous()
    mask = attention_mask.to(dtype=dtype)
    additive = (1.0 - mask) * torch.finfo(dtype).min
    if additive.dim() == 2:
        additive = additive[:, None, None, :]
    elif additive.dim() == 3:
        additive = additive[:, None, :, :]
    else:
        raise ValueError(f"unsupported attention_mask shape: {tuple(attention_mask.shape)}")
    return additive.contiguous()


class NomicBertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.n_embd, padding_idx=config.pad_token_id)
        self.type_vocab_size = config.type_vocab_size
        if self.type_vocab_size > 0:
            self.token_type_embeddings = nn.Embedding(self.type_vocab_size, config.n_embd)

    def forward(self, input_ids, token_type_ids=None):
        out = self.word_embeddings(input_ids)
        if self.type_vocab_size > 0:
            if token_type_ids is None:
                token_type_ids = torch.zeros_like(input_ids)
            out = out + self.token_type_embeddings(token_type_ids)
        return out


class NomicBertGatedMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc11 = nn.Linear(config.n_embd, config.n_inner, bias=config.mlp_fc1_bias)
        self.fc12 = nn.Linear(config.n_embd, config.n_inner, bias=config.mlp_fc1_bias)
        self.fc2 = nn.Linear(config.n_inner, config.n_embd, bias=config.mlp_fc2_bias)

    def forward(self, x):
        y = self.fc11(x)
        gate = self.fc12(x)
        return self.fc2(y * F.silu(gate))


class NomicBertAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.causal = config.causal
        self.scale = 1.0 / math.sqrt(self.head_dim)
        if config.rotary_emb_fraction != 1.0:
            raise NotImplementedError("partial rotary_emb_fraction is not supported")
        if config.rotary_emb_interleaved or config.rotary_emb_scale_base is not None:
            raise NotImplementedError("interleaved/scaled rotary embeddings are not supported")
        if config.rotary_scaling_factor:
            raise NotImplementedError("rotary_scaling_factor is not supported")
        self.Wqkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.qkv_proj_bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.qkv_proj_bias)
        self.drop = nn.Dropout(config.attn_pdrop)

    def forward(self, hidden_states, attention_mask, cos, sin):
        b, s, e = hidden_states.shape
        qkv = self.Wqkv(hidden_states).view(b, s, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=self.causal,
            scale=self.scale,
        )
        attn = attn.transpose(1, 2).reshape(b, s, e)
        return self.out_proj(attn)


class NomicBertBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = NomicBertAttention(config)
        self.mlp = NomicBertGatedMLP(config)
        self.norm1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.norm2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.dropout1 = nn.Dropout(config.resid_pdrop)
        self.dropout2 = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, attention_mask, cos, sin):
        attn_out = self.attn(hidden_states, attention_mask, cos, sin)
        hidden_states = self.norm1((self.dropout1(attn_out) + hidden_states).to(dtype=self.norm1.weight.dtype))
        mlp_out = self.mlp(hidden_states)
        hidden_states = self.norm2((self.dropout2(mlp_out) + hidden_states).to(dtype=self.norm2.weight.dtype))
        return hidden_states


class NomicBertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([NomicBertBlock(config) for _ in range(config.n_layer)])

    def forward(self, hidden_states, attention_mask, cos, sin):
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, cos, sin)
        return hidden_states


def _sdpa_backends():
    from torch.nn.attention import SDPBackend
    return [
        ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
        ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
        ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
        ("MATH", SDPBackend.MATH),
    ]


def detect_sdpa_backend(device, dtype, seq_len=512, has_mask=False):
    device = torch.device(device)
    if dtype is None:
        dtype = torch.float32
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.replace("torch.", ""))
    for name, backend in _sdpa_backends():
        try:
            with torch.enable_grad():
                q = torch.randn(2, 12, seq_len, 64, device=device, dtype=dtype, requires_grad=True)
                k = torch.randn_like(q, requires_grad=True)
                v = torch.randn_like(q, requires_grad=True)
                mask = None
                if has_mask:
                    mask = torch.zeros(2, 1, 1, seq_len, device=device, dtype=dtype)
                    mask[:, :, :, -64:] = torch.finfo(dtype).min
                    mask = mask.contiguous()
                with torch.nn.attention.sdpa_kernel([backend]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
                    out.sum().backward()
            return name
        except Exception:
            continue
    return "MATH"


class NomicBertModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.prenorm:
            raise NotImplementedError("prenorm is not supported")
        if config.activation_function != "swiglu":
            raise NotImplementedError(f"unsupported activation_function: {config.activation_function}")
        if config.use_rms_norm:
            raise NotImplementedError("use_rms_norm is not supported")
        self.embeddings = NomicBertEmbeddings(config)
        self.emb_ln = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.emb_drop = nn.Dropout(config.resid_pdrop)
        self.encoder = NomicBertEncoder(config)
        self._head_dim = config.n_embd // config.n_head
        self._rope_base = float(config.rotary_emb_base)

    @classmethod
    def from_pretrained(cls, path, dtype=None, device=None, log_backend=True):
        path = Path(path)
        config = NomicBertConfig.from_pretrained(path)
        model = cls(config)
        state_file = path / "model.safetensors"
        state = load_file(str(state_file), device="cpu")
        model.load_state_dict(state, strict=True)
        if dtype is not None:
            model = model.to(dtype=dtype)
        if device is not None:
            model = model.to(device=device)
        model.eval()
        if log_backend:
            _log_backends(model, device, dtype)
        return model

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None, return_dict=None, extra_emb=None):
        hidden_states = self.embeddings(input_ids, token_type_ids)
        if extra_emb is not None:
            hidden_states = hidden_states + extra_emb.to(dtype=hidden_states.dtype)
        hidden_states = self.emb_ln(hidden_states)
        hidden_states = self.emb_drop(hidden_states)
        seq_len = hidden_states.shape[1]
        if position_ids is None:
            cos, sin = _rope_cos_sin(seq_len, self._head_dim, self._rope_base, hidden_states.dtype, hidden_states.device)
        else:
            pos = position_ids.to(device=hidden_states.device, dtype=torch.long).clamp(min=0, max=self.config.n_positions - 1)
            max_pos = int(pos.max().item()) if pos.numel() else 0
            table_cos, table_sin = _rope_cos_sin(max_pos + 1, self._head_dim, self._rope_base, hidden_states.dtype, hidden_states.device)
            cos = table_cos[0, 0][pos].unsqueeze(1).contiguous()
            sin = table_sin[0, 0][pos].unsqueeze(1).contiguous()
        attn_mask = _build_attn_mask(attention_mask, hidden_states.dtype)
        hidden_states = self.encoder(hidden_states, attn_mask, cos, sin)
        return NomicBertOutput(last_hidden_state=hidden_states)


def _log_backends(model, device, dtype):
    dev = device if device is not None else next(model.parameters()).device
    dt = dtype if dtype is not None else next(model.parameters()).dtype
    key = (str(dev), str(dt))
    if key in _BACKEND_LOG:
        return
    _BACKEND_LOG.add(key)
    unmasked = detect_sdpa_backend(dev, dt, seq_len=512, has_mask=False)
    masked = detect_sdpa_backend(dev, dt, seq_len=512, has_mask=True)
    print(f"nomic_bert_fast sdpa_backends device={dev} dtype={dt} unmasked={unmasked} masked={masked}", flush=True)


class LengthBucketBatchSampler:
    def __init__(self, lengths, batch_size, seed=0, shuffle=True, megabatch_mult=16, drop_last=False):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.megabatch_mult = int(megabatch_mult)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _batches(self):
        n = len(self.lengths)
        if n == 0:
            return []
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            batches = []
            for start in range(0, n, self.batch_size):
                b = order[start:start + self.batch_size]
                if len(b) < self.batch_size and self.drop_last:
                    continue
                batches.append(b.tolist())
            return batches
        rng = np.random.default_rng(self.seed + self.epoch)
        perm = rng.permutation(n)
        mega = max(1, self.batch_size * self.megabatch_mult)
        batches = []
        for start in range(0, n, mega):
            chunk = perm[start:start + mega]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            for j in range(0, len(chunk), self.batch_size):
                b = chunk[j:j + self.batch_size]
                if len(b) < self.batch_size and self.drop_last:
                    continue
                batches.append(b.tolist())
        order = rng.permutation(len(batches))
        return [batches[i] for i in order]

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        n = len(self.lengths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size


def collate_encoded_batch(items, pad_token_id=0, pad_to_multiple=64, max_len=2048):
    if not items:
        raise ValueError("empty batch")
    lengths = [min(len(item["input_ids"]), max_len) for item in items]
    max_l = max(lengths)
    if pad_to_multiple and pad_to_multiple > 1:
        width = min(max_len, ((max_l + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple)
    else:
        width = max_l
    width = max(width, max_l)
    batch = len(items)
    all_valid = all(n == width for n in lengths)
    first = items[0]
    out = {}
    for key in first:
        if key == "attention_mask":
            continue
        fill = pad_token_id if key == "input_ids" else 0
        arr = np.full((batch, width), fill, dtype=np.int64)
        for row, item in enumerate(items):
            seq = item[key]
            take = min(len(seq), width)
            if take:
                arr[row, :take] = seq[:take]
        out[key] = torch.from_numpy(arr)
    if all_valid:
        out["attention_mask"] = None
    else:
        mask = np.zeros((batch, width), dtype=np.int64)
        for row, n in enumerate(lengths):
            mask[row, :min(n, width)] = 1
        out["attention_mask"] = torch.from_numpy(mask)
    return out
