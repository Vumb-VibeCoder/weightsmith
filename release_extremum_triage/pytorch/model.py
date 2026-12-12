"""Standalone PyTorch module exported by weightsmith.runtime_export.export_pytorch."""
import json, struct
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_safetensors_torch(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        raw = data[v["data_offsets"][0]:v["data_offsets"][1]]
        out[k] = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(v["shape"]).clone()
    return out


class WeightsmithTorchTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.V = cfg["vocab_size"]
        self.L = cfg["max_position_embeddings"]
        self.d = cfg["hidden_size"]
        self.causal = cfg["causal"]
        self.off = cfg["block_offsets"]
        self.layers_params = nn.ModuleList()
        for spec in cfg["layers"]:
            heads = nn.ModuleList()
            for _ in range(spec["num_heads"]):
                h = nn.ParameterDict({
                    "W_q": nn.Parameter(torch.zeros(self.d, self.d)),
                    "W_k": nn.Parameter(torch.zeros(self.d, self.d)),
                    "W_v": nn.Parameter(torch.zeros(self.d, self.d)),
                    "W_o": nn.Parameter(torch.zeros(self.d, self.d)),
                })
                heads.append(h)
            layer = nn.ModuleDict({"heads": heads})
            if spec["mlp_dim"] > 0:
                layer["mlp"] = nn.ParameterDict({
                    "W1": nn.Parameter(torch.zeros(self.d, spec["mlp_dim"])),
                    "b1": nn.Parameter(torch.zeros(spec["mlp_dim"])),
                    "W2": nn.Parameter(torch.zeros(spec["mlp_dim"], self.d)),
                })
            self.layers_params.append(layer)

    @classmethod
    def from_pretrained(cls, directory):
        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text())
        m = cls(cfg)
        sd = _load_safetensors_torch(d / "model.safetensors")
        with torch.no_grad():
            for l, layer in enumerate(m.layers_params):
                for h, hp in enumerate(layer["heads"]):
                    for k in ("W_q", "W_k", "W_v", "W_o"):
                        hp[k].copy_(sd[f"layers.{l}.heads.{h}.{k}"])
                if "mlp" in layer:
                    for k in ("W1", "b1", "W2"):
                        layer["mlp"][k].copy_(sd[f"layers.{l}.mlp.{k}"])
        return m.eval()

    def forward(self, seq):
        if len(seq) > self.L:
            raise ValueError(f"sequence length {len(seq)} > L={self.L}")
        toks = [self.V] + [int(t) for t in seq]
        T = len(toks)
        x = torch.zeros((T, self.d), dtype=torch.float32)
        for i, t in enumerate(toks):
            if i > 0 and not (0 <= t < self.V):
                raise ValueError(f"token {t} out of range 0..{self.V - 1}")
            x[i, self.off["tok"] + t] = 1.0
            x[i, self.off["pos"] + i] = 1.0
        mask = torch.triu(torch.full((T, T), -1e9), diagonal=1) if self.causal else None
        for layer in self.layers_params:
            for hp in layer["heads"]:
                s = (x @ hp["W_q"]) @ (x @ hp["W_k"]).T
                if mask is not None:
                    s = s + mask
                a = F.softmax(s, dim=-1)
                x = x + a @ (x @ hp["W_v"]) @ hp["W_o"]
            if "mlp" in layer:
                mp = layer["mlp"]
                x = x + F.relu(x @ mp["W1"] + mp["b1"]) @ mp["W2"]
        o = x[1:, self.off["out"]:self.off["out"] + self.V]
        return o

    @torch.no_grad()
    def predict(self, seq):
        o = self.forward(seq)
        pred = o.argmax(dim=-1)
        if self.V >= 2:
            top2 = torch.topk(o, 2, dim=-1).values
            pred = torch.where(top2[:, 0] - top2[:, 1] < 0.5, torch.tensor(-1), pred)
        else:
            pred = torch.where(o[:, 0] < 0.5, torch.tensor(-1), pred)
        return pred.tolist()
