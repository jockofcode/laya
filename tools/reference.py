"""Float64 numpy reference for Laya, the oracle the Spinel port is checked against.

Not part of the package: it needs Python with numpy, safetensors, tokenizers and
laya-coreml installed (laya-coreml supplies the upstream prompt construction).
The forward pass follows laya_coreml/torch_model.py line for line, in float64
so the Spinel port (which also accumulates in doubles) agrees to ~1e-9.

    python tools/reference.py MODEL_DIR fixtures.json   # prints one JSON result per case
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from laya_coreml.common import QTYPES, confidence_from_probs, render_options, temp_bucket
from laya_coreml.prompt import PromptMixin
from laya_coreml.tokenizer import Tokenizer

ERF = np.vectorize(math.erf)


def gelu(x):
    return 0.5 * x * (1.0 + ERF(x / math.sqrt(2.0)))


def layer_norm(x, w, b=None, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps) * w
    return y + b if b is not None else y


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Reference(PromptMixin):
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "rl_agent_config.json").read_text())
        self.enc = json.loads((model_dir / "encoder/config.json").read_text())
        self.tok = Tokenizer(model_dir / "tokenizer")
        self.w = {k: v.astype(np.float64) for k, v in load_file(str(model_dir / "model.safetensors")).items()}
        self.temperature = self.cfg.get("temperature", [1.0, 1.0, 1.0])
        self.temperature_by_options = self.cfg.get("temperature_by_options", {})

    def rope(self, x, theta):
        n, dim = x.shape[-2], x.shape[-1]
        inv = 1.0 / (float(theta) ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        ang = np.outer(np.arange(n, dtype=np.float64), inv)
        c, s = np.cos(ang), np.sin(ang)
        a, b = x[..., : dim // 2], x[..., dim // 2 :]
        return np.concatenate((a * c - b * s, b * c + a * s), -1)

    def attend(self, q, k, v, allowed):
        scores = q @ k.transpose(0, 2, 1) * (q.shape[-1] ** -0.5)
        scores = np.where(allowed[None], scores, -1e4)
        return softmax(scores) @ v

    def forward(self, ids, markers, qtype):
        w, c = self.w, self.enc
        d, heads = c["hidden_size"], c["num_attention_heads"]
        hd = d // heads
        n = len(ids)
        x = layer_norm(w["encoder.embeddings.tok_embeddings.weight"][ids], w["encoder.embeddings.norm.weight"])
        pos = np.arange(n)
        local = np.abs(pos[:, None] - pos[None, :]) <= c["local_attention"] // 2
        full = np.ones((n, n), bool)
        for i, kind in enumerate(c["layer_types"]):
            p = "encoder.layers.%d." % i
            h = x if i == 0 else layer_norm(x, w[p + "attn_norm.weight"])
            qkv = (h @ w[p + "attn.Wqkv.weight"].T).reshape(n, 3, heads, hd)
            q, k, v = (qkv[:, j].transpose(1, 0, 2) for j in range(3))
            theta = c["rope_parameters"][kind]["rope_theta"]
            o = self.attend(self.rope(q, theta), self.rope(k, theta), v, full if kind == "full_attention" else local)
            x = x + o.transpose(1, 0, 2).reshape(n, d) @ w[p + "attn.Wo.weight"].T
            h = layer_norm(x, w[p + "mlp_norm.weight"]) @ w[p + "mlp.Wi.weight"].T
            val, gate = h[:, : c["intermediate_size"]], h[:, c["intermediate_size"] :]
            x = x + (gelu(val) * gate) @ w[p + "mlp.Wo.weight"].T
        x = layer_norm(x, w["encoder.final_norm.weight"]) + w["type_emb.weight"][qtype]
        hh = d // 64
        for i in range(self.cfg["head_layers"]):
            p = "head.layers.%d." % i
            h = layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"])
            qkv = (h @ w[p + "self_attn.in_proj_weight"].T + w[p + "self_attn.in_proj_bias"]).reshape(n, 3, hh, d // hh)
            q, k, v = (qkv[:, j].transpose(1, 0, 2) for j in range(3))
            o = self.attend(q, k, v, full).transpose(1, 0, 2).reshape(n, d)
            x = x + o @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]
            h = layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"])
            h = np.maximum(h @ w[p + "linear1.weight"].T + w[p + "linear1.bias"], 0.0)
            x = x + h @ w[p + "linear2.weight"].T + w[p + "linear2.bias"]
        m = layer_norm(x[markers], w["scorer.0.weight"], w["scorer.0.bias"])
        m = gelu(m @ w["scorer.1.weight"].T + w["scorer.1.bias"])
        logits = (m @ w["scorer.3.weight"].T + w["scorer.3.bias"])[:, 0]
        k = len(markers)
        p = softmax(logits)
        kk = max(k, 2)
        entropy = -(p * np.log(np.maximum(p, 1e-9))).sum() / math.log(kk)
        top = np.sort(np.concatenate((p, np.zeros(max(0, 2 - k)))))[::-1]
        feats = np.array([top[0], top[0] - top[1], entropy, kk / 255.0])
        a = np.concatenate((x[0], feats)) @ w["act_head.0.weight"].T + w["act_head.0.bias"]
        act = gelu(a) @ w["act_head.2.weight"].T + w["act_head.2.bias"]
        return logits, act

    def predict(self, state, questions):
        items, internal = self.prepare(state, questions)
        answers = {}
        for qid, item, q in zip(questions, items, internal):
            logits, act = self.forward(item["ids"], item["markers"], item["qtype"])
            act = softmax(act)
            k, qt = len(item["markers"]), item["qtype"]
            scale = self.temperature_by_options.get(temp_bucket(qt, k), self.temperature[qt])
            p = softmax(logits[:k] / max(1e-3, float(scale)))
            ans = {
                "type": q["t"],
                "confidence": round(confidence_from_probs(p, k), 4),
                "action": {"act_probability": round(float(act[0]), 4)},
            }
            if q["t"] == "choice":
                labels = list(q["crit"])
                ans.update(choice=labels[int(p.argmax())], probabilities={l: round(float(v), 4) for l, v in zip(labels, p)})
            elif q["t"] == "score":
                ans.update(
                    score=round(float((np.arange(k) * p).sum()), 4),
                    legend={str(i): v for i, v in enumerate(q["crit"])},
                    probabilities={str(i): round(float(v), 4) for i, v in enumerate(p)},
                )
            else:
                ans.update(noul=round(float(p[1]), 4), confidence=round(max(float(p[1]), 1.0 - float(p[1])), 4))
            ans["raw_logits"] = [float(v) for v in logits]
            ans["raw_act"] = [float(v) for v in act]
            answers[qid] = ans
        return {
            "model": "laya-rl-agent",
            "answers": answers,
            "usage": {"input_tokens": sum(len(i["ids"]) for i in items), "output_tokens": 0},
        }


if __name__ == "__main__":
    ref = Reference(sys.argv[1])
    for case in json.loads(Path(sys.argv[2]).read_text()):
        print(json.dumps(ref.predict(case["state"], case["questions"]), ensure_ascii=False))
