"""Exp v4: Fine-tuned Transformer Backbone (RoBERTa / DeBERTa-v3 / ModernBERT)
with Multi-Sample Dropout, Mean+CLS Pooling, LLRD, and Typographic+Cluster Prefix.

Designed for 8GB VRAM (RTX 4060) via mixed precision + gradient checkpointing.
"""
import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.metrics import balanced_accuracy_score, log_loss

from cv import load_train, evaluate_oof, simulate_skewed_test_subsets, N_SPLITS
from postprocess import recover_prompt_clusters, hungarian_assign

OOF_DIR = Path("oof")
OOF_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_style_prefixes(texts: np.ndarray, cluster_ids: np.ndarray) -> list[str]:
    """Build compact lossless typographic + cluster-relative prefix for each passage."""
    lens = np.array([len(t.split()) for t in texts], dtype=np.float32)
    z_lens = np.zeros_like(lens)
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) > 1:
            m = lens[idx].mean()
            s = lens[idx].std() + 1e-5
            z_lens[idx] = (lens[idx] - m) / s

    prefixes = []
    for text, w, lz in zip(texts, lens, z_lens):
        em = text.count("—")
        sp_em = text.count(" — ")
        cq = sum(text.count(c) for c in "“”‘’")
        sq = text.count('"') + text.count("'")
        sc = text.count(";")
        cl = text.count(":")
        prefixes.append(
            f"[em={em} sp={sp_em} cq={cq} sq={sq} sc={sc} cl={cl} w={int(w)} lz={lz:+.1f}] {text}"
        )
    return prefixes


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray | None, tokenizer, max_len: int = 384):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding=False,
            return_tensors=None,
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(pad_token_id: int):
    def collate(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        for x in batch:
            pad_len = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out
    return collate


class MeanCLSPoolClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, grad_ckpt: bool = True):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.output_hidden_states = False
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        if grad_ckpt and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        hidden = self.config.hidden_size
        self.norm = nn.LayerNorm(hidden * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in [0.1, 0.2, 0.3, 0.4, 0.5]])
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # (B, L, H)
        cls_h = h[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        mean_h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = self.norm(torch.cat([cls_h, mean_h], dim=-1))
        logits = sum(self.fc(d(feat)) for d in self.dropouts) / len(self.dropouts)
        return logits


def get_optimizer_params(model: nn.Module, lr: float, head_lr: float, weight_decay: float = 0.01, llrd: float = 0.92):
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias"]
    head_params = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
    backbone_params = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.")]

    # Determine number of transformer layers
    n_layers = getattr(model.config, "num_hidden_layers", 12)
    groups = []

    # Head
    groups.append({
        "params": [p for n, p in head_params if not any(nd in n for nd in no_decay)],
        "lr": head_lr, "weight_decay": weight_decay,
    })
    groups.append({
        "params": [p for n, p in head_params if any(nd in n for nd in no_decay)],
        "lr": head_lr, "weight_decay": 0.0,
    })

    # Backbone with LLRD
    layer_buckets = {}
    for n, p in backbone_params:
        layer_id = 0
        if "embeddings" in n:
            layer_id = 0
        else:
            for part in n.split("."):
                if part.isdigit():
                    layer_id = int(part) + 1
                    break
            else:
                layer_id = n_layers + 1
        layer_buckets.setdefault(layer_id, []).append((n, p))

    for lid, named_ps in layer_buckets.items():
        scale = llrd ** (n_layers + 1 - lid)
        layer_lr = lr * scale
        groups.append({
            "params": [p for n, p in named_ps if not any(nd in n for nd in no_decay)],
            "lr": layer_lr, "weight_decay": weight_decay,
        })
        groups.append({
            "params": [p for n, p in named_ps if any(nd in n for nd in no_decay)],
            "lr": layer_lr, "weight_decay": 0.0,
        })

    return [g for g in groups if len(g["params"]) > 0]


@torch.no_grad()
def predict_loader(model, loader, device, amp_dtype):
    model.eval()
    all_logits = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids, attention_mask)
        all_logits.append(logits.float().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    # Softmax
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def train_cv(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP dtype: {amp_dtype} | Model: {args.model_name}", flush=True)

    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate_fn = make_collate_fn(tokenizer.pad_token_id or 0)

    oof_probs = np.zeros((len(df), n_classes), dtype=np.float64)
    save_dir = MODELS_DIR / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for fold in range(N_SPLITS):
        if args.folds is not None and fold not in args.folds:
            continue
        seed_everything(args.seed + fold)
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        if args.add_style_prefix:
            tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
            va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)
            tr_texts = make_style_prefixes(texts[tr_idx], tr_cids)
            va_texts = make_style_prefixes(texts[va_idx], va_cids)
        else:
            tr_texts = texts[tr_idx].tolist()
            va_texts = texts[va_idx].tolist()

        tr_ds = TextDataset(tr_texts, y[tr_idx], tokenizer, max_len=args.max_len)
        va_ds = TextDataset(va_texts, y[va_idx], tokenizer, max_len=args.max_len)

        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)

        model = MeanCLSPoolClassifier(args.model_name, n_classes, grad_ckpt=args.grad_ckpt).to(device)
        opt_params = get_optimizer_params(model, lr=args.lr, head_lr=args.lr * 5.0, weight_decay=0.01, llrd=args.llrd)
        optimizer = torch.optim.AdamW(opt_params)

        steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

        best_ll = 1e9
        best_probs = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            tr_loss = 0.0
            for step, batch in enumerate(tr_loader, 1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(input_ids, attention_mask)
                    loss = criterion(logits, labels) / args.grad_accum

                scaler.scale(loss).backward()
                tr_loss += loss.item() * args.grad_accum

                if step % args.grad_accum == 0 or step == len(tr_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()

            va_probs = predict_loader(model, va_loader, device, amp_dtype)
            va_ll = log_loss(y[va_idx], np.clip(va_probs, 1e-15, 1.0), labels=list(range(n_classes)))
            va_acc = balanced_accuracy_score(y[va_idx], va_probs.argmax(axis=1))
            print(
                f"[Fold {fold} Ep {epoch}/{args.epochs}] tr_loss={tr_loss/len(tr_loader):.4f} | "
                f"val_ll={va_ll:.4f} | val_bal_acc={va_acc:.4f} ({time.time()-t0:.0f}s)",
                flush=True,
            )
            if va_ll < best_ll:
                best_ll = va_ll
                best_probs = va_probs
                if args.save_models:
                    torch.save(model.state_dict(), save_dir / f"fold{fold}.pt")

        oof_probs[va_idx] = best_probs
        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    if args.folds is None:
        print(f"\n=== {args.tag} FULL 5-FOLD OOF ===")
        evaluate_oof(y, oof_probs, classes)
        all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_probs, all_cids))
        oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof_probs, true_pids))
        sim = simulate_skewed_test_subsets(y, oof_probs, all_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)
        print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")
        print(f"  Skewed-test sim: raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")
        np.save(OOF_DIR / f"{args.tag}_oof.npy", oof_probs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="roberta-base")
    p.add_argument("--tag", type=str, default="roberta_base")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--llrd", type=float, default=0.92)
    p.add_argument("--max_len", type=int, default=384)
    p.add_argument("--label_smoothing", type=float, default=0.03)
    p.add_argument("--add_style_prefix", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--save_models", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    train_cv(p.parse_args())
