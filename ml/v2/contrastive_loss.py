#!/usr/bin/env python3
"""Layer-freezing helper, pairwise margin loss, and fold-disjoint twin sampling."""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


def _find_layers(module):
    enc = getattr(module, "encoder", None)
    if enc is not None and isinstance(getattr(enc, "layers", None), (nn.ModuleList, list, tuple)):
        return enc.layers
    layers = getattr(module, "layers", None)
    if isinstance(layers, (nn.ModuleList, list, tuple)):
        return layers
    inner = getattr(module, "model", None)
    if inner is not None:
        layers = getattr(inner, "layers", None)
        if isinstance(layers, (nn.ModuleList, list, tuple)):
            return layers
    return None


def _freeze_embeddings(module):
    seen = set()
    for name in ("embeddings", "emb_ln"):
        sub = getattr(module, name, None)
        if isinstance(sub, nn.Module) and id(sub) not in seen:
            sub.requires_grad_(False)
            seen.add(id(sub))
    inner = getattr(module, "model", None)
    if isinstance(inner, nn.Module):
        for name in ("embeddings", "emb_ln"):
            sub = getattr(inner, name, None)
            if isinstance(sub, nn.Module) and id(sub) not in seen:
                sub.requires_grad_(False)
                seen.add(id(sub))


def freeze_bottom_layers(backbone, num_frozen_layers=6):
    if num_frozen_layers < 0:
        raise ValueError("num_frozen_layers must be >= 0")
    layers = _find_layers(backbone)
    base = backbone
    if layers is None and hasattr(backbone, "backbone"):
        base = backbone.backbone
        layers = _find_layers(base)
    if layers is None and num_frozen_layers > 0:
        raise ValueError("could not locate transformer layer list on backbone")
    _freeze_embeddings(base)
    if base is not backbone:
        _freeze_embeddings(backbone)
    total_layers = len(layers) if layers is not None else 0
    frozen_layers = 0
    if layers is not None:
        frozen_layers = min(int(num_frozen_layers), total_layers)
        for layer in list(layers)[:frozen_layers]:
            if isinstance(layer, nn.Module):
                layer.requires_grad_(False)
    frozen_params = 0
    trainable_params = 0
    for p in backbone.parameters():
        if p.requires_grad:
            trainable_params += p.numel()
        else:
            frozen_params += p.numel()
    return {
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "frozen_layers": frozen_layers,
        "total_layers": total_layers,
    }


def pairwise_margin_loss(z_weak, z_strong, margin=1.0):
    if z_weak.shape != z_strong.shape:
        raise ValueError("z_weak and z_strong must have the same shape")
    if z_weak.numel() == 0:
        raise ValueError("empty tensors are not allowed")
    return F.relu(margin - (z_weak - z_strong)).mean()


def _row_repo(row):
    return row.get("repo_id") or (row.get("record") or {}).get("repo_id")


def _build_parent_index(train_rows):
    by_id = {}
    by_test_id = {}
    test_id_counts = {}
    for r in train_rows:
        rid = r.get("id")
        if rid is not None:
            by_id[str(rid)] = r
        tid = r.get("test_id") or (r.get("record") or {}).get("test_id")
        if tid is not None:
            s = str(tid)
            test_id_counts[s] = test_id_counts.get(s, 0) + 1
            by_test_id[s] = r
    unique_by_test_id = {k: v for k, v in by_test_id.items() if test_id_counts[k] == 1}
    return by_id, unique_by_test_id


def select_train_twins_for_fold(train_rows, twins, val_repos):
    val = set(val_repos or ())
    by_id, unique_by_test_id = _build_parent_index(train_rows)
    kept = []
    for t in twins:
        pid = t.get("parent_id")
        parent = by_id.get(str(pid)) if pid is not None else None
        if parent is None:
            ptid = t.get("parent_test_id")
            if ptid is not None:
                parent = unique_by_test_id.get(str(ptid))
        if parent is None:
            continue
        if _row_repo(t) in val or _row_repo(parent) in val:
            continue
        tc = dict(t)
        tc["parent_id"] = str(parent["id"])
        kept.append(tc)
    return kept


class ContrastivePairSampler:
    """Deterministic mini-batch sampler that co-locates (strong_parent, weak_twin) pairs."""

    def __init__(self, train_rows, fold_twins, batch_size, seed=0, pairs_per_batch=1):
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        self.train_rows = list(train_rows)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.pairs_per_batch = max(0, min(int(pairs_per_batch), self.batch_size // 2))
        self._rows_by_id = {}
        for r in self.train_rows:
            rid = r.get("id")
            if rid is not None and str(rid) not in self._rows_by_id:
                self._rows_by_id[str(rid)] = r
        self.twins = [t for t in fold_twins if t.get("parent_id") is not None and str(t.get("parent_id")) in self._rows_by_id]
        self.twins.sort(key=lambda t: (str(t.get("parent_id")), str(t.get("id"))))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        n = math.ceil(len(self.train_rows) / self.batch_size) if self.train_rows else 1
        if self.pairs_per_batch and self.twins:
            n = max(n, math.ceil(len(self.twins) / self.pairs_per_batch))
        return max(1, n)

    def __iter__(self):
        rng = random.Random(self.seed * 1000003 + self.epoch)
        order = list(self.train_rows)
        rng.shuffle(order)
        twins = list(self.twins)
        rng.shuffle(twins)
        cursor = 0
        for b in range(len(self)):
            rows = []
            pairs = []
            used_ids = set()
            for _ in range(self.pairs_per_batch):
                if not twins:
                    break
                t = twins[cursor % len(twins)]
                cursor += 1
                strong = self._rows_by_id[str(t["parent_id"])]
                sp = len(rows)
                rows.append(strong)
                wp = len(rows)
                rows.append(t)
                pairs.append((sp, wp))
                if strong.get("id") is not None:
                    used_ids.add(strong.get("id"))
            fill_idx = b * self.batch_size
            scanned = 0
            while len(rows) < self.batch_size and order and scanned < len(order) * 2:
                cand = order[fill_idx % len(order)]
                fill_idx += 1
                scanned += 1
                if cand.get("id") in used_ids:
                    continue
                rows.append(cand)
                if cand.get("id") is not None:
                    used_ids.add(cand.get("id"))
            yield {
                "rows": rows,
                "pair_positions": pairs,
                "strong_rows": [rows[p[0]] for p in pairs],
                "weak_rows": [rows[p[1]] for p in pairs],
            }


class StratifiedTwinPairBatcher:
    """Language-balanced auxiliary (strong_parent, weak_twin) pair queue kept outside dual_loss."""

    def __init__(self, train_rows, fold_twins, seed=0, pairs_per_batch=1):
        self.seed = int(seed)
        self.pairs_per_batch = max(0, int(pairs_per_batch))
        self._rows_by_id = {}
        for r in train_rows:
            rid = r.get("id")
            if rid is not None and str(rid) not in self._rows_by_id:
                self._rows_by_id[str(rid)] = r
        self._by_lang = {}
        for t in fold_twins:
            pid = t.get("parent_id")
            if pid is None or str(pid) not in self._rows_by_id:
                continue
            lang = str(t.get("language") or (t.get("record") or {}).get("language") or "unknown").lower()
            self._by_lang.setdefault(lang, []).append(t)
        for lang in self._by_lang:
            self._by_lang[lang].sort(key=lambda t: (str(t.get("parent_id")), str(t.get("id"))))
        self._langs = sorted(self._by_lang)
        self._cursors = {lang: 0 for lang in self._langs}
        self._lang_cursor = 0
        self._order = {lang: list(self._by_lang[lang]) for lang in self._langs}
        self.epoch = 0

    @property
    def total_pairs(self):
        return sum(len(v) for v in self._by_lang.values())

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        rng = random.Random(self.seed * 1000003 + self.epoch)
        self._langs = sorted(self._by_lang)
        rng.shuffle(self._langs)
        self._lang_cursor = 0
        self._order = {}
        self._cursors = {}
        for lang in self._langs:
            items = list(self._by_lang[lang])
            rng.shuffle(items)
            self._order[lang] = items
            self._cursors[lang] = 0

    def next_pairs(self, k=None):
        if k is None:
            k = self.pairs_per_batch
        k = int(k)
        if k <= 0 or not self._langs:
            return [], []
        strong_rows = []
        weak_rows = []
        for _ in range(k):
            lang = self._langs[self._lang_cursor % len(self._langs)]
            self._lang_cursor += 1
            items = self._order[lang]
            idx = self._cursors[lang] % len(items)
            self._cursors[lang] += 1
            t = items[idx]
            strong_rows.append(self._rows_by_id[str(t["parent_id"])])
            weak_rows.append(t)
        return strong_rows, weak_rows
