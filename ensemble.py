"""
Multi-Model Ensemble Script
============================
Trains multiple pretrained models and ensembles their predictions
for maximum balanced accuracy.

Usage: python ensemble.py
"""

import os
import re
import gc
import json
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_cosine_schedule_with_warmup
from tqdm import tqdm
from copy import deepcopy

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ============================================================
# SHARED CONFIG & CLASSES (same as train.py)
# ============================================================
LABEL2ID = {
    "Anggaran": 0, "Kualitas Pangan": 1, "Distribusi": 2, "Ekonomi": 3,
    "Tata Kelola": 4, "Sasaran Penerima": 5, "Politik": 6, "Lainnya": 7,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = 8
DATA_DIR = "dataset"
OUTPUT_DIR = "outputs"

# Models to ensemble — tuned for 6GB VRAM (RTX 4050 / 3060 / etc.)
# Large models (xlm-roberta-large, indobert-large-p2) require 16GB+, skip.
MODELS = [
    {
        "name": "indobenchmark/indobert-base-p1",
        "max_length": 128,
        "batch_size": 8,
        "lr": 2e-5,
        "epochs": 10,
        "weight": 0.55,
    },
    {
        "name": "xlm-roberta-base",
        "max_length": 128,
        "batch_size": 8,   # smaller batch to stay within 6GB
        "lr": 2e-5,
        "epochs": 10,
        "weight": 0.45,
    },
]

SEED = 42
N_FOLDS = 5
GRADIENT_ACCUMULATION = 4  # effective batch = 32 dengan batch_size=8
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.05
FGM_EPSILON = 0.5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'^RT\s+', '', text)
    text = re.sub(r'#(\w+)', lambda m: re.sub(r'([a-z])([A-Z])', r'\1 \2', m.group(1)), text)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text if len(text) >= 3 else ""


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx], max_length=self.max_length,
            padding="max_length", truncation=True, return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class Classifier(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 + i*0.02) for i in range(5)])
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "roberta" not in self.config.model_type:
            kwargs["token_type_ids"] = token_type_ids
        out = self.backbone(**kwargs).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        if self.training:
            return torch.mean(torch.stack([self.classifier(d(pooled)) for d in self.dropouts]), 0)
        return self.classifier(pooled)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        nc = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        if self.label_smoothing > 0:
            smooth = torch.full_like(logits, self.label_smoothing / (nc - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            ce = -(smooth * log_probs).sum(-1)
            pt = (smooth * probs).sum(-1)
        else:
            ce = F.nll_loss(log_probs, targets, reduction='none')
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = ((1 - pt) ** self.gamma) * ce
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[targets]
        return loss.mean()


class FGM:
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=0.5):
        for name, param in self.model.named_parameters():
            if param.requires_grad and 'word_embeddings' in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    param.data.add_(epsilon * param.grad / norm)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


def train_single_model(model_cfg, df_train, df_test, device, class_weights_tensor):
    """Train one model with full K-Fold CV and return test probabilities."""
    print(f"\n{'#'*60}")
    print(f"  MODEL: {model_cfg['name']}")
    print(f"  Weight in ensemble: {model_cfg['weight']}")
    print(f"{'#'*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    texts = df_train["clean_text"].values
    labels = df_train["label_id"].values
    test_texts = df_test["clean_text"].values

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    test_probs = np.zeros((len(df_test), NUM_CLASSES))
    oof_probs = np.zeros((len(df_train), NUM_CLASSES))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        print(f"\n  Fold {fold+1}/{N_FOLDS}")
        set_seed(SEED + fold)

        train_ds = TweetDataset(texts[train_idx], labels[train_idx], tokenizer, model_cfg["max_length"])
        val_ds = TweetDataset(texts[val_idx], labels[val_idx], tokenizer, model_cfg["max_length"])
        test_ds = TweetDataset(test_texts, None, tokenizer, model_cfg["max_length"])

        train_loader = DataLoader(train_ds, batch_size=model_cfg["batch_size"],
                                  shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=model_cfg["batch_size"]*2,
                                num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=model_cfg["batch_size"]*2,
                                 num_workers=0, pin_memory=True)

        model = Classifier(model_cfg["name"], NUM_CLASSES).to(device)
        optimizer = torch.optim.AdamW([
            {"params": [p for n, p in model.backbone.named_parameters()
                        if "bias" not in n and "LayerNorm" not in n],
             "lr": model_cfg["lr"], "weight_decay": 0.01},
            {"params": [p for n, p in model.backbone.named_parameters()
                        if "bias" in n or "LayerNorm" in n],
             "lr": model_cfg["lr"], "weight_decay": 0.0},
            {"params": model.classifier.parameters(),
             "lr": model_cfg["lr"] * 10, "weight_decay": 0.01},
        ])

        total_steps = len(train_loader) // GRADIENT_ACCUMULATION * model_cfg["epochs"]
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
        criterion = FocalLoss(FOCAL_GAMMA, class_weights_tensor, LABEL_SMOOTHING)
        fgm = FGM(model)
        scaler = GradScaler() if device.type == "cuda" else None

        best_score, best_state = 0, None
        for epoch in range(model_cfg["epochs"]):
            model.train()
            total_loss = 0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader):
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labs = batch["labels"].to(device)
                ttids = batch.get("token_type_ids")
                if ttids is not None:
                    ttids = ttids.to(device)

                if scaler:
                    with autocast():
                        loss = criterion(model(ids, mask, ttids), labs) / GRADIENT_ACCUMULATION
                    scaler.scale(loss).backward()
                else:
                    loss = criterion(model(ids, mask, ttids), labs) / GRADIENT_ACCUMULATION
                    loss.backward()

                # FGM
                fgm.attack(FGM_EPSILON)
                if scaler:
                    with autocast():
                        loss_adv = criterion(model(ids, mask, ttids), labs) / GRADIENT_ACCUMULATION
                    scaler.scale(loss_adv).backward()
                else:
                    loss_adv = criterion(model(ids, mask, ttids), labs) / GRADIENT_ACCUMULATION
                    loss_adv.backward()
                fgm.restore()

                total_loss += loss.item() * GRADIENT_ACCUMULATION

                if (step + 1) % GRADIENT_ACCUMULATION == 0:
                    if scaler:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            # Evaluate
            model.eval()
            all_preds, all_labels_val = [], []
            all_val_probs = []
            with torch.no_grad():
                for batch in val_loader:
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    ttids = batch.get("token_type_ids")
                    if ttids is not None:
                        ttids = ttids.to(device)
                    logits = model(ids, mask, ttids)
                    probs = F.softmax(logits, dim=-1)
                    all_preds.append(logits.argmax(-1).cpu().numpy())
                    all_val_probs.append(probs.cpu().numpy())
                    all_labels_val.append(batch["labels"].numpy())

            val_preds = np.concatenate(all_preds)
            val_probs_arr = np.concatenate(all_val_probs)
            val_labels_arr = np.concatenate(all_labels_val)
            score = balanced_accuracy_score(val_labels_arr, val_preds)
            print(f"    Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | BA: {score:.4f}")

            if score > best_score:
                best_score = score
                best_state = deepcopy(model.state_dict())

        fold_scores.append(best_score)
        model.load_state_dict(best_state)

        # OOF
        model.eval()
        val_probs_list = []
        with torch.no_grad():
            for batch in val_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                ttids = batch.get("token_type_ids")
                if ttids is not None:
                    ttids = ttids.to(device)
                val_probs_list.append(F.softmax(model(ids, mask, ttids), -1).cpu().numpy())
        oof_probs[val_idx] = np.concatenate(val_probs_list)

        # Test
        test_probs_list = []
        with torch.no_grad():
            for batch in test_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                ttids = batch.get("token_type_ids")
                if ttids is not None:
                    ttids = ttids.to(device)
                test_probs_list.append(F.softmax(model(ids, mask, ttids), -1).cpu().numpy())
        test_probs += np.concatenate(test_probs_list) / N_FOLDS

        del model, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_score = balanced_accuracy_score(labels, oof_probs.argmax(1))
    print(f"\n  {model_cfg['name']} Results:")
    print(f"    Fold scores: {[f'{s:.4f}' for s in fold_scores]}")
    print(f"    Mean: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"    OOF BA: {oof_score:.4f}")

    return test_probs, oof_probs, oof_score


def optimize_ensemble_weights(all_oof_probs, labels):
    """Grid search for optimal ensemble weights."""
    print("\n  Optimizing ensemble weights...")
    best_score = 0
    best_weights = None
    n_models = len(all_oof_probs)

    # Coarse grid search
    from itertools import product
    steps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for weights in product(steps, repeat=n_models):
        if abs(sum(weights) - 1.0) > 0.01 or sum(weights) == 0:
            continue
        blended = sum(w * p for w, p in zip(weights, all_oof_probs))
        score = balanced_accuracy_score(labels, blended.argmax(1))
        if score > best_score:
            best_score = score
            best_weights = weights

    print(f"  Optimal weights: {best_weights} -> BA: {best_score:.4f}")
    return best_weights, best_score


def apply_thresholds(probs, thresholds):
    return (probs / np.array(thresholds)).argmax(axis=1)


def optimize_thresholds(oof_probs, oof_labels, n_classes=NUM_CLASSES):
    thresholds = np.ones(n_classes)
    baseline = balanced_accuracy_score(oof_labels, oof_probs.argmax(1))
    print(f"\n  Threshold optimization baseline BA: {baseline:.4f}")

    for cls in range(n_classes):
        best_t, best_score = 1.0, balanced_accuracy_score(
            oof_labels, apply_thresholds(oof_probs, thresholds)
        )
        for t in np.arange(0.2, 2.1, 0.1):
            t = round(t, 1)
            trial = thresholds.copy()
            trial[cls] = t
            score = balanced_accuracy_score(oof_labels, apply_thresholds(oof_probs, trial))
            if score > best_score:
                best_score, best_t = score, t
        thresholds[cls] = best_t
        if abs(best_t - 1.0) > 0.05:
            print(f"    {ID2LABEL[cls]}: t={best_t:.1f} -> BA={best_score:.4f}")

    final = balanced_accuracy_score(oof_labels, apply_thresholds(oof_probs, thresholds))
    print(f"  After optimization: {final:.4f} (delta: {final - baseline:+.4f})")
    return thresholds


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df_train = pd.read_excel(os.path.join(DATA_DIR, "case_1_labeled_data.xlsx"))
    df_test = pd.read_excel(os.path.join(DATA_DIR, "case_1_text_to_predict.xlsx"))
    df_template = pd.read_excel(os.path.join(DATA_DIR, "case_1_template_sheet.xlsx"))

    df_train["clean_text"] = df_train["full_text"].apply(preprocess_text)
    df_test["clean_text"] = df_test["full_text"].apply(preprocess_text)
    df_train["label_id"] = df_train["label"].map(LABEL2ID)

    labels = df_train["label_id"].values
    class_weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=labels)
    cw_tensor = torch.tensor(class_weights, dtype=torch.float32)

    all_test_probs = []
    all_oof_probs = []
    model_scores = []
    model_weights = []

    for mcfg in MODELS:
        try:
            test_p, oof_p, score = train_single_model(mcfg, df_train, df_test, device, cw_tensor)
            all_test_probs.append(test_p)
            all_oof_probs.append(oof_p)
            model_scores.append(score)
            model_weights.append(mcfg["weight"])
        except Exception as e:
            print(f"  ERROR with {mcfg['name']}: {e}")
            continue

    if not all_test_probs:
        print("No models trained successfully!")
        return

    # Try weight optimization
    if len(all_oof_probs) > 1:
        opt_weights, opt_score = optimize_ensemble_weights(all_oof_probs, labels)
        # Use optimized weights if better
        default_blended = sum(w * p for w, p in zip(model_weights, all_oof_probs))
        default_score = balanced_accuracy_score(labels, default_blended.argmax(1))
        print(f"\n  Default weights BA: {default_score:.4f}")
        print(f"  Optimized weights BA: {opt_score:.4f}")

        if opt_score > default_score:
            final_weights = opt_weights
            print("  Using optimized weights.")
        else:
            final_weights = model_weights
            print("  Using default weights.")
    else:
        final_weights = [1.0]

    # Final ensemble
    total_w = sum(final_weights)
    final_weights = [w / total_w for w in final_weights]
    ensemble_probs = sum(w * p for w, p in zip(final_weights, all_test_probs))

    # Per-class threshold optimization on ensemble OOF
    ensemble_oof = sum(w * p for w, p in zip(final_weights, all_oof_probs))
    print("\n  Optimizing thresholds on ensemble OOF...")
    thresholds = optimize_thresholds(ensemble_oof, labels)

    test_preds = apply_thresholds(ensemble_probs, thresholds)
    test_labels = [ID2LABEL[p] for p in test_preds]

    print(f"\n  Final prediction distribution:")
    print(pd.Series(test_labels).value_counts().to_string())

    ekonomi_count = (test_preds == LABEL2ID["Ekonomi"]).sum()
    if ekonomi_count < 30:
        print(f"\n  WARNING: Ekonomi predicted only {ekonomi_count}x — threshold may be too high.")
    else:
        print(f"  Ekonomi: {ekonomi_count} predictions [OK]")

    # Save submission
    df_template["label"] = test_labels
    sub_path = os.path.join(OUTPUT_DIR, "submission_ensemble.xlsx")
    df_template.to_excel(sub_path, index=False)
    print(f"\n  Ensemble submission saved: {sub_path}")

    # Save detailed results
    thresholds_out = {ID2LABEL[i]: float(thresholds[i]) for i in range(NUM_CLASSES)}
    results = {
        "models": [m["name"] for m in MODELS[:len(model_scores)]],
        "oof_scores": model_scores,
        "ensemble_weights": list(final_weights),
        "thresholds": thresholds_out,
    }
    with open(os.path.join(OUTPUT_DIR, "ensemble_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "thresholds_ensemble.json"), "w") as f:
        json.dump(thresholds_out, f, indent=2)
    print(f"  Thresholds: {thresholds_out}")


if __name__ == "__main__":
    main()
