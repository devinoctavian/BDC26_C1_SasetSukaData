"""
MBG Tweet Classification - Competition Solution
=================================================
Multiclass text classification of Indonesian tweets about Makan Bergizi Gratis (MBG).
Uses IndoBERT with Stratified K-Fold, class-weighted focal loss, and ensemble prediction.
Optimized for Balanced Accuracy.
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
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer, AutoModel, AutoConfig,
    get_cosine_schedule_with_warmup
)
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
# CONFIG
# ============================================================
class CFG:
    seed = 42
    n_folds = 5
    # Model choices (ranked by expected performance):
    # 1. xlm-roberta-large      - Best multilingual, but heavy
    # 2. xlm-roberta-base        - Good balance of performance/speed
    # 3. indobenchmark/indobert-large-p2 - Indonesian-specific large
    # 4. indobenchmark/indobert-base-p1  - Indonesian-specific base
    # 5. answerdotai/ModernBERT-base     - Modern architecture
    model_name = "indobenchmark/indobert-base-p1"  # fits in 6GB VRAM
    max_length = 128
    batch_size = 8                  # kecil untuk 6GB laptop GPU (display pakai ~1.5GB)
    lr = 2e-5
    weight_decay = 0.01
    epochs = 10
    warmup_ratio = 0.1
    gradient_accumulation_steps = 4  # effective batch = 32
    max_grad_norm = 1.0
    focal_loss_gamma = 2.0
    label_smoothing = 0.05
    # FGM adversarial training — matikan untuk hemat VRAM di 6GB
    use_fgm = False
    fgm_epsilon = 0.5
    # Pseudo-labeling (self-training with own model, no LLM)
    use_pseudo_labeling = True
    pseudo_threshold = 0.95
    pseudo_epochs = 3
    # Minority class augmentation (word dropout, no external data)
    augment_minority = True
    augment_threshold = 500  # augment classes with fewer than this many samples
    # Paths
    data_dir = "dataset"
    output_dir = "outputs"
    model_dir = "models"

LABEL2ID = {
    "Anggaran": 0,
    "Kualitas Pangan": 1,
    "Distribusi": 2,
    "Ekonomi": 3,
    "Tata Kelola": 4,
    "Sasaran Penerima": 5,
    "Politik": 6,
    "Lainnya": 7,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = len(LABEL2ID)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# TEXT PREPROCESSING
# ============================================================
def preprocess_text(text):
    """Clean Indonesian tweets while preserving semantic content."""
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove @mentions but keep the context
    text = re.sub(r'@\w+', '', text)
    # Remove RT prefix
    text = re.sub(r'^RT\s+', '', text)
    # Convert hashtags: #MakanBergizi -> Makan Bergizi
    text = re.sub(r'#(\w+)', lambda m: re.sub(r'([a-z])([A-Z])', r'\1 \2', m.group(1)), text)
    # Normalize repeated chars (e.g., baguuuus -> baguus)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove very short residual texts
    if len(text) < 3:
        return ""
    return text


# ============================================================
# MINORITY CLASS AUGMENTATION
# ============================================================
def augment_minority_classes(texts, labels, threshold=500, factor=2, seed=42):
    """Word dropout augmentation for minority classes. No external data needed.

    Applied per-fold on train split only so validation stays original.
    """
    rng = np.random.RandomState(seed)
    aug_texts, aug_labels = [], []
    for cls in np.unique(labels):
        cls_mask = labels == cls
        cls_texts = texts[cls_mask]
        n = len(cls_texts)
        if n >= threshold:
            continue
        n_aug = min(n * (factor - 1), threshold - n)
        indices = rng.choice(n, n_aug, replace=(n_aug > n))
        for idx in indices:
            words = cls_texts[idx].split()
            if len(words) > 3:
                n_drop = max(1, int(len(words) * 0.15))
                drop_set = set(rng.choice(len(words), n_drop, replace=False))
                words = [w for i, w in enumerate(words) if i not in drop_set]
            aug_text = " ".join(words)
            if len(aug_text) >= 3:
                aug_texts.append(aug_text)
                aug_labels.append(cls)
    if aug_texts:
        return (
            np.concatenate([texts, np.array(aug_texts)]),
            np.concatenate([labels, np.array(aug_labels)]),
        )
    return texts, labels


# ============================================================
# DATASET
# ============================================================
class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ============================================================
# MODEL
# ============================================================
class MBGClassifier(nn.Module):
    """Transformer classifier with multi-sample dropout for robustness."""

    def __init__(self, model_name, num_classes, dropout_rate=0.1, n_dropouts=5):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        hidden_size = self.config.hidden_size
        self.n_dropouts = n_dropouts
        self.dropouts = nn.ModuleList([nn.Dropout(dropout_rate + i * 0.02) for i in range(n_dropouts)])
        self.classifier = nn.Linear(hidden_size, num_classes)
        self._init_weights(self.classifier)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "roberta" not in self.config.model_type:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        # Mean pooling over non-padding tokens
        last_hidden = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        pooled = (last_hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)
        # Multi-sample dropout
        if self.training:
            logits = torch.mean(
                torch.stack([self.classifier(drop(pooled)) for drop in self.dropouts]), dim=0
            )
        else:
            logits = self.classifier(pooled)
        return logits


# ============================================================
# FOCAL LOSS WITH LABEL SMOOTHING
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        num_classes = logits.size(-1)
        # Label smoothing
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.full_like(logits, self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        # CE loss per sample
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        if self.label_smoothing > 0:
            ce_loss = -(smooth_targets * log_probs).sum(dim=-1)
            pt = (smooth_targets * probs).sum(dim=-1)
        else:
            ce_loss = F.nll_loss(log_probs, targets, reduction='none')
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        # Focal weight
        focal_weight = (1 - pt) ** self.gamma
        loss = focal_weight * ce_loss
        # Class weight
        if self.weight is not None:
            w = self.weight.to(logits.device)
            class_w = w[targets]
            loss = loss * class_w
        return loss.mean()


# ============================================================
# FGM ADVERSARIAL TRAINING
# ============================================================
class FGM:
    """Fast Gradient Method for adversarial training."""
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=0.5, emb_name='word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                if name in self.backup:
                    param.data = self.backup[name]
        self.backup = {}


# ============================================================
# TRAINING LOOP
# ============================================================
def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, cfg, fgm=None, scaler=None):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        if scaler is not None:
            with autocast():
                logits = model(input_ids, attention_mask, token_type_ids)
                loss = criterion(logits, labels) / cfg.gradient_accumulation_steps
            scaler.scale(loss).backward()
        else:
            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits, labels) / cfg.gradient_accumulation_steps
            loss.backward()

        # FGM adversarial training
        if fgm is not None and cfg.use_fgm:
            fgm.attack(epsilon=cfg.fgm_epsilon)
            if scaler is not None:
                with autocast():
                    logits_adv = model(input_ids, attention_mask, token_type_ids)
                    loss_adv = criterion(logits_adv, labels) / cfg.gradient_accumulation_steps
                scaler.scale(loss_adv).backward()
            else:
                logits_adv = model(input_ids, attention_mask, token_type_ids)
                loss_adv = criterion(logits_adv, labels) / cfg.gradient_accumulation_steps
                loss_adv.backward()
            fgm.restore()

        total_loss += loss.item() * cfg.gradient_accumulation_steps

        if (step + 1) % cfg.gradient_accumulation_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        if "labels" in batch:
            all_labels.append(batch["labels"].numpy())

    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels) if all_labels else None
    return all_preds, all_probs, all_labels


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_probs = []
    for batch in tqdm(loader, desc="Predicting", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        logits = model(input_ids, attention_mask, token_type_ids)
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs)


# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================
def apply_thresholds(probs, thresholds):
    """Argmax on prob/threshold — shifts decision boundary per class."""
    return (probs / np.array(thresholds)).argmax(axis=1)


def optimize_thresholds(oof_probs, oof_labels, n_classes=NUM_CLASSES):
    """Sweep threshold per class on OOF to maximize balanced accuracy."""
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


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    set_seed(CFG.seed)
    os.makedirs(CFG.output_dir, exist_ok=True)
    os.makedirs(CFG.model_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    # ---- Load Data ----
    print("\n[1/7] Loading data...")
    df_train = pd.read_excel(os.path.join(CFG.data_dir, "case_1_labeled_data.xlsx"))
    df_test = pd.read_excel(os.path.join(CFG.data_dir, "case_1_text_to_predict.xlsx"))
    df_template = pd.read_excel(os.path.join(CFG.data_dir, "case_1_template_sheet.xlsx"))

    df_train["clean_text"] = df_train["full_text"].apply(preprocess_text)
    df_test["clean_text"] = df_test["full_text"].apply(preprocess_text)
    df_train["label_id"] = df_train["label"].map(LABEL2ID)

    print(f"  Train: {len(df_train)} samples")
    print(f"  Test:  {len(df_test)} samples")
    print(f"  Label distribution:\n{df_train['label'].value_counts().to_string()}")

    # ---- Compute class weights ----
    class_weights = compute_class_weight(
        "balanced", classes=np.arange(NUM_CLASSES), y=df_train["label_id"].values
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    print(f"\n  Class weights: {dict(zip(LABEL2ID.keys(), class_weights.round(3)))}")

    # ---- Tokenizer ----
    print(f"\n[2/7] Loading tokenizer: {CFG.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(CFG.model_name)

    # ---- Cross-validation ----
    print(f"\n[3/7] Starting {CFG.n_folds}-fold Stratified CV...")
    skf = StratifiedKFold(n_splits=CFG.n_folds, shuffle=True, random_state=CFG.seed)

    texts = df_train["clean_text"].values
    labels = df_train["label_id"].values
    test_texts = df_test["clean_text"].values

    oof_preds = np.zeros(len(df_train), dtype=int)
    oof_probs = np.zeros((len(df_train), NUM_CLASSES))
    test_probs_all = np.zeros((len(df_test), NUM_CLASSES))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold + 1}/{CFG.n_folds}")
        print(f"{'='*60}")

        train_texts_fold = texts[train_idx]
        train_labels_fold = labels[train_idx]
        val_texts_fold = texts[val_idx]
        val_labels_fold = labels[val_idx]

        if CFG.augment_minority:
            train_texts_fold, train_labels_fold = augment_minority_classes(
                train_texts_fold, train_labels_fold,
                threshold=CFG.augment_threshold, seed=CFG.seed + fold,
            )
            print(f"  After augmentation: {len(train_texts_fold)} train samples")

        train_dataset = TweetDataset(train_texts_fold, train_labels_fold, tokenizer, CFG.max_length)
        val_dataset = TweetDataset(val_texts_fold, val_labels_fold, tokenizer, CFG.max_length)
        test_dataset = TweetDataset(test_texts, None, tokenizer, CFG.max_length)

        train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, shuffle=True,
                                  num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size * 2, shuffle=False,
                                num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=CFG.batch_size * 2, shuffle=False,
                                 num_workers=0, pin_memory=True)

        # Model
        model = MBGClassifier(CFG.model_name, NUM_CLASSES).to(device)

        # Optimizer with layerwise LR decay
        no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
        optimizer_params = [
            {"params": [p for n, p in model.backbone.named_parameters()
                        if not any(nd in n for nd in no_decay)],
             "lr": CFG.lr, "weight_decay": CFG.weight_decay},
            {"params": [p for n, p in model.backbone.named_parameters()
                        if any(nd in n for nd in no_decay)],
             "lr": CFG.lr, "weight_decay": 0.0},
            {"params": model.classifier.parameters(),
             "lr": CFG.lr * 10, "weight_decay": CFG.weight_decay},
        ]
        optimizer = torch.optim.AdamW(optimizer_params)

        total_steps = len(train_loader) // CFG.gradient_accumulation_steps * CFG.epochs
        warmup_steps = int(total_steps * CFG.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        criterion = FocalLoss(
            gamma=CFG.focal_loss_gamma,
            weight=class_weights_tensor,
            label_smoothing=CFG.label_smoothing,
        )

        fgm = FGM(model) if CFG.use_fgm else None
        scaler = GradScaler() if device.type == "cuda" else None

        best_score = 0
        best_model_state = None
        patience = 3
        patience_counter = 0

        for epoch in range(CFG.epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                         criterion, device, CFG, fgm, scaler)
            val_preds, val_probs, val_labels_out = evaluate(model, val_loader, device)
            score = balanced_accuracy_score(val_labels_out, val_preds)

            print(f"  Epoch {epoch+1}/{CFG.epochs} | Loss: {train_loss:.4f} | "
                  f"Balanced Acc: {score:.4f}")

            if score > best_score:
                best_score = score
                best_model_state = deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience and epoch >= 4:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        print(f"  Best Fold {fold+1} Balanced Accuracy: {best_score:.4f}")
        fold_scores.append(best_score)

        # Load best model and get predictions
        model.load_state_dict(best_model_state)
        _, val_probs_best, _ = evaluate(model, val_loader, device)
        oof_preds[val_idx] = val_probs_best.argmax(axis=1)
        oof_probs[val_idx] = val_probs_best


        test_probs_fold = predict(model, test_loader, device)
        test_probs_all += test_probs_fold / CFG.n_folds

        # Save fold model
        torch.save(best_model_state, os.path.join(CFG.model_dir, f"model_fold{fold}.pt"))

        # Cleanup
        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- OOF Results ----
    print(f"\n{'='*60}")
    print(f"  CROSS-VALIDATION RESULTS")
    print(f"{'='*60}")
    overall_score = balanced_accuracy_score(labels, oof_preds)
    print(f"  Fold scores: {[f'{s:.4f}' for s in fold_scores]}")
    print(f"  Mean: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"  Overall OOF Balanced Accuracy: {overall_score:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(labels, oof_preds, target_names=list(LABEL2ID.keys())))

    # ---- Threshold Optimization ----
    print("\n[4/7] Per-class threshold optimization...")
    thresholds = optimize_thresholds(oof_probs, labels)

    # ---- Error Analysis ----
    print("\n[4b/7] Error analysis...")
    cm = confusion_matrix(labels, oof_preds)
    print("  Confusion Matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=list(LABEL2ID.keys()), columns=list(LABEL2ID.keys()))
    print(cm_df.to_string())

    # Per-class recall (what balanced accuracy measures)
    for i, label_name in ID2LABEL.items():
        recall = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"  {label_name}: recall={recall:.4f} (support={cm[i].sum()})")

    # ---- Pseudo-labeling (self-training, NOT LLM) ----
    if CFG.use_pseudo_labeling:
        print(f"\n[5/7] Pseudo-labeling with threshold={CFG.pseudo_threshold}...")
        test_max_probs = test_probs_all.max(axis=1)
        pseudo_mask = test_max_probs >= CFG.pseudo_threshold
        n_pseudo = pseudo_mask.sum()
        print(f"  {n_pseudo} test samples above threshold ({n_pseudo/len(df_test)*100:.1f}%)")

        if n_pseudo > 50:
            pseudo_texts = test_texts[pseudo_mask]
            pseudo_labels = test_probs_all[pseudo_mask].argmax(axis=1)
            print(f"  Pseudo-label distribution: {np.bincount(pseudo_labels, minlength=NUM_CLASSES)}")

            # Retrain with pseudo-labeled data
            all_texts = np.concatenate([texts, pseudo_texts])
            all_labels_combined = np.concatenate([labels, pseudo_labels])

            full_dataset = TweetDataset(all_texts, all_labels_combined, tokenizer, CFG.max_length)
            full_loader = DataLoader(full_dataset, batch_size=CFG.batch_size, shuffle=True,
                                     num_workers=0, pin_memory=True, drop_last=True)
            test_dataset = TweetDataset(test_texts, None, tokenizer, CFG.max_length)
            test_loader = DataLoader(test_dataset, batch_size=CFG.batch_size * 2, shuffle=False,
                                     num_workers=0, pin_memory=True)

            model = MBGClassifier(CFG.model_name, NUM_CLASSES).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr * 0.5, weight_decay=CFG.weight_decay)
            total_steps = len(full_loader) // CFG.gradient_accumulation_steps * CFG.pseudo_epochs
            scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
            criterion = FocalLoss(gamma=CFG.focal_loss_gamma, weight=class_weights_tensor)
            fgm = FGM(model) if CFG.use_fgm else None
            scaler = GradScaler() if device.type == "cuda" else None

            for epoch in range(CFG.pseudo_epochs):
                loss = train_one_epoch(model, full_loader, optimizer, scheduler,
                                       criterion, device, CFG, fgm, scaler)
                print(f"  Pseudo epoch {epoch+1}/{CFG.pseudo_epochs} | Loss: {loss:.4f}")

            test_probs_pseudo = predict(model, test_loader, device)
            # Blend: 60% CV ensemble + 40% pseudo-trained
            test_probs_all = 0.6 * test_probs_all + 0.4 * test_probs_pseudo

            torch.save(model.state_dict(), os.path.join(CFG.model_dir, "model_pseudo.pt"))
            del model, optimizer, scheduler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print("  Not enough high-confidence pseudo labels, skipping.")
    else:
        print("\n[5/7] Pseudo-labeling disabled.")

    # ---- Generate Predictions ----
    print("\n[6/7] Generating final predictions...")
    test_preds = apply_thresholds(test_probs_all, thresholds)
    test_labels = [ID2LABEL[p] for p in test_preds]

    print(f"  Prediction distribution:")
    pred_dist = pd.Series(test_labels).value_counts()
    print(pred_dist.to_string())

    ekonomi_count = (test_preds == LABEL2ID["Ekonomi"]).sum()
    if ekonomi_count < 30:
        print(f"\n  WARNING: Ekonomi predicted only {ekonomi_count}x/{len(test_preds)} "
              f"({ekonomi_count/len(test_preds)*100:.1f}%) — may be underrepresented. "
              f"Consider lowering threshold.")
    else:
        print(f"  Ekonomi count: {ekonomi_count} ({ekonomi_count/len(test_preds)*100:.1f}%) [OK]")

    # ---- Create Submission ----
    print("\n[7/7] Creating submission file...")
    df_template["label"] = test_labels
    submission_path = os.path.join(CFG.output_dir, "submission.xlsx")
    df_template.to_excel(submission_path, index=False)
    print(f"  Saved to: {submission_path}")

    # Also save probabilities for analysis
    probs_df = pd.DataFrame(test_probs_all, columns=list(LABEL2ID.keys()))
    probs_df.insert(0, "id", df_test["id"].values)
    probs_df.to_csv(os.path.join(CFG.output_dir, "test_probabilities.csv"), index=False)

    # Save OOF predictions
    oof_df = pd.DataFrame({
        "full_text": df_train["full_text"],
        "true_label": df_train["label"],
        "pred_label": [ID2LABEL[p] for p in oof_preds],
        "correct": df_train["label"] == [ID2LABEL[p] for p in oof_preds],
    })
    oof_df.to_csv(os.path.join(CFG.output_dir, "oof_predictions.csv"), index=False)

    # Save results summary
    results = {
        "model": CFG.model_name,
        "n_folds": CFG.n_folds,
        "fold_scores": [float(s) for s in fold_scores],
        "mean_cv_score": float(np.mean(fold_scores)),
        "std_cv_score": float(np.std(fold_scores)),
        "oof_balanced_accuracy": float(overall_score),
    }
    with open(os.path.join(CFG.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save thresholds for reproducibility / ensemble blending
    thresholds_out = {ID2LABEL[i]: float(thresholds[i]) for i in range(NUM_CLASSES)}
    with open(os.path.join(CFG.output_dir, "thresholds.json"), "w") as f:
        json.dump(thresholds_out, f, indent=2)
    print(f"  Thresholds saved: {thresholds_out}")

    print(f"\n{'='*60}")
    print(f"  DONE! OOF Balanced Accuracy: {overall_score:.4f}")
    print(f"  Submission saved: {submission_path}")
    print(f"{'='*60}")

    return overall_score


if __name__ == "__main__":
    main()
