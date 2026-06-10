import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import joblib

# ---------- 1) Load & prepare data ----------
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")

train_df = train_df.sample(5000, random_state=42)
val_df = val_df.sample(1000, random_state=42)

train_df["label"] = train_df["label"].astype(int)
val_df["label"] = val_df["label"].astype(int)

print("Train shape:", train_df.shape)
print("Val shape:", val_df.shape)

# ---------- 2) Fuzzy Logic Feature ----------
extravagant_words = {
    "fantastic", "amazing", "best", "wonderful", "exquisite",
    "phenomenal", "spectacular", "magnificent", "splendid",
    "breathtaking", "luxurious", "opulent", "grandiose",
    "majestic", "sumptuous", "lavish", "glorious", "regal",
    "dazzling", "awful", "disgusting", "horrible", "terrible"
}

MAX_EXTRAVAGANT = 10
SCALE = 5

def fuzzy_extravagance_score(text: str) -> float:
    tokens = text.lower().split()
    count = sum(1 for t in tokens if t.strip(".,!?;:") in extravagant_words)
    if count == 0:
        return 0.0
    return 1.0 - np.exp(-SCALE * count / MAX_EXTRAVAGANT)

# Add fuzzy scores
train_df["fuzzy_score"] = train_df["text_"].astype(str).apply(fuzzy_extravagance_score)
val_df["fuzzy_score"] = val_df["text_"].astype(str).apply(fuzzy_extravagance_score)

print(" Fuzzy scores added!")

# ---------- 3) Dataset class (with fuzzy) ----------
class ReviewsDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=64):
        self.texts = df["text_"].astype(str).tolist()
        self.labels = df["label"].tolist()
        self.fuzzy = df["fuzzy_score"].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = int(self.labels[idx])
        fuzzy = self.fuzzy[idx]

        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        item["fuzzy"] = torch.tensor(fuzzy, dtype=torch.float32)
        return item

# ---------- 4) Train RoBERTa (YOUR ORIGINAL CODE) ----------
print("\n Training RoBERTa...")

tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
model = RobertaForSequenceClassification.from_pretrained(
    "roberta-base", num_labels=2
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

BATCH_SIZE = 16
EPOCHS = 2
MAX_LEN = 64

train_dataset = ReviewsDataset(train_df, tokenizer, max_len=MAX_LEN)
val_dataset = ReviewsDataset(val_df, tokenizer, max_len=MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

def eval_model(model, data_loader):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=labels
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    print("Val Accuracy:", acc)
    print("Val F1:", f1)
    print("\nClassification report:\n", classification_report(all_labels, all_preds, digits=4))
    return acc, f1

# Training loop
for epoch in range(1, EPOCHS + 1):
    print(f"\n==== Epoch {epoch}/{EPOCHS} ====")
    model.train()
    epoch_loss = 0.0

    for i, batch in enumerate(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"]
        )
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

        if (i + 1) % 20 == 0:
            print(f"  Batch {i+1} processed")

    avg_loss = epoch_loss / (i + 1)
    print(f"Train Loss: {avg_loss:.4f}")
    eval_model(model, val_loader)

# Save RoBERTa
save_dir = "roberta_fake_review_model_simple"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"\n RoBERTa saved to: {save_dir}")

# ---------- 5) EXTRACT FEATURES for SVM Fusion ----------
print("\n🔍 Extracting RoBERTa CLS + Fuzzy features for SVM...")

model.eval()
def get_features_and_labels(data_loader):
    all_feats = []
    all_labels = []
    all_fuzzy = []

    with torch.no_grad():
        for batch in data_loader:
            fuzzy = batch["fuzzy"].cpu().numpy()
            labels = batch["labels"].cpu().numpy()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # CLS embeddings from RoBERTa base
            outputs = model.roberta(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # [batch, 768]

            all_feats.append(cls_emb)
            all_labels.append(labels)
            all_fuzzy.append(fuzzy)

    feats = np.vstack(all_feats)
    labels = np.concatenate(all_labels)
    fuzzy_vals = np.concatenate(all_fuzzy).reshape(-1, 1)
    return feats, fuzzy_vals, labels

# Extract features
X_train_cls, train_fuzzy, y_train = get_features_and_labels(train_loader)
X_val_cls, val_fuzzy, y_val = get_features_and_labels(val_loader)

# ---------- 6) FUSE: RoBERTa CLS (768) + Fuzzy (1) = 769 features ----------
X_train_fused = np.hstack([X_train_cls, train_fuzzy])
X_val_fused = np.hstack([X_val_cls, val_fuzzy])

print(f"Fused Train shape: {X_train_fused.shape}")
print(f"Fused Val shape:   {X_val_fused.shape}")

# ---------- 7) SVM FUSION ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_fused)
X_val_scaled = scaler.transform(X_val_fused)

svm_fusion = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
svm_fusion.fit(X_train_scaled, y_train)

# ---------- 8) FINAL RESULTS ----------
y_pred = svm_fusion.predict(X_val_scaled)

print("\n" + "="*70)
print(" FINAL SVM + RoBERTa CLS + Fuzzy Fusion Results")
print("="*70)
print(f" Fusion Accuracy: {accuracy_score(y_val, y_pred):.4f}")
print(f"Fusion F1:       {f1_score(y_val, y_pred):.4f}")
print("\nDetailed Report:")
print(classification_report(y_val, y_pred, digits=4, target_names=['OR', 'CG']))

# ---------- 9) SAVE FUSION MODEL ----------
joblib.dump(svm_fusion, 'svm_roberta_fuzzy_fusion.pkl')
joblib.dump(scaler, 'svm_scaler.pkl')
print("\n Fusion model saved: svm_roberta_fusion.pkl")

print("\n COMPLETE: RoBERTa Training + Fuzzy + SVM Fusion!")
