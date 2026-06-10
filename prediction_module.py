import numpy as np
import torch
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification
import joblib

# Load models ONCE (production ready)
tokenizer = RobertaTokenizerFast.from_pretrained("roberta_fake_review_model_simple")
model = RobertaForSequenceClassification.from_pretrained("roberta_fake_review_model_simple")
svm_fusion = joblib.load('svm_roberta_fuzzy_fusion.pkl')
scaler = joblib.load('svm_scaler.pkl')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def predict(text):
    """
    96.9% ACCURATE FAKE REVIEW DETECTOR
    Returns: 'CG' (Fake) or 'OR' (Real)
    """
    # Fuzzy score
    extravagant_words = {
        "fantastic", "amazing", "best", "wonderful", "exquisite",
        "phenomenal", "spectacular", "magnificent", "splendid",
        "breathtaking", "awful", "disgusting", "horrible", "terrible"
    }
    tokens = text.lower().split()
    count = sum(1 for t in tokens if t.strip(".,!?;:") in extravagant_words)
    fuzzy = 1.0 - np.exp(-5 * count / 10) if count > 0 else 0.0
    
    # Tokenize
    enc = tokenizer(text, truncation=True, padding="max_length", 
                   max_length=64, return_tensors="pt")
    
    with torch.no_grad():
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        
        # Extract CLS embedding (exactly like training)
        outputs = model.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[0, 0, :].cpu().numpy()
        
        # Fuse features: RoBERTa CLS (768) + Fuzzy (1)
        cls_2d = cls_emb.reshape(1, -1)
        fuzzy_2d = np.array([[fuzzy]])
        fused = np.hstack([cls_2d, fuzzy_2d])
        
        # Scale + SVM predict (96.9% accuracy)
        scaled = scaler.transform(fused)
        pred = svm_fusion.predict(scaled)[0]
    
    return "CG" if pred == 1 else "OR"

# TEST IT
if __name__ == "__main__":
    tests = [
        "This product is absolutely fantastic and amazing! Best purchase ever!",
        "the product is good to use.",
        "OMG BEST PRODUCT EVER!!!!! 5 STARS!!!" * 3
    ]
    print("Review → CG/OR")
    print("-" * 30)
    for text in tests:
        print(f"{text[:40]}... → {predict(text)}")
