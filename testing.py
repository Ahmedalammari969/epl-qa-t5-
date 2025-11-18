!pip install -q bert_score nltk
!pip install -q transformers datasets accelerate peft -U bitsandbytes evaluate rouge_score
import nltk
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('omw-1.4', quiet=True)

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import Counter
from nltk.util import ngrams
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import evaluate

# --- إعدادات رئيسية ---
BEST_MODEL_PATH = "/content/drive/MyDrive/t5-finetuned-spanish-league-8bit/checkpoint-5100"
print(f"--- تحميل أفضل نموذج من المسار: {BEST_MODEL_PATH} ---")
tokenizer = AutoTokenizer.from_pretrained(BEST_MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(BEST_MODEL_PATH, device_map="auto")
model.eval()

# الخطوة 2: تحضير مجموعة بيانات الاختبار
test_dataset = dataset_dict["test"]
print(f"\n--- سيتم التقييم على {len(test_dataset)} عينة من مجموعة الاختبار ---")

# الخطوة 3: إجراء التوليد (Inference)
print("\n--- بدء توليد الإجابات لمجموعة الاختبار ---")
predictions = []
references = []
questions = []

for batch in tqdm(test_dataset.iter(batch_size=16)):
    batch_questions = ["question: " + q for q in batch["question"]]
    inputs = tokenizer(
        batch_questions, return_tensors="pt", padding=True, truncation=True, max_length=256
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=100, num_beams=4, early_stopping=True
        )

    predicted_answers = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    predictions.extend(predicted_answers)
    references.extend(batch["answer"])
    questions.extend(batch["question"]) # حفظ الأسئلة لحساب التجريد


# الخطوة 4: حساب المقاييس
print("\n--- حساب مقاييس الأداء ---")

# --- 4.1: مقاييس الجودة والدقة (ROUGE, BLEU, METEOR, BERTScore) ---
rouge_metric = evaluate.load('rouge')
bleu_metric = evaluate.load('bleu')
meteor_metric = evaluate.load('meteor')
bertscore_metric = evaluate.load('bertscore')

rouge_scores = rouge_metric.compute(predictions=predictions, references=references)
bleu_scores = bleu_metric.compute(predictions=predictions, references=references)
meteor_scores = meteor_metric.compute(predictions=predictions, references=references)
bert_scores = bertscore_metric.compute(predictions=predictions, references=references, lang="en", model_type="distilbert-base-uncased")
avg_bert_score_f1 = np.mean(bert_scores["f1"])

# --- 4.2: مقياس المطابقة التامة (Exact Match) ---
exact_match_metric = evaluate.load("exact_match")
em_score = exact_match_metric.compute(predictions=predictions, references=references)


# --- 4.4: مقاييس الطول (Length Ratio) ---
pred_lengths = [len(p.split()) for p in predictions]
ref_lengths = [len(r.split()) for r in references]
length_ratio = np.mean([p / r if r > 0 else 0 for p, r in zip(pred_lengths, ref_lengths)])

# --- 4.5: مقاييس التنوع (Diversity: Distinct-N) ---
def distinct_n(texts, n):
    if not texts:
        return 0.0
    total_ngrams = 0
    unique_ngrams = set()
    for text in texts:
        tokens = text.lower().split()
        grams = list(ngrams(tokens, n))
        unique_ngrams.update(grams)
        total_ngrams += len(grams)
    return len(unique_ngrams) / total_ngrams if total_ngrams > 0 else 0.0

pred_distinct_1 = distinct_n(predictions, 1)
ref_distinct_1 = distinct_n(references, 1)
pred_distinct_2 = distinct_n(predictions, 2)
ref_distinct_2 = distinct_n(references, 2)

# --- 4.6: مقاييس التجريد (Abstractiveness: Novel N-grams) ---
def novel_ngrams(prediction, source, n):
    source_tokens = source.lower().split()
    pred_tokens = prediction.lower().split()
    source_ngrams = set(ngrams(source_tokens, n))
    pred_ngrams = list(ngrams(pred_tokens, n))
    if not pred_ngrams:
        return 0.0
    novel_count = sum(1 for ng in pred_ngrams if ng not in source_ngrams)
    return novel_count / len(pred_ngrams)

novel_1_scores = [novel_ngrams(p, q, 1) for p, q in zip(predictions, questions)]
novel_2_scores = [novel_ngrams(p, q, 2) for p, q in zip(predictions, questions)]
avg_novel_1 = np.mean(novel_1_scores)
avg_novel_2 = np.mean(novel_2_scores)

# الخطوة 5: عرض النتائج التفصيلية
print("\n\n" + "="*20 + " النتائج النهائية للتقييم " + "="*20 + "\n")

# تجميع النتائج في DataFrame واحد
results_data = {
    "Category": [
        "Accuracy & Fluency", "Accuracy & Fluency", "Accuracy & Fluency", "Semantic Similarity", "Strict Accuracy",
        "Length", "Diversity", "Diversity", "Abstractiveness", "Abstractiveness"
    ],
    "Metric": [
        "ROUGE-L", "BLEU", "METEOR", "BERTScore-F1", "Exact Match",
        "Length Ratio", "Distinct-1 (Pred)", "Distinct-2 (Pred)", "Novel 1-grams", "Novel 2-grams"
    ],
    "Score": [
        rouge_scores['rougeL'], bleu_scores['bleu'], meteor_scores['meteor'], avg_bert_score_f1, em_score['exact_match'],
        length_ratio, pred_distinct_1, pred_distinct_2, avg_novel_1, avg_novel_2
    ],
    "Goal": [
        "Higher is Better", "Higher is Better", "Higher is Better", "Higher is Better", "Higher is Better",
        "Closer to 1.0", "Higher is Better", "Higher is Better", "Higher is Better", "Higher is Better"
    ]
}
results_df = pd.DataFrame(results_data)
print(results_df.to_string(index=False))

# عرض مقارنة التنوع
print("\n--- مقارنة التنوع (Diversity) ---")
diversity_df = pd.DataFrame({
    'Metric': ['Distinct-1', 'Distinct-2'],
    'Predicted': [pred_distinct_1, pred_distinct_2],
    'Reference': [ref_distinct_1, ref_distinct_2]
})
print(diversity_df.to_string(index=False))
print("\n(الهدف: أن تكون قيم 'Predicted' قريبة من 'Reference')")


#الخطوة 6: عرض أمثلة عشوائية
print("\n\n" + "="*20 + " عرض 5 أمثلة عشوائية " + "="*20 + "\n")
random_indices = np.random.choice(len(predictions), 5, replace=False)
for i, index in enumerate(random_indices):
    print(f"--- مثال {i+1} ---")
    print(f"❓ السؤال: {questions[index]}")
    print(f"✅ الإجابة المرجعية: {references[index]}")
    print(f"🤖 الإجابة المتوقعة: {predictions[index]}")
    print("-" * 20)
