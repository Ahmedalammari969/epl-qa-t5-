!pip install -q transformers datasets accelerate peft -U bitsandbytes evaluate rouge_score

import os
import torch
import json
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# --- إعدادات رئيسية ---
MODEL_NAME = "t5-base"
DATA_FILE_PATH = "/content/ultimate_qa_dataset_final_Premier_League.jsonl"
OUTPUT_DIR = "/content/drive/MyDrive/t5-finetuned-spanish-league-8bit" # تم تغيير اسم المجلد ليعكس دقة 8-bit

# تحقق من وجود ملف البيانات قبل المتابعة
if not os.path.exists(DATA_FILE_PATH):
    raise FileNotFoundError(
        f"لم يتم العثور على ملف البيانات '{DATA_FILE_PATH}'. "
    )

# الخطوة 3: تحميل وإعداد النموذج والمُرمّز (Tokenizer)

print("--- الخطوة 3: تحميل النموذج والمُرمّز ---")

# إعدادات التكميم (Quantization) لتحميل النموذج بدقة 8-bit
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
)

# تحميل النموذج مع تطبيق التكميم بدقة 8-bit وتوزيعه تلقائيًا على الـ GPU
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)

# تحميل المُرمّز
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = prepare_model_for_kbit_training(model)

# إعدادات LoRA
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=["q", "v", "k", "o"],
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM"
)

# تطبيق إعدادات LoRA على النموذج
model = get_peft_model(model, lora_config)

print("\n--- معلومات النموذج بعد تطبيق LoRA (بتحميل 8-bit) ---")
model.print_trainable_parameters()


# الخطوة 4: تحميل ومعالجة البيانات)
print("\n--- الخطوة 4: تحميل ومعالجة البيانات ---")

raw_dataset = Dataset.from_json(DATA_FILE_PATH)

train_temp_split = raw_dataset.train_test_split(test_size=0.2, seed=42)
temp_dataset = train_temp_split['test']
test_val_split = temp_dataset.train_test_split(test_size=0.5, seed=42)

dataset_dict = DatasetDict({
    'train': train_temp_split['train'],
    'validation': test_val_split['train'],
    'test': test_val_split['test']
})

print("\n--- حجم مجموعات البيانات ---")
print(f"بيانات التدريب: {len(dataset_dict['train'])} عينة")
print(f"بيانات التحقق: {len(dataset_dict['validation'])} عينة")
print(f"بيانات الاختبار: {len(dataset_dict['test'])} عينة")


# دالة لمعالجة البيانات وتحويلها إلى الصيغة المناسبة لـ T5
def preprocess_function(examples):
    inputs = ["question: " + q for q in examples["question"]]
    model_inputs = tokenizer(inputs, max_length=256, truncation=True, padding="max_length")

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(examples["answer"], max_length=256, truncation=True, padding="max_length")

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


print("\n--- بدء ترميز (Tokenizing) البيانات ---")
tokenized_datasets = dataset_dict.map(preprocess_function, batched=True, remove_columns=["question", "answer"])
print("--- انتهى الترميز ---")


# الخطوة 5: إعداد وتدريب النموذج)
print("\n--- الخطوة 5: إعداد التدريب ---")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    weight_decay=0.01,
    fp16=True,
    logging_dir='/content/drive/MyDrive/logs',
    logging_steps=100,
    eval_strategy="steps",
    eval_steps=300,
    save_strategy="steps",
    save_steps=300,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=3,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# بدء التدريب
print("\n--- بدء تدريب النموذج ---")
trainer.train(resume_from_checkpoint=True)
print("--- انتهى التدريب ---")

# حفظ النموذج النهائي والمُرمّز
print("\n--- حفظ النموذج النهائي وأفضل نسخة ---")
final_model_path = f"{OUTPUT_DIR}/final_model"
trainer.save_model(final_model_path)
tokenizer.save_pretrained(final_model_path)


# الخطوة 6: اختبار النموذج المدرب)
print("\n--- الخطوة 6: اختبار النموذج على عينة من بيانات الاختبار ---")

test_sample = dataset_dict["test"].shuffle(seed=42).select(range(1))[0]
question_text = test_sample["question"]
reference_answer = test_sample["answer"]

prompt = f"question: {question_text}"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

outputs = model.generate(input_ids=input_ids, max_new_tokens=100)
predicted_answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\nالسؤال: {question_text}")
print(f"الإجابة المرجعية: {reference_answer}")
print(f"الإجابة المتوقعة من النموذج: {predicted_answer}")
