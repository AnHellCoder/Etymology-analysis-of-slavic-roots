import os

from transformers import Trainer, AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, EarlyStoppingCallback, EvalPrediction
from datasets import load_dataset, Dataset
import torch.nn as nn
import torch
import numpy as np
import math
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import random as rd

import torch.nn.functional as F
from transformers import AutoModel

class EtymologyModel(nn.Module):
    def __init__(self, model_name, num_languages, num_periods,
                 period_loss_weight=1.0, attn_implementation=None):
        super().__init__()
        kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.encoder = AutoModel.from_pretrained(model_name, **kwargs)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.language_head = nn.Linear(h, num_languages)
        self.period_head = nn.Linear(h, num_periods)
        self.period_loss_weight = period_loss_weight

    @staticmethod
    def masked_ce(logits, labels, weight=None):
        valid = labels != -100
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid], labels[valid], weight=weight)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                language_labels=None, period_labels=None,
                output_attentions=False):
        enc = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=output_attentions,
            return_dict=True,
        )
        feat = self.dropout(enc.last_hidden_state[:, 0, :])
        out = {
            "language_logits": self.language_head(feat),
            "period_logits": self.period_head(feat),
        }
        if output_attentions:
            out["attentions"] = enc.attentions
        if language_labels is not None and period_labels is not None:
            out["loss"] = (
                self.masked_ce(out["language_logits"], language_labels)
                + self.period_loss_weight
                * self.masked_ce(out["period_logits"], period_labels)
            )
        return out

def compute_metrics(eval_pred):
    predictions = getattr(eval_pred, "predictions", None)
    label_ids = getattr(eval_pred, "label_ids", None)
    if predictions is None:
        predictions, label_ids = eval_pred
    lang_logits, per_logits = predictions
    lang_y, per_y = label_ids
    lang_y, per_y = np.asarray(lang_y), np.asarray(per_y)
    lang_pred = lang_logits.argmax(1)
    per_pred = per_logits.argmax(1)

    m = {
        "lang_acc": accuracy_score(lang_y, lang_pred),
        "lang_f1_macro": f1_score(lang_y, lang_pred, average="macro"),
        "origin_acc": ((lang_y == 0) == (lang_pred == 0)).mean(),  # старая бинарная задача
    }
    valid = per_y != -100
    if valid.any():
        m["period_acc"] = accuracy_score(per_y[valid], per_pred[valid])
        m["period_f1_macro"] = f1_score(per_y[valid], per_pred[valid], average="macro")
        m["both_acc"] = ((lang_y[valid] == lang_pred[valid]) & (per_y[valid] == per_pred[valid])).mean()
    return m

def tokenize(batch):
    return tokenizer(
        batch["word"],
        padding="max_length",
        truncation=True,
        max_length=16,  # для слов достаточно
    )

model_name = "DeepPavlov/rubert-base-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

dataset = load_dataset(
    "csv",
    data_files={
        "train": "datasets/dataset_multi_augmented.csv",
    }
)

declinable = dataset["train"].filter(lambda x: x["declinable"] == True)
undeclinable = dataset["train"].filter(lambda x: x["declinable"] == False)

declinable = rd.sample(list(declinable["word"]), 5)
undeclinable = rd.sample(list(undeclinable["word"]), 5)

words = declinable + undeclinable

#Заимствованные корни с наследованными приставками и суффиксами. Необходимо рассмотреть распределение внимания для этих слов
test_words = ["каравай", "дебажить", "электричество", "тональность", "штуковина", "сервак", "акк", "агриться", "залутать", "видос", "криповый", "имба"]

KEEP = ["word", "lemma", "protolanguage", "borrowed_century"]
dataset = dataset.remove_columns(
    [c for c in dataset["train"].column_names if c not in KEEP]
)

raw_langs = set(dataset["train"]["protolanguage"])
donors = sorted(raw_langs - {"Proto-Slavic", "INHERITED"})
assert "BORROWED" not in donors  # остатки BORROWED сюда попадать не должны

language_to_id = {"INHERITED": 0}
language_to_id.update({lang: i for i, lang in enumerate(donors, start=1)})

def parse_century(v):
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    v = float(v)
    return None if (math.isnan(v) or v == -1) else int(v)

centuries = sorted({
    c for c, lang in zip(dataset["train"]["borrowed_century"],
                         dataset["train"]["protolanguage"])
    if lang not in ("Proto-Slavic", "INHERITED")
    and parse_century(c) is not None
})
century_to_id = {c: i for i, c in enumerate(centuries)}
id_to_century = {i: c for c, i in century_to_id.items()}

def make_labels(ex):
    lang = "INHERITED" if ex["protolanguage"] == "Proto-Slavic" else ex["protolanguage"]
    if lang not in language_to_id:
        raise ValueError(f"Неизвестный донор: {lang!r} (слово {ex.get('word')!r})")
    ex["language_labels"] = language_to_id[lang]
    c = parse_century(ex.get("borrowed_century"))
    if c is not None and c not in century_to_id:
        c = None
    # для наследованных и без даты век не обучаем
    ex["period_labels"] = -100 if (lang == "INHERITED" or c is None) else century_to_id[c]
    return ex

dataset = dataset.map(make_labels)
dataset = dataset.map(tokenize, batched=True)
dataset.set_format("torch")

MODEL_COLUMNS = ["input_ids", "attention_mask", "token_type_ids",
                  "language_labels", "period_labels"]

def prepare_testset(path):
    ds = load_dataset("csv", data_files=path)["train"]
    ds = ds.remove_columns([c for c in ds.column_names if c not in KEEP])
    ds = ds.map(make_labels)
    ds = ds.map(tokenize, batched=True)
    ds = ds.select_columns([c for c in MODEL_COLUMNS if c in ds.column_names])
    ds.set_format("torch")
    return ds

TEST_PATHS = {
    "арабских": "datasets/dataset_arabian.csv",
    "китайских": "datasets/dataset_chinese.csv",
    "английских": "datasets/dataset_english.csv",
    "французских": "datasets/dataset_french.csv",
    "немецких": "datasets/dataset_german.csv",
    "итальянских": "datasets/dataset_italian.csv",
    "японских": "datasets/dataset_japanese.csv",
    "польских": "datasets/dataset_polish.csv",
}

training_args = TrainingArguments(
    eval_strategy="epoch",
    save_strategy="epoch",

    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,

    num_train_epochs=8,
    weight_decay=0.01,

    logging_steps=10,
    load_best_model_at_end=True,

    report_to="none",
    optim="adamw_torch",

    label_names=["language_labels", "period_labels"],
    remove_unused_columns=False,
    metric_for_best_model="lang_f1_macro",
    greater_is_better=True,
    save_total_limit=1,
)

fold_histories = []

labels = np.array(dataset["train"]["language_labels"])
#centuries = np.array(dataset["train"]["borrowed_century"])

sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_f1 = []
general_correct_predictions = []

for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups=dataset["train"]["lemma"])):
    #========== Визуализация предобученной модели ==========#
    #========== Визуализация усреднения распределения внимания по всем головам для предобуч. RuBERT ==========#
    os.makedirs("./etymology-analysis/RuBERT_attentions", exist_ok=True)

    model = EtymologyModel(
        model_name,
        num_languages=len(language_to_id),
        num_periods=len(century_to_id),
        attn_implementation="eager",
    )

    inputs = tokenizer(
        words,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}


    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    attentions = outputs["attentions"]

    layer = -1
    head = 0

    for i, w in enumerate(words):
        plt.figure()
        attn_mean = attentions[layer][i].mean(dim=0).detach().cpu().numpy()

        tokens = tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][i]
        )

        non_pad_indices = [idx for idx, tok in enumerate(tokens) if tok != "[PAD]"]

        attn_mean_filtered = attn_mean[np.ix_(non_pad_indices, non_pad_indices)]
        tokens_filtered = [tokens[idx] for idx in non_pad_indices]

        plt.imshow(attn_mean_filtered, interpolation="nearest")
        plt.xticks(range(len(tokens_filtered)), tokens_filtered, rotation=90)
        plt.yticks(range(len(tokens_filtered)), tokens_filtered)
        plt.title("RuBERT mean attention for word " + w)
        plt.colorbar()

        plt.savefig(f"./etymology-analysis/RuBERT_attentions/(PRETRAINED)RuBERT_mean_attention_fold{fold+1}_word{i}.png")
    
        plt.close()
    #========== Конец визуализации усреднения распределения внимания по всем головам для предобуч. RuBERT ==========#


    #========== Визуализация распределений внимания по всем головам для предобуч. RuBERT на одном слове ==========#
    num_heads = attentions[layer].shape[1]
    for h in range(num_heads):
        plt.figure()
        attn = attentions[layer][0, h].detach().cpu().numpy()

        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        non_pad_indices = [idx for idx, tok in enumerate(tokens) if tok != "[PAD]"]

        attn_filtered = attn[np.ix_(non_pad_indices, non_pad_indices)]
        tokens_filtered = [tokens[idx] for idx in non_pad_indices]

        plt.imshow(attn_filtered, interpolation="nearest")
        plt.xticks(range(len(tokens_filtered)), tokens_filtered, rotation=90)
        plt.yticks(range(len(tokens_filtered)), tokens_filtered)
        plt.title(f"RuBERT attn: word {words[0]} - head {h}")
        plt.colorbar()

        plt.savefig(f"./etymology-analysis/RuBERT_attentions/(PRETRAINED)RuBERT_attention_fold{fold+1}_head{h}.png")

        plt.close()
    #========== Конец визуализации распределений внимания по всем головам для предобуч. RuBERT на одном слове ==========#

    #========== Визуализация усреднения распределения внимания по всем головам для предобуч. RuBERT на всех словах ==========#
    inputs = tokenizer(
        test_words,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    model.eval()
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_attentions=True,
        )

    attentions = outputs["attentions"]
    for i, w in enumerate(test_words):
        plt.figure()
        attn = attentions[layer][i].mean(dim=0).detach().cpu().numpy()

        tokens = tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][i]
        )

        non_pad_indices = [idx for idx, tok in enumerate(tokens) if tok != "[PAD]"]

        attn_filtered = attn[np.ix_(non_pad_indices, non_pad_indices)]
        tokens_filtered = [tokens[idx] for idx in non_pad_indices]

        plt.imshow(attn_filtered, interpolation="nearest")

        plt.xticks(
            range(len(tokens_filtered)),
            tokens_filtered,
            rotation=90
        )

        plt.yticks(
            range(len(tokens_filtered)),
            tokens_filtered
        )

        plt.title(f"RuBERT attention for test word {w}")

        plt.colorbar()

        plt.savefig(f"./etymology-analysis/RuBERT_attentions/(PRETRAINED)RuBERT_mean_attention_fold{fold+1}_testword{i}.png")

        plt.close()
    #========== Конец визуализации усреднения распределения внимания по всем головам для предобуч. RuBERT на всех словах ==========#
    #========== Конец визуализации предобученной модели ==========#


    print(f"\n===== Fold {fold+1} =====")

    cols = [c for c in MODEL_COLUMNS if c in dataset["train"].column_names]
    train_dataset = dataset["train"].select(train_idx).select_columns(cols)
    val_dataset = dataset["train"].select(val_idx).select_columns(cols)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        #callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
    )

    trainer.train()

    # собираем F1 по эпохам
    history = trainer.state.log_history

    epochs = []
    f1_scores = []

    for record in history:
        if "eval_lang_f1_macro" in record:
            epochs.append(record["epoch"])
            f1_scores.append(record["eval_lang_f1_macro"])

    fold_histories.append((epochs, f1_scores))

    metrics = trainer.evaluate()

    fold_f1 = metrics["eval_lang_f1_macro"]
    print("Fold F1:", fold_f1)

    all_f1.append(fold_f1)

    # Тестовые наборы по донорам
    correct_total = 0
    for name, path in TEST_PATHS.items():
        pred = trainer.predict(prepare_testset(path))
        res = compute_metrics(EvalPrediction(predictions=pred.predictions, label_ids=pred.label_ids))
        print(f"Метрики для {name} заимствований:", res)
        correct_total += int((pred.predictions[0].argmax(1) == pred.label_ids[0]).sum())
    general_correct_predictions.append(correct_total)

    #===== Визуализация дообученной модели =====#
    #===== Визуализация усреднений распределений внимания по всем словам на дообученной модели =====#
    inputs = tokenizer(
        words,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    attentions = outputs["attentions"]

    layer = -1
    head = 0

    for i, w in enumerate(words):
        plt.figure()
        attn_mean = attentions[layer][i].mean(dim=0).detach().cpu().numpy()

        tokens = tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][i]
        )

        non_pad_indices = [idx for idx, tok in enumerate(tokens) if tok != "[PAD]"]

        attn_mean_filtered = attn_mean[np.ix_(non_pad_indices, non_pad_indices)]
        tokens_filtered = [tokens[idx] for idx in non_pad_indices]

        plt.imshow(attn_mean_filtered, interpolation="nearest")
        plt.xticks(range(len(tokens_filtered)), tokens_filtered, rotation=90)
        plt.yticks(range(len(tokens_filtered)), tokens_filtered)
        plt.title("RuBERT mean attention for word " + w)
        plt.colorbar()

        plt.savefig(f"./etymology-analysis/RuBERT_attentions/RuBERT_mean_attention_fold{fold+1}_word{i}.png")
    
        plt.close()
    #===== Конец визуализации усреднений распределений внимания по всем словам на дообученной модели =====#


    #===== Визуализация распределений внимания по всем головам на дообученной модели на одном слове =====#
    num_heads = attentions[layer].shape[1]
    for h in range(num_heads):
        plt.figure()
        attn = attentions[layer][0, h].detach().cpu().numpy()

        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        non_pad_indices = [idx for idx, tok in enumerate(tokens) if tok != "[PAD]"]

        attn_filtered = attn[np.ix_(non_pad_indices, non_pad_indices)]
        tokens_filtered = [tokens[idx] for idx in non_pad_indices]

        plt.imshow(attn_filtered, interpolation="nearest")
        plt.xticks(range(len(tokens_filtered)), tokens_filtered, rotation=90)
        plt.yticks(range(len(tokens_filtered)), tokens_filtered)
        plt.title(f"RuBERT attention for word {words[0]} - head {h}")
        plt.colorbar()

        plt.savefig(f"./etymology-analysis/RuBERT_attentions/RuBERT_attention_fold{fold+1}_head{h}.png")

        plt.close()
    #===== Конец визуализации распределений внимания по всем головам на дообученной модели на одном слове =====#


    #===== Визуализация усреднений распределений внимания по всем словам на дообученной модели =====#
    inputs = tokenizer(
        test_words,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    model.eval()
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_attentions=True
        )

    attentions = outputs["attentions"]

    for i, w in enumerate(test_words):
        plt.figure()
        attn = attentions[layer][i].mean(dim=0).detach().cpu().numpy()

        tokens = tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][i]
        )

        non_pad_indices = [idx for idx, tok in enumerate(tokens) if tok != "[PAD]"]

        attn_filtered = attn[np.ix_(non_pad_indices, non_pad_indices)]
        tokens_filtered = [tokens[idx] for idx in non_pad_indices]

        plt.imshow(attn_filtered, interpolation="nearest")

        plt.xticks(
            range(len(tokens_filtered)),
            tokens_filtered,
            rotation=90
        )

        plt.yticks(
           range(len(tokens_filtered)),
            tokens_filtered
        )

        plt.title(f"RuBERT attention for test word {w}")

        plt.colorbar()

        plt.savefig(f"./etymology-analysis/RuBERT_attentions/RuBERT_mean_attention_fold{fold+1}_testword{i}.png")

        plt.close()
    #===== Конец визуализации дообученной модели =====#

print("\n===== FINAL RESULT =====")
print("Mean F1:", np.mean(all_f1))
print("Std F1:", np.std(all_f1))
print("Total correct predictions per fold:", general_correct_predictions)
