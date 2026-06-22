"""Future-ready DistilBERT training pipeline.

This module is intentionally separate from the default sklearn workflow so the
project remains easy to run today while still being ready for a transformer-based
upgrade later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(slots=True)
class BertTrainingConfig:
    """Configuration for DistilBERT fine-tuning."""

    model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    batch_size: int = 8
    learning_rate: float = 2e-5
    epochs: int = 3
    output_dir: str = "models/bert"


class ResumeDataset:
    """Minimal PyTorch dataset for transformer fine-tuning."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = np.int64(self.labels[index])
        return item


def train_distilbert(texts: list[str], labels: list[int], label_names: list[str], config: BertTrainingConfig | None = None):
    """Fine-tune DistilBERT for resume classification."""

    config = config or BertTrainingConfig()

    try:
        import torch
        from sklearn.model_selection import train_test_split
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise ImportError("Install torch and transformers to use the BERT pipeline.") from exc

    train_texts, eval_texts, train_labels, eval_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels if len(set(labels)) > 1 else None,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    train_dataset = ResumeDataset(train_texts, train_labels, tokenizer, config.max_length)
    eval_dataset = ResumeDataset(eval_texts, eval_labels, tokenizer, config.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(label_names),
        id2label={index: label for index, label in enumerate(label_names)},
        label2id={label: index for index, label in enumerate(label_names)},
    )

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=[],
    )

    def compute_metrics(eval_pred):
        logits, true_labels = eval_pred
        predictions = np.argmax(logits, axis=1)
        accuracy = float((predictions == true_labels).mean())
        return {"accuracy": accuracy}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    return trainer


def predict_distilbert(texts: Iterable[str], model_dir: str):
    """Run inference with a saved DistilBERT checkpoint."""

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install torch and transformers to use the BERT pipeline.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    predictions: list[tuple[str, float]] = []
    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(text, truncation=True, padding=True, max_length=256, return_tensors="pt")
            output = model(**encoded)
            probabilities = torch.softmax(output.logits, dim=1)[0]
            class_index = int(torch.argmax(probabilities).item())
            confidence = float(probabilities[class_index].item() * 100)
            predictions.append((model.config.id2label[class_index], confidence))

    return predictions
