from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

raw_datasets = load_dataset("glue", "mrpc")
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)


def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)


def train1():
    tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    # trainer会自动帮忙删除不需要的行和列

    from transformers import TrainingArguments, Trainer

    # 它包含 Trainer 在训练和评估中使用的所有超参数,
    # "test-trainer是保存的目录,其他超参数本次不设置
    training_args = TrainingArguments(
        "test-trainer",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        learning_rate=2e-5,
        weight_decay=0.01,
        evaluation_strategy='epoch',
    )
    from transformers import AutoModelForSequenceClassification

    # 定义模型
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)

    trainer = Trainer(
        model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    trainer.train()
    predictions = trainer.predict(tokenized_datasets["validation"])
    print(predictions.predictions.shape)
    print(predictions.label_ids.shape)

    import numpy as np
    import evaluate

    def compute_metrics(eval_preds):
        metric = evaluate.load("glue", "mrpc")
        logits, labels = eval_preds
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)

    print(compute_metrics(predictions))


train1()
