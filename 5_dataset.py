from datasets import load_dataset
from transformers import DataCollatorWithPadding, AutoTokenizer

raw_datasets = load_dataset("glue", "mrpc")
print(raw_datasets['train'])

# 单独查看某一行
print(raw_datasets['train'][0])

# #单独查看某一列
# print(raw_datasets['train']['idx'])
# #不同数字对应标签的实际含义
# print(raw_datasets['train'].features)


checkpoint = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
# 分开两个句子输入tokenizer,第 3 个字符串 "I work at Hugging." 错误地传给了第 3 个参数 add_special_tokens。
# 对于 add_special_tokens 来说，它期望接收一个 bool 值（True 或 False）。在 Python 里面，
# 一个非空的字符串 "I work at Hugging." 会被隐式判断为 True。所以系统认为你只是开启了添加特殊 Token（如 [CLS] 和 [SEP]）的开关。
token = tokenizer(
    # "My name is Sylvain.", "I work at Hugging Face.", "I work at Hugging."
    "My name is Sylvain.",
    "I work at Hugging Face.",
)
# print(token)
# token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], 用于区分两个不同的句子


# 传入列表 ,这个之前提到过,这里是两个列表
tokens = tokenizer(
    ["My name is Sylvain.", "I work at Hugging Face."],
    ["My name is Sylvain.", "I work at Hugging Face."],
)
# print(tokens)


# 回调函数,用于map
def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)


# 使用map函数,将回调函数应用到数据集上
# Datasets 库进行这种处理的方式是向数据集添加新的字段，每个字段对应预处理函数返回的字典中的每个键
# 如果返回的键名与现有字段同名，map() 会用新值覆盖旧值
tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)


print('-' * 50)
print(tokenized_datasets.column_names)


from torch.utils.data import DataLoader

print('-' * 50)
# 通过DataCollatorWithPadding将所有示例填充到该 batch 中最长元素的长度,从而可以节省内存

# 我们需要移除包含字符串的原始列。DataLoader 在组装 batch 时，会将所有列转换为 Tensor。
# 如果不移除 sentence1、sentence2 这种字符串类型的列，PyTorch 会报错 `ValueError: too many dimensions 'str'`。
tokenized_datasets = tokenized_datasets.remove_columns(
    ["sentence1", "sentence2", "idx"]
)
# 模型默认期望的标签字段名叫 "labels"，而不是 "label"
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
# 设置数据集输出 PyTorch 的 Tensor 格式
tokenized_datasets.set_format("torch")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

train_dataloader = DataLoader(
    tokenized_datasets["train"],
    shuffle=True,
    batch_size=8,
    collate_fn=data_collator,
)
for step, batch in enumerate(train_dataloader):
    print(batch['input_ids'].shape)
    if step > 5:
        break

samples = tokenized_datasets["train"][:8]
samples = {
    k: v for k, v in samples.items() if k not in ["idx", "sentence1", "sentence2"]
}
print([len(x) for x in samples["input_ids"]])
batch = data_collator(samples)
print({k: v.shape for k, v in batch.items()})
