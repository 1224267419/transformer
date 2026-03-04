import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

# sequence = [
#     'I’ve been waiting for a HuggingFace course my whole life.',
#     'I hate this so much!',
# ]

# # 使用 tokenizer() 直接调用，通过 return_tensors="pt" 指定返回 PyTorch tensor 数据类型
# # tokenizer.tokenize() 只返回字符串列表，不支持 return_tensors 参数

# # 动态对齐长度
# inputs = tokenizer(sequence, padding=True, return_tensors="pt")

# # 统一截断or填充至max_length长度
# inputs = tokenizer(
#     sequence,
#     padding="max_length",  # 强行补充到 max_length 长度
#     truncation=True,  # 【关键】超过 max_length 的部分强行截断！
#     max_length=16,  # 指定这个天花板数值，例如 8
#     return_tensors="pt",  # 返回 PyTorch Tensor
# )

# input_ids = inputs["input_ids"]
# print(input_ids.shape)
# # 通过解包得到
# output = model(**inputs)
# print("Logits:", output.logits)
# print(inputs.keys())


sequence = "I've been waiting for a HuggingFace course my whole life."

model_inputs = tokenizer(sequence)
print(model_inputs["input_ids"])

tokens = tokenizer.tokenize(sequence)
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)
print(tokenizer.decode(model_inputs["input_ids"]))
print(tokenizer.decode(ids))
