from transformers import AutoTokenizer

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

sequence = [
    "I've been waiting for a HuggingFace course my whole life.",
    'I hate this so much!',
]
tokenized_sequence = tokenizer(sequence, padding=True, return_tensors="pt")
# print(tokenized_sequence)
#

# checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
# model = AutoModel.from_pretrained(checkpoint)
# outputs = model(**tokenized_sequence)
# print(outputs.last_hidden_state.shape)

from transformers import AutoModelForSequenceClassification
from torch.nn.functional import softmax

# # 附带上分类头
# checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
# model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
# outputs = model(**tokenized_sequence)
# print(outputs)
# outputs = softmax(outputs.logits, dim=-1)
# print(outputs)

# 根据Config构造模型
from transformers import BertConfig, BertModel

bert_config1 = BertConfig.from_pretrained("bert-base-uncased")
print(bert_config1)
bert_config2 = BertConfig.from_pretrained("bert-base-uncased", num_hidden_layers=10)
print(bert_config2)
print(bert_config1 == bert_config2)
bert_model = BertModel(bert_config2)
# 模型保存
bert_model.save_pretrained("my-bert-model")
