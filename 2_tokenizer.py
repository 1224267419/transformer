from transformers import BertTokenizer

bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
# print(bert_tokenizer)
from transformers import AutoTokenizer

auto_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# 编码
token1 = auto_tokenizer.tokenize("Hello, my name is John.")
token2 = bert_tokenizer.tokenize("Hello, my name is John.")
# print(token1)
ids = auto_tokenizer.convert_tokens_to_ids(token1)
print(ids)
# print(token1 == token2)
print(type(ids))
decoded_string = auto_tokenizer.convert_ids_to_tokens(ids)
d = auto_tokenizer.decode(ids)
print(decoded_string)
print(d)
