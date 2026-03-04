记录自己学习transformers库的过程

# [1. Model](C:\Users\admin\Desktop\work_space\transformer\1_model.py)

使用AutoTokenizer和AutoModel可以自动匹配对应模型和tokenizer , 更加方便

加载pretrain tokenizer

```python
from transformers import AutoTokenizer

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
```

加载模型主题backbone(不包含后续的head)

```python
from transformers import AutoModel
checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
model = AutoModel.from_pretrained(checkpoint)
```

加载包括后续分类头的模型

```python
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
outputs = model(**tokenized_sequence)
```



使用ModelConfig定义模型结构, 并使用Model类构建model

```python
from transformers import BertConfig, BertModel
bert_config1 = BertConfig.from_pretrained("bert-base-uncased")
print(bert_config1)
bert_config2 = BertConfig.from_pretrained("bert-base-uncased", num_hidden_layers=10)
print(bert_config2)
print(bert_config1 == bert_config2)
#模型保存

```



模型保存

`bert_model.save_pretrained("my-bert-model")`使用model.save_pretrained(‘name’)实现保存模型 , 类似于`from_pretrained()` 方法

# [2.token](C:\Users\admin\Desktop\work_space\transformer\2_tokenizer.py)

encode :把单词变成token , 用`Tokenizer.tokenize`

```python
from transformers import AutoTokenizer

auto_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

#编码
token1 = auto_tokenizer.tokenize("Hello, my name is John.")
print(token1 == token2)

```

inputs ID 的转换由 tokenizer 的 `convert_tokens_to_ids()`

```python
ids = auto_tokenizer.convert_tokens_to_ids(token1)
print(ids)
```

：从 inputs ID 到一个字符串。这以通过 `decode()` 方法实现

```python
decoded_string = auto_tokenizer.convert_ids_to_tokens(ids)
decoded = auto_tokenizer.decode(ids)
```

`decode` 方法不仅将索引转换回 tokens，还将属于相同单词的 tokens 组合在一起以生成可读的句子 , `convert_ids_to_tokens`方法返回一个list , 内容为句子



# [3.multi_seq](3_multi_seq.py)

多个tensor要求形状为矩形,因此需要使用padding token进行填充,但是又要让attention忽略这些token , 因此还需要补充attention mask

```python
batched_ids = [
    [200, 200, 200],
    [200, 200, tokenizer.pad_token_id],
]

attention_mask = [
    [1, 1, 1],
    [1, 1, 0],
]

outputs = model(torch.tensor(batched_ids), attention_mask=torch.tensor(attention_mask))
print(outputs.logits)
```



通过解包可以将input和attention传入model

`print(inputs.keys())`可以查看inputs所包含的列表

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

sequence = [
    'I’ve been waiting for a HuggingFace course my whole life.',
    'I hate this so much!',
]

inputs = tokenizer(sequence, padding=True, return_tensors="pt")
input_ids = inputs["input_ids"]
print(input_ids.shape)
output = model(**inputs)
print("Logits:", output.logits)
```

上面令`padding=True`默认填充至最长的句子长度
下面的方式则将统一截断or填充至max_length长度,更加常见
因为所有输入的 Shape 永远是 `[BatchSize, 16]`，无论什么脏数据都不会引发显存爆炸。

```python
inputs = tokenizer(
    sequence,
    padding="max_length",  # 强行补充到 max_length 长度
    truncation=True,  # 【关键】超过 max_length 的部分强行截断！
    max_length=16,  # 指定这个天花板数值，例如 8
    return_tensors="pt",  # 返回 PyTorch Tensor
)
```



对比`tokenizer.tokenize`和`tokenizer.convert_tokens_to_ids`之间的差异

```python
sequence = "I've been waiting for a HuggingFace course my whole life."

model_inputs = tokenizer(sequence)
print(model_inputs["input_ids"])

tokens = tokenizer.tokenize(sequence)
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)
print(tokenizer.decode(model_inputs["input_ids"]))
print(tokenizer.decode(ids))
```

output

```python
[101, 1045, 1005, 2310, 2042, 3403, 2005, 1037, 17662, 12172, 2607, 2026, 2878, 2166, 1012, 102]
[1045, 1005, 2310, 2042, 3403, 2005, 1037, 17662, 12172, 2607, 2026, 2878, 2166, 1012]
[CLS] i've been waiting for a huggingface course my whole life. [SEP]
i've been waiting for a huggingface course my whole life.
```

tokenizer 在开头添加了特殊单词 `[CLS]` ，在结尾添加了特殊单词 `[SEP]` ,一般模型训练时都需要这些特殊token,具体添加情况参考模型自己的选择

# [4.数据处理](4_data_process.py)

为input添加label字段,即可自动求loss,再使用loss.backward()添加梯度

代码所示`output.keys()`的key有`odict_keys(['loss', 'logits'])` , 即可通过key取出概率和loss

```python
token = tokenizer(
    # "My name is Sylvain.", "I work at Hugging Face.", "I work at Hugging."
    "My name is Sylvain.",
    "I work at Hugging Face.",
)
print(token)
# token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], 用于区分两个不同的句子

```

如果选择其他的 checkpoint，不一定具有 `token_type_ids` ，比如，DistilBERT 模型就不会返回。只有当 tokenizer 在预训练期间使用过这一层，也就是模型在构建时需要它们时，才会返回 `token_type_ids`

# [5.dataset库](5_dataset.py)

对于取出的dataset一些常见的操作,上面tokenizer的操作是读取数据时直接做处理,但会导致所有的数据都padding到最大长度,浪费许多空间,因此我们使用**回调函数**以**实现动态padding**

`Datasets.map(func)`会对dataset中每个元素执行func,从而实现处理

使用`DataCollatorWithPadding`可以实现自动padding,`padding`长度为`batch`中的**最大长度** , 具体做法参考代码部分
