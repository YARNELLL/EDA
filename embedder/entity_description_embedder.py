import abc
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/date/wuyu/miner/transformers"

import torch
import json

from embedder.base_embedder import BaseEmbedder
from unitok import Vocab
from pigmento import pnt
from torch import nn
from transformers import BertModel, BertTokenizer

class Entity_descriptionEmbedder(BaseEmbedder, abc.ABC):
    FILE_DIR = os.path.join('data', 'embeddings')
    SOURCE_DIR = os.path.join('raw_data', 'mind')
    SOURCE_NAME = 'entity_with_description.json'

    def __init__(self):
        super().__init__()
        os.makedirs(self.FILE_DIR, exist_ok=True)

        # 初始化BERT模型和分词器
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased')
        self.model.to('cuda')
        self.model.eval()  # 设置为评估模式

    def _get_embeddings(self):

        vocab = Vocab(name='entity_description')
        embeddings = []

        with open(os.path.join(self.SOURCE_DIR, self.SOURCE_NAME), 'r', encoding='utf-8') as f:
            entity_descriptions = json.load(f)
            for entity_id, entity_info in entity_descriptions.items():
                # 记录到词汇表
                vocab.append(entity_id)
                # 获取描述文本
                description = entity_info["description"]

                 # BERT处理流程
                with torch.no_grad():  # 禁用梯度计算
                    # 分词处理
                    inputs = self.tokenizer(
                        description,
                        return_tensors='pt',
                        max_length=512,        # BERT最大长度限制
                        truncation=True,
                        padding='max_length'   # 填充到最大长度
                    )

                    inputs = {k:v.to('cuda') for k,v in inputs.items()}
                    
                    # 获取BERT输出
                    outputs = self.model(**inputs)
                    
                    # 使用最后一层CLS token作为文本表示
                    cls_embedding = outputs.last_hidden_state[:, 0, :].cpu()
                    
                    # 添加到嵌入列表
                    embeddings.append(cls_embedding.squeeze().numpy())

        embeddings = torch.tensor(embeddings) # (32472, 768)
        vocab.save(self.FILE_DIR)
        pnt(f"Saved Entity_description embeddings to {self.FILE_DIR}, "
            f"along with the vocabulary file {vocab.filepath(self.FILE_DIR)}")

        return nn.Embedding.from_pretrained(embeddings, freeze=False)
    
    @classmethod
    def get_entity_vocab(cls):
        vocab = Vocab(name='entity_description')
        if not os.path.exists(vocab.filepath(cls.FILE_DIR)):
            raise FileNotFoundError(f"Entity vocabulary not found in {cls.FILE_DIR}, "
                                    f"please run `python embed.py --model entity_description` to generate it first.")
        return vocab.load(cls.FILE_DIR)