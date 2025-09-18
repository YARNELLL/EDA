import abc
import os
import torch

from embedder.base_embedder import BaseEmbedder
from unitok import Vocab
from pigmento import pnt
from torch import nn


class Entity_relationEmbedder(BaseEmbedder, abc.ABC):
    FILE_DIR = os.path.join('data', 'embeddings')
    SOURCE_DIR = os.path.join('raw_data', 'mind')
    MODES = ['dev', 'train']
    SOURCE_NAME = 'entity_embedding.vec'

    def __init__(self):
        super().__init__()
        os.makedirs(self.FILE_DIR, exist_ok=True)

    def _get_embeddings(self):
        """Extract unique tokens (words) from the entity_embeding.vec file."""
        vocab = Vocab(name='entity').load(self.FILE_DIR) #{'Q80976': 0, 'Q43274': 1, 'Q9682': 2, ...}
        vocab._name = 'entity_relation' # 采用和entity_description相同的词表，后续处理能避免混乱
        vocab_size = len(vocab)
        embedding_dim = 100
        embeddings = torch.zeros(vocab_size, embedding_dim, dtype=torch.float)

        vocab_loaded = {}
        found_count = 0 # 统计实际载入的实体关系向量个数
        disappear_count = 0 # 统计在实体关系里面存在但是在实体描述里面不存在的实体id

        for mode in self.MODES:
            path = os.path.join(self.SOURCE_DIR, mode, self.SOURCE_NAME)
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    word, *vector = line.split()
                    if word in vocab.o2i and word not in vocab_loaded: # 去重复
                        vocab_loaded[word] = True
                        idx = vocab.o2i[word]
                        embeddings[idx] = torch.tensor([float(x) for x in vector], dtype=torch.float)
                        found_count += 1
                    elif word not in vocab.o2i and word not in vocab_loaded: # desciprion里面缺少东西
                        disappear_count += 1
                        vocab_loaded[word] = True


        # embeddings = torch.tensor(embeddings) 
        # (49797, 100)(去重前) (31451, 100)（去重后，和entity_description数量有差异的原因是有的entity没有entity_relation表征）
        vocab.save(self.FILE_DIR)
        # pnt(f"Saved Entity_relarion embeddings to {self.FILE_DIR}, "
        #     f"along with the vocabulary file {vocab.filepath(self.FILE_DIR)}")
        pnt(f"Saved Entity_relarion embeddings to {self.FILE_DIR}.")
        pnt(f"Built Entity_relation embedding: total vocab = {vocab_size}, found vectors = {found_count}, disappear_entity = {disappear_count}")
        # Built Entity_relation embedding: total vocab = 32472, found vectors = 31451, disappear_entity = 0
        return nn.Embedding.from_pretrained(embeddings, freeze=False)
    
    @classmethod
    def get_entity_vocab(cls):
        vocab = Vocab(name='entity_relation')
        if not os.path.exists(vocab.filepath(cls.FILE_DIR)):
            raise FileNotFoundError(f"Entity vocabulary not found in {cls.FILE_DIR}, "
                                    f"please run `python embed.py --model entity_relation` to generate it first.")
        return vocab.load(cls.FILE_DIR)
