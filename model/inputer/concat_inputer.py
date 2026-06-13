from collections import OrderedDict
from typing import Optional, Dict, List, cast

import torch
from unitok import Vocab

from loader.embedding_hub import EmbeddingHub
from loader.env import Env
from model.inputer.base_inputer import BaseInputer


class Pointer: # 指针
    def __init__(self):
        self.pos = 0

    def update_input(self, input_ids, value):
        input_ids[self.pos: self.pos + len(value)] = value
        self.pos += len(value)

    def update_special_token(self, input_ids, value):
        value = torch.tensor([value], dtype=torch.long)
        return self.update_input(input_ids, value)


class ConcatInputer(BaseInputer):
    # 它并不直接生成一个拼接好的ID序列，而是采用了一种“分解式布局”的策略。
    """
    1. 分解 (sample_rebuilder) : 它将一个逻辑上的长序列，分解成多个“图层”（每个特征一个图层）。
    每个图层都是一个稀疏的张量，只在自己的位置上包含信息。这种方式使得布局逻辑非常清晰，
    且易于扩展（增加新特征只需在循环里多迭代一次）。
    2. 重组 (get_embeddings) : 它通过查询Embedding，然后利用掩码将每个“图层”的Embedding清除非活性区域，
    最后通过简单的相加操作，将所有图层完美地“叠加”在一起，形成最终的、密集的、可供Transformer使用的Embedding序列。
    """
   
    output_single_sequence = True

    vocab = Vocab(name='__cat_inputer_special_ids')
    PAD = vocab.append('[PAD]')
    CLS = vocab.append('[CLS]')
    SEP = vocab.append('[SEP]')

    def __init__(self, use_cls_token, use_sep_token, **kwargs):
        super().__init__(**kwargs)

        self.use_cls_token = use_cls_token
        self.use_sep_token = use_sep_token

        self.vocab_activated = self.use_sep_token or self.use_cls_token

        self.max_content_len = self.get_max_content_len()
        self.max_sequence_len = self.get_max_sequence_len()

    def get_max_content_len(self):
        length = 0
        for col in self.inputs:
            info = EmbeddingHub.get_col_info(None, self.ut, col)
            if info:
                 length += info['max_len'] or 1
            else:
                 length += 1
        return length

    def get_max_sequence_len(self):
        return self.max_content_len + int(self.use_cls_token) + int(self.use_sep_token) * len(self.inputs)

    def get_vocabs(self) -> Optional[List[Vocab]]:
        return [self.vocab] if self.vocab_activated else []

    def get_empty_input(self):
        # 是为了初始化一个全为-1列表，后续修改记录每个token对应下标
        return torch.ones(self.max_sequence_len, dtype=torch.long) * Env.UNSET

    def sample_rebuilder(self, sample: OrderedDict):
        # 输入 sample: {'user_id': [101], 'item_tags': [201, 202]}
        # 配置: use_cls_token=True, use_sep_token=True
        # 最终序列结构应该是: [CLS] 101 [SEP] 201 202 [SEP]
        # sample_rebuilder 的输出是一个字典，包含了多个“稀疏”的ID张量，每个张量只在自己的位置上有值。

        pointer = Pointer()
        input_ids = OrderedDict()

        special_ids = self.get_empty_input()
        if self.use_cls_token:
            pointer.update_special_token(special_ids, self.CLS)

        for col in self.inputs: # self.inputs表示有哪些输入
            value = sample[col]
            if not isinstance(value, list):
                value = [value]
            value = torch.tensor(value, dtype=torch.long)

            input_id = self.get_empty_input()
            pointer.update_input(input_id, value) # 更新当前input所在的小标
            input_ids[col] = input_id # 记录

            if self.use_sep_token:
                pointer.update_special_token(special_ids, self.SEP)

        if self.vocab_activated:
            # 记录特殊标识所在的位置
            input_ids[self.vocab.name] = special_ids
            input_ids[self.vocab.name][pointer.pos:] = self.PAD
        # 记录有效输入 
        attention_mask = torch.tensor([1] * pointer.pos + [0] * (self.max_sequence_len - pointer.pos), dtype=torch.long)

        return dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    def get_mask(self, batched_samples: Dict[str, torch.Tensor]):
        return batched_samples['attention_mask']

    def get_embeddings(
            self,
            batched_samples: Dict[str, torch.Tensor],
    ):
        input_ids = batched_samples['input_ids']
        shape = list(input_ids.values())[0].shape # [Batch, SeqLen, EmbDim]

        input_embeddings = torch.zeros(
            *shape,
            self.eh.embedding_dim,
            dtype=torch.float,
            device=Env.device
        )

        for col in input_ids:
            # title@glove, category, all_ent_wikidata_ids
            # 处理特殊token的vocab和ut的vocab
            if col == self.vocab.name:
                vocab = col
            else:
                info = EmbeddingHub.get_col_info(None, self.ut, col)
                if info:
                    vocab = info['vocab_name']
                elif col in self.eh.vocab_table:
                    # Fallback: maybe registered manually or from another source
                    vocab = col
                else:
                    raise KeyError(f"Column '{col}' not found in ut jobs or features.")

            seq = input_ids[col].to(Env.device, non_blocking=True)  # [B, L]
            # 创建一个掩码，只在有真实ID的位置为1，其余为0。对于 user_id，mask 是 [1, 1, -1, -1, ...]
            mask = cast(torch.Tensor, (seq > Env.UNSET)).long().to(Env.device, non_blocking=True) # [B, L]
            seq *= mask
            embedding = self.eh(vocab)(seq)
            embedding *= mask.unsqueeze(-1)
            # 因为我们每次取得数下标不重复，这么做的原因主要是为了扩展性
            input_embeddings += embedding
        return input_embeddings
