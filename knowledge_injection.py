from typing import Union
from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
from pigmento import pnt

class Attention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super(Attention, self).__init__()
        self.embed_size = d_model
        self.heads = nhead
        self.head_dim = d_model // nhead

        assert(
            self.head_dim * nhead == d_model
        ), "Embedding size needs to be divisible by heads"

        self.values = nn.Linear(self.embed_size, self.embed_size, bias=False)
        self.keys = nn.Linear(self.embed_size, self.embed_size, bias=False)
        self.queries = nn.Linear(self.embed_size, self.embed_size, bias=False)
        self.fc_out = nn.Linear(self.heads * self.head_dim, self.embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask):
        batch_size = query.shape[0]
        value_len, key_len, query_len = value.shape[1], key.shape[1], query.shape[1]

        values = self.values(value)
        keys = self.keys(key)
        queries = self.queries(query)

        values = values.reshape(batch_size, value_len, self.heads, self.head_dim).transpose(1, 2)
        keys = keys.reshape(batch_size, key_len, self.heads, self.head_dim).transpose(1, 2)
        queries = queries.reshape(batch_size, query_len, self.heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :].to(dtype=torch.bool, device=queries.device)

        out = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().reshape(batch_size, query_len, self.heads * self.head_dim)
        out = self.fc_out(out)

        return out

class KnowledgeBlock(nn.Module):
    def __init__(self, d_model=768, nhead=8, dim_feedforward=1024, dropout=0.1):
        super(KnowledgeBlock, self).__init__()
        self.self_attn = Attention(d_model, nhead, dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.gelu = nn.GELU()

    def forward(self, src, mask):
        src2 = self.self_attn(src, src, src, mask)
        src = src + self.dropout(src2)
        src = self.norm1(src)

        src2 = self.linear2(self.dropout(self.gelu(self.linear1(src))))
        src = src + self.dropout(src2)
        src = self.norm2(src)

        return src
    
class KnowledgeEncoding(nn.Module):
    def __init__(
        self, 
        d_model=768, 
        nhead=8, 
        dim_feedforward=1024, 
        dropout=0.1, 
        num_hidden_layer=1
    ):
        super(KnowledgeEncoding, self).__init__()
        self.encoder = nn.ModuleList([KnowledgeBlock(d_model=d_model,
                                                     nhead=nhead,
                                                     dim_feedforward=dim_feedforward,
                                                     dropout=dropout) for _ in range(num_hidden_layer)])

    def forward(self, src, mask):
        for _, block in enumerate(self.encoder):
            src = block(src, mask)

        return src, src    
    
class KnowledgeCompression(nn.Module):
    def __init__(self, d_model=768, nhead=8, dim_feedforward=1024, dropout=0.1):
        super(KnowledgeCompression, self).__init__()
        self.self_attn = Attention(d_model, nhead, dropout)
        self.cross_attn = Attention(d_model, nhead, dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.gelu = nn.GELU()

    def forward(self, queries, keys, values, mask):
        hidden_queries = self.self_attn(queries, queries, queries, None)
        queries = queries + self.dropout(hidden_queries)
        queries = self.norm1(queries)

        if queries.size(0) == 1 and keys.size(0) != 1:
            queries = queries.repeat(keys.size(0), 1, 1)
        elif queries.size(0) != keys.size(0):
            raise ValueError(
                f"batch size mismatch between queries ({queries.size(0)}) and keys ({keys.size(0)})"
            )

        hidden_queries = self.cross_attn(queries, keys, values, mask)
        queries = queries + self.dropout(hidden_queries)
        queries = self.norm2(queries)

        hidden_queries = self.linear2(self.dropout(self.gelu(self.linear1(queries))))
        queries = queries + self.dropout(hidden_queries)
        queries = self.norm3(queries)

        return queries

class EntityCompressor(nn.Module):
    def __init__(self, d_model, num_output_tokens, nhead=8, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, num_output_tokens, d_model))
        # Use existing KnowledgeCompression
        self.compressor = KnowledgeCompression(d_model, nhead, dim_feedforward, dropout)
        
    def forward(self, entity_features, mask=None):
        # entity_features: (batch, num_entities, d_model)
        B = entity_features.shape[0]
        queries = self.query_tokens.repeat(B, 1, 1)
        # Assuming entity_features serve as Keys and Values for Cross Attention
        # Queries are the learned tokens
        compressed = self.compressor(queries, entity_features, entity_features, mask)
        return compressed
    
class KnowledgeInjection(nn.Module):
    def __init__(self, 
                 entity_id_embed_dim=256,
                 entity_relation_embed_dim=100,
                 entity_description_embed_dim=1024,
                 use_entity_id=False,
                 use_entity_relation=False,
                 use_entity_description=False,
                 entity_pad_token_id:Union[int, None]=None,
                 num_entity: Union[int, None]=None,
                 entity_relation_embed: Union[Tensor, None]=None,
                 entity_description_embed: Union[Tensor, None]=None,
                 d_model=768, 
                 nhead=8, 
                 dim_feedforward=1024, 
                 dropout=0.1,
                 num_hidden_layer=1, 
                 num_query_tokens=32,
                 output_dim=None):
        super(KnowledgeInjection, self).__init__()

        self.use_entity_id = use_entity_id
        self.use_entity_relation = use_entity_relation
        self.use_entity_description = use_entity_description
        self._forward_input_logged = False
        self._contrastive_input_logged = False
        self._contrastive_skip_logged = False

        if use_entity_id:
            self.entity_id_embedding = nn.Embedding(num_embeddings=num_entity, 
                                                    embedding_dim=entity_id_embed_dim, 
                                                    padding_idx=entity_pad_token_id)
            # 维度变换 entity_id_embed_dim->d_model
            self.entity_id_linear = nn.Linear(entity_id_embed_dim, d_model, bias=False)
        
        if use_entity_relation:
            self.register_buffer('entity_relation_embedding', entity_relation_embed.float(), persistent=False)
            # 维度变换 entity_relation_embed_dim->d_model
            self.entity_relation_linear = nn.Linear(entity_relation_embed_dim, d_model, bias=False)
        
        if use_entity_description:
            self.register_buffer('entity_description_embedding', entity_description_embed.float(), persistent=False)
            # 维度变换 entity_description_embed_dim->d_model
            self.entity_description_linear = nn.Linear(entity_description_embed_dim, d_model, bias=False)

        self.knowledge_encoding = KnowledgeEncoding(d_model=d_model,
                                                    nhead=nhead,
                                                    dim_feedforward=dim_feedforward,
                                                    dropout=dropout,
                                                    num_hidden_layer=num_hidden_layer)

        self.knowledge_compression = KnowledgeCompression(d_model=d_model,
                                                          nhead=nhead,
                                                          dim_feedforward=dim_feedforward,
                                                          dropout=dropout)

        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, d_model))
        self.query_tokens.data.normal_(mean=0.0, std=0.02)

        self.output_linear = nn.Linear(d_model, output_dim, bias=False)

        initialize_weights(self)

    @staticmethod
    def _info_nce_loss(z1, z2, temperature=0.07):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        logits = torch.matmul(z1, z2.T) / temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    @staticmethod
    def _mean_pool(entity_embed, entity_mask):
        mask = entity_mask.unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (entity_embed * mask).sum(dim=1) / denom

    def _flatten_entity_input(self, input, mask):
        device = self.query_tokens.device
        input = input.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        batch_size = input.shape[0]
        item_num = input.shape[1]
        max_entity_num = input.shape[2]
        input = input.reshape(batch_size * item_num, max_entity_num)
        mask = mask.reshape(batch_size * item_num, max_entity_num)
        return input, mask

    def _collect_entity_views(self, input, mask):
        entity_embed = []
        entity_mask = []
        if self.use_entity_id:
            entity_id_embed = self.entity_id_embedding(input)
            entity_id_embed = self.entity_id_linear(entity_id_embed)
            entity_embed.append(entity_id_embed)
            entity_mask.append(mask)

        if self.use_entity_relation:
            entity_relation_embed = self.entity_relation_embedding[input]
            entity_relation_embed = self.entity_relation_linear(entity_relation_embed)
            entity_embed.append(entity_relation_embed)
            entity_mask.append(mask)

        if self.use_entity_description:
            entity_description_embed = self.entity_description_embedding[input]
            entity_description_embed = self.entity_description_linear(entity_description_embed)
            entity_embed.append(entity_description_embed)
            entity_mask.append(mask)
        return entity_embed, entity_mask

    def compute_contrastive_loss(self, input, mask, temperature=0.07):
        input, mask = self._flatten_entity_input(input, mask)
        if not self._contrastive_input_logged:
            valid_entities = int(mask.sum().item())
            pnt(f"[KnowledgeInjection] contrastive input shape={tuple(input.shape)}, valid_entities={valid_entities}")
            self._contrastive_input_logged = True
        views, view_masks = self._collect_entity_views(input, mask)
        if len(views) < 2:
            if not self._contrastive_skip_logged:
                pnt(
                    "[KnowledgeInjection] contrastive skipped: need >=2 views, "
                    f"got {len(views)} (id={self.use_entity_id}, rel={self.use_entity_relation}, desc={self.use_entity_description})"
                )
                self._contrastive_skip_logged = True
            return None

        pooled_views = [
            self._mean_pool(view, view_mask)
            for view, view_mask in zip(views, view_masks)
        ]

        losses = []
        for i in range(len(pooled_views)):
            for j in range(i + 1, len(pooled_views)):
                losses.append(self._info_nce_loss(pooled_views[i], pooled_views[j], temperature=temperature))
        if not losses:
            return None
        return sum(losses) / len(losses)

    def forward(self, input, mask):
        input, mask = self._flatten_entity_input(input, mask)
        if not self._forward_input_logged:
            valid_entities = int(mask.sum().item())
            pnt(f"[KnowledgeInjection] forward input shape={tuple(input.shape)}, valid_entities={valid_entities}")
            self._forward_input_logged = True
        entity_embed, entity_mask = self._collect_entity_views(input, mask)

        if entity_embed:
            entity_embed = torch.cat(entity_embed, dim=-2)
            entity_mask = torch.cat(entity_mask, dim=-1)
        else:
            print(f"应该至少有一个实体知识输入！")

        keys, values = self.knowledge_encoding(entity_embed, entity_mask)
        queries = self.knowledge_compression(self.query_tokens, keys, values, entity_mask)
        # 维度变换 d_model->output_dim
        queries = self.output_linear(queries)

        return queries
    
def initialize_weights(model):
    for m in model.modules():

        """Initialize the weights"""
        if isinstance(m, nn.Linear):
        # Slightly different from the TF version which uses truncated_normal for initialization
        # cf https://github.com/pytorch/pytorch/pull/5617
            m.weight.data.normal_(mean=0.0, std=0.02)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.Embedding):
            m.weight.data.normal_(mean=0.0, std=0.02)
            if m.padding_idx is not None:
                m.weight.data[m.padding_idx].zero_()
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)
