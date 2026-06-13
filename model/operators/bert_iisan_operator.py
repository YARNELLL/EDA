import abc
import os

import numpy as np
import torch

from transformers import BertModel
from transformers.modeling_outputs import BaseModelOutputWithPast

from knowledge_injection import KnowledgeInjection
from model.operators.bert_operator import BertLayerWithInjection
from model.operators.iisan_operator import IISANOperator


class BertIISANOperator(IISANOperator, abc.ABC):
    transformer: BertModel

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        for k, v in self.config.__dict__.items():
            if k not in kwargs:
                kwargs[k] = v

        self.transformer.embeddings.word_embeddings = None
        self.use_flash_attention = self._resolve_bool(kwargs.get('use_flash_attention'), True)
        if self.use_flash_attention and hasattr(self.transformer.config, '_attn_implementation'):
            self.transformer.config._attn_implementation = 'sdpa'

        self.entity_injection_layer = kwargs.get('entity_injection_layer', [])
        if isinstance(self.entity_injection_layer, int):
            self.entity_injection_layer = [self.entity_injection_layer]
        self.enable_entity_injection = len(self.entity_injection_layer) > 0
        self.entity_id_dim = kwargs.get('entity_id_dim', 256)
        self.num_entity_tokens = kwargs.get('num_entity_tokens', 8)
        self.joint_train = kwargs.get('joint_train', False)
        self.contrastive_temperature = self._resolve_float(kwargs.get('contrastive_temperature'), 0.07)
        self.contrastive_weight = self._resolve_float(kwargs.get('contrastive_weight'), 1.0)
        self._aux_losses = []

        self.knowledge_injection = None
        if self.enable_entity_injection:
            num_entity = 32446
            kg_path = '/data/wuyu/Legommenders/data/embeddings/entity_relation.npy'
            kg_emb = None
            if os.path.exists(kg_path):
                kg_emb = torch.from_numpy(np.load(kg_path)).float()

            text_path = '/data/wuyu/Legommenders/data/embeddings/entity_description.npy'
            text_emb = None
            if os.path.exists(text_path):
                text_emb = torch.from_numpy(np.load(text_path)).float()

            use_entity_id = self._resolve_bool(kwargs.get('use_entity_id'), True)
            use_entity_relation = self._resolve_bool(kwargs.get('use_entity_relation'), kg_emb is not None)
            use_entity_description = self._resolve_bool(kwargs.get('use_entity_description'), text_emb is not None)

            if use_entity_relation and kg_emb is None:
                raise FileNotFoundError(f'Entity relation embedding not found: {kg_path}')
            if use_entity_description and text_emb is None:
                raise FileNotFoundError(f'Entity description embedding not found: {text_path}')
            if not (use_entity_id or use_entity_relation or use_entity_description):
                raise ValueError('At least one entity source must be enabled when entity injection is active.')

            self.knowledge_injection = KnowledgeInjection(
                entity_id_embed_dim=self.entity_id_dim,
                entity_relation_embed_dim=kg_emb.shape[1] if kg_emb is not None else 100,
                entity_description_embed_dim=text_emb.shape[1] if text_emb is not None else 768,
                use_entity_id=use_entity_id,
                use_entity_relation=use_entity_relation,
                use_entity_description=use_entity_description,
                num_entity=num_entity,
                entity_relation_embed=kg_emb,
                entity_description_embed=text_emb,
                d_model=int(kwargs.get('d_model', 256)),
                nhead=int(kwargs.get('knowledge_nhead', 4)),
                dim_feedforward=int(kwargs.get('knowledge_dim_feedforward', 1024)),
                num_hidden_layer=int(kwargs.get('knowledge_num_hidden_layer', 1)),
                dropout=float(kwargs.get('knowledge_dropout', 0.1)),
                num_query_tokens=self.num_entity_tokens,
                output_dim=self.transformer.config.hidden_size,
                entity_pad_token_id=0,
            )
            self._inject_layer()

        if self.transformer.config.hidden_size != self.config.input_dim:
            raise ValueError(f'In {self.classname}, hidden_size of transformer ({self.transformer.config.hidden_size}) '
                             f'does not match input_dim ({self.config.input_dim})')

        os.makedirs(self._cache_base_dir, exist_ok=True)
        self._load_hidden_states()

    @property
    def _cache_base_dir(self):
        base_dir = super()._cache_base_dir
        if not bool(getattr(self, 'enable_entity_injection', False)):
            return os.path.join(base_dir, 'no_entity')
        layers = getattr(self, 'entity_injection_layer', [])
        layer_str = '-'.join(map(str, layers)) if layers else 'none'
        token_num = int(getattr(self, 'num_entity_tokens', 8))
        entity_id_dim = int(getattr(self, 'entity_id_dim', 256))
        return os.path.join(base_dir, f'entity_l{layer_str}_t{token_num}_id{entity_id_dim}')

    def _inject_layer(self):
        for layer_idx in self.entity_injection_layer:
            if 0 <= layer_idx < len(self.transformer.encoder.layer):
                original_layer = self.transformer.encoder.layer[layer_idx]
                if not isinstance(original_layer, BertLayerWithInjection):
                    new_layer = BertLayerWithInjection(self.transformer.config)
                    new_layer.load_state_dict(original_layer.state_dict(), strict=False)
                    self.transformer.encoder.layer[layer_idx] = new_layer

    def _set_layer_entity_tokens(self, tokens):
        for layer_idx in self.entity_injection_layer:
            if 0 <= layer_idx < len(self.transformer.encoder.layer):
                layer = self.transformer.encoder.layer[layer_idx]
                if hasattr(layer, 'set_entity_tokens'):
                    layer.set_entity_tokens(tokens)

    def get_hidden_states(
            self,
            inputs_embeds,
            attention_mask,
            entity_ids=None,
            **kwargs,
    ):
        if not self.enable_entity_injection:
            return super().get_hidden_states(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **kwargs,
            )

        try:
            if entity_ids is not None and self.knowledge_injection is not None:
                if entity_ids.dim() == 1:
                    entity_input = entity_ids.unsqueeze(0).unsqueeze(1)
                elif entity_ids.dim() == 2:
                    entity_input = entity_ids.unsqueeze(1)
                elif entity_ids.dim() == 3:
                    entity_input = entity_ids
                else:
                    entity_input = None

                if entity_input is not None:
                    entity_input = entity_input.long()
                    entity_mask = (entity_input != 0).long()
                    entity_tokens = self.knowledge_injection(entity_input, entity_mask)
                    self._set_layer_entity_tokens(entity_tokens)
                else:
                    self._set_layer_entity_tokens(None)
            else:
                self._set_layer_entity_tokens(None)

            output: BaseModelOutputWithPast = self.transformer(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            states = output.hidden_states[1:]
            states = torch.stack(states, dim=1)
            mask = attention_mask[:, None, :, None].to(states.dtype)
            masked_states = states * mask
            denom = mask.sum(dim=2).clamp_min(1e-12)
            states = masked_states.sum(dim=2) / denom
            return states
        finally:
            self._set_layer_entity_tokens(None)

    def reset_aux_losses(self):
        self._aux_losses.clear()

    def pop_aux_loss(self):
        if not self._aux_losses:
            return None
        total = torch.stack(self._aux_losses).sum()
        self._aux_losses.clear()
        return total

    @staticmethod
    def _resolve_bool(value, default):
        if value is None:
            return default
        if type(value).__name__ == 'NotFound':
            return default
        if str(value) == 'Obj()':
            return default
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {'true', '1', 'yes', 'y', 'on'}:
                return True
            if lowered in {'false', '0', 'no', 'n', 'off'}:
                return False
        return bool(value)

    @staticmethod
    def _resolve_float(value, default):
        if value is None:
            return float(default)
        if type(value).__name__ == 'NotFound':
            return float(default)
        if str(value) == 'Obj()':
            return float(default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _to_entity_input(entity_ids):
        if entity_ids is None:
            return None
        if entity_ids.dim() == 1:
            return entity_ids.unsqueeze(0).unsqueeze(1)
        if entity_ids.dim() == 2:
            return entity_ids.unsqueeze(1)
        if entity_ids.dim() == 3:
            return entity_ids
        return None

    def _append_contrastive_loss(self, entity_ids):
        if not (self.training and self.joint_train and self.contrastive_weight > 0):
            return
        if self.knowledge_injection is None:
            return
        entity_input = self._to_entity_input(entity_ids)
        if entity_input is None:
            return
        entity_input = entity_input.long()
        entity_mask = (entity_input != 0).long()
        contrastive_loss = self.knowledge_injection.compute_contrastive_loss(
            entity_input,
            entity_mask,
            temperature=self.contrastive_temperature,
        )
        if contrastive_loss is not None:
            self._aux_losses.append(contrastive_loss * self.contrastive_weight)

    def forward(self, embeddings, mask=None, **kwargs):
        if self.enable_entity_injection:
            self._append_contrastive_loss(kwargs.get('entity_ids'))
        return super().forward(embeddings, mask=mask, **kwargs)


class BertBaseIISANOperator(BertIISANOperator):
    pass


class BertLargeIISANOperator(BertIISANOperator):
    pass
