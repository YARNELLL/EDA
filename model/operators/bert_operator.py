import abc
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import get_peft_model, PeftConfig
from transformers import BertModel
from transformers.models.bert.modeling_bert import BertLayer, BertSelfAttention

from model.operators.once_operator import OnceOperator
from knowledge_injection import KnowledgeInjection

class EntityInjectionSelfAttention(BertSelfAttention):
    def __init__(self, config):
        super().__init__(config)
        self.entity_tokens = None

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):
        mixed_query_layer = self.query(hidden_states)

        # If entity tokens are provided, concat to key and value inputs
        # But standard BertSelfAttention computes key/value from hidden_states
        # So we must compute key/value separately for hidden_states
        # And assume entity_tokens are already projected or compatible
        
        # Original logic:
        # key_layer = self.transpose_for_scores(self.key(hidden_states))
        # value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        if self.entity_tokens is not None:
            # entity_tokens: (batch, num_entities, hidden_size)
            # Assume entity_tokens are already in the same space as hidden_states?
            # User says: "output fixed number N compressed tokens... concatenated to... Key and Value matrices"
            # And "K=[K; K_entity], V=[V; V_entity]"
            # If entity_tokens are raw compressed output (hidden_size), we should project them using self.key/self.value?
            # User says "concatenated to... Key and Value matrices". This implies they become part of K and V.
            # If we project them, they become part of K/V.
            # If we don't project, they are raw.
            # Usually we project inputs to attention space.
            # So:
            entity_key_layer = self.key(self.entity_tokens)
            entity_value_layer = self.value(self.entity_tokens)
            
            mixed_key_layer = torch.cat([mixed_key_layer, entity_key_layer], dim=1)
            mixed_value_layer = torch.cat([mixed_value_layer, entity_value_layer], dim=1)
            
            # Extend attention mask
            # attention_mask shape: (batch, 1, 1, seq_len)
            # We need to allow attending to entities.
            # Create a mask for entities: (batch, 1, 1, num_entities) with 0s (allowed)
            # Or extend existing mask.
            if attention_mask is not None:
                # attention_mask is additive mask (large negative for masked, 0 for allowed)
                # We assume entities are always allowed to be seen by items
                batch_size = attention_mask.shape[0]
                num_entities = self.entity_tokens.shape[1]
                if attention_mask.dim() == 4:
                    entity_mask = torch.zeros(
                        (
                            batch_size,
                            attention_mask.shape[1],
                            attention_mask.shape[2],
                            num_entities,
                        ),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    )
                else:
                    entity_mask = torch.zeros(
                        (batch_size, 1, 1, num_entities),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    )
                attention_mask = torch.cat([attention_mask, entity_mask], dim=-1)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        can_use_sdpa = (
            head_mask is None
            and encoder_hidden_states is None
            and past_key_value is None
            and not output_attentions
        )
        if can_use_sdpa:
            context_layer = F.scaled_dot_product_attention(
                query_layer,
                key_layer,
                value_layer,
                attn_mask=attention_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=False,
            )
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(new_context_layer_shape)
            return (context_layer,)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        attention_scores = attention_scores / list(self.key.weight.shape)[-1] ** 0.5
        
        if attention_mask is not None:
            # Apply the attention mask is (precomputed for all layers in BertModel)
            attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        attention_probs = self.dropout(attention_probs)

        # Mask heads if we want to
        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

        return outputs

class BertLayerWithInjection(BertLayer):
    def __init__(self, config):
        super().__init__(config)
        # Replace self attention
        self.attention.self = EntityInjectionSelfAttention(config)
        self.is_injection_layer = True

    def set_entity_tokens(self, entity_tokens):
        self.attention.self.entity_tokens = entity_tokens

class BertOperator(OnceOperator, abc.ABC):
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
        
        # Entity Injection Config
        self.entity_injection_layer = kwargs.get('entity_injection_layer', [6])
        if isinstance(self.entity_injection_layer, int):
            self.entity_injection_layer = [self.entity_injection_layer]
        self.enable_entity_injection = len(self.entity_injection_layer) > 0
            
        self.entity_id_dim = kwargs.get('entity_id_dim', 256) 
        
        self.knowledge_injection = None
        if self.enable_entity_injection:
            self.num_entity = 32446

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
                num_entity=self.num_entity,
                entity_relation_embed=kg_emb,
                entity_description_embed=text_emb,
                d_model=int(kwargs.get('d_model', 256)),
                nhead=int(kwargs.get('knowledge_nhead', 4)),
                dim_feedforward=int(kwargs.get('knowledge_dim_feedforward', 1024)),
                num_hidden_layer=int(kwargs.get('knowledge_num_hidden_layer', 1)),
                dropout=float(kwargs.get('knowledge_dropout', 0.1)),
                num_query_tokens=kwargs.get('num_entity_tokens', 8),
                output_dim=self.transformer.config.hidden_size,
                entity_pad_token_id=0
            )

        self.load_entity_pretrain = kwargs.get('load_entity_pretrain', True)
        self.joint_train = kwargs.get('joint_train', False)
        self.contrastive_temperature = self._resolve_float(kwargs.get('contrastive_temperature'), 0.07)
        self.contrastive_weight = self._resolve_float(kwargs.get('contrastive_weight'), 1.0)
        self._aux_losses = []

        pretrain_path = 'entity_compressor_pretrain.pt'
        if self.enable_entity_injection and self.load_entity_pretrain and os.path.exists(pretrain_path):
            print(f"Loading pretrained entity compressor from {pretrain_path}")
            try:
                state_dict = torch.load(pretrain_path, map_location='cpu')
                # Try to load state dict. Might fail if keys don't match new structure.
                # Assuming user handles this or compatible keys.
                self.knowledge_injection.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"Failed to load pretrain weights: {e}")

        self._prepare_network()
        self._inject_layer()
        
        # Freeze Item Encoder Logic
        if kwargs.get('freeze_item_encoder', False):
            print("Freezing Item Encoder (BERT) parameters...")
            for param in self.transformer.parameters():
                param.requires_grad = False
        
        # First enable all gradients for knowledge_injection
        if self.enable_entity_injection:
            for param in self.knowledge_injection.parameters():
                param.requires_grad = True

        if self.transformer.config.hidden_size != self.config.input_dim:
            raise ValueError(f'In {self.classname}, hidden_size of transformer ({self.transformer.config.hidden_size}) '
                             f'does not match input_dim ({self.config.input_dim})')

    def _inject_layer(self):
        # Replace the layers at entity_injection_layer
        for layer_idx in self.entity_injection_layer:
            
            if 0 <= layer_idx < len(self.transformer.encoder.layer):
                original_layer = self.transformer.encoder.layer[layer_idx]
                # Only replace if not already replaced (in case of duplicate indices)
                if not isinstance(original_layer, BertLayerWithInjection):
                    new_layer = BertLayerWithInjection(self.transformer.config)
                    # Copy weights
                    new_layer.load_state_dict(original_layer.state_dict(), strict=False)
                    self.transformer.encoder.layer[layer_idx] = new_layer
                    print(f"Injected Entity Layer at index {layer_idx}")
            else:
                print(f"Warning: Entity Injection Layer {layer_idx} out of range for current sliced model.")

    def _set_layer_entity_tokens(self, tokens):
        for layer_idx in self.entity_injection_layer:
            if 0 <= layer_idx < len(self.transformer.encoder.layer):
                layer = self.transformer.encoder.layer[layer_idx]
                if hasattr(layer, 'set_entity_tokens'):
                    layer.set_entity_tokens(tokens)

    def forward(self, embeddings, mask=None, **kwargs):
        if not self.enable_entity_injection:
            return super().forward(embeddings, mask=mask, **kwargs)

        try:
            entity_ids = kwargs.get('entity_ids')
            if entity_ids is not None:
                entity_input = entity_ids.unsqueeze(1)
                entity_mask = (entity_input != 0).long()
                entity_tokens = self.knowledge_injection(entity_input, entity_mask)
                self._set_layer_entity_tokens(entity_tokens)
                if self.training and self.joint_train and self.contrastive_weight > 0:
                    contrastive_loss = self.knowledge_injection.compute_contrastive_loss(
                        entity_input,
                        entity_mask,
                        temperature=self.contrastive_temperature,
                    )
                    if contrastive_loss is not None:
                        self._aux_losses.append(contrastive_loss * self.contrastive_weight)
            else:
                self._set_layer_entity_tokens(None)

            return super().forward(embeddings, mask=mask, **kwargs)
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

    def _slice_transformer_layers(self):
        self.transformer.encoder.layer = self.transformer.encoder.layer[self.config.tune_from + 1:]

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

    def _lora_encoder(self, peft_config: PeftConfig):
        self.transformer.encoder = get_peft_model(self.transformer.encoder, peft_config)
        self.transformer.encoder.print_trainable_parameters()

    def _loop_forward(
        self,
        hidden_states: torch.FloatTensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
        **kwargs
    ):
        input_shape = hidden_states.size()[:-1]
        extended_attention_mask = self.transformer.get_extended_attention_mask(attention_mask, input_shape)
        layer_head_mask = self.transformer.encoder.get_head_mask(None, self.transformer.config.num_hidden_layers)
        
        for i, layer_module in enumerate(self.transformer.encoder.layer):
            layer_outputs = layer_module(hidden_states, extended_attention_mask, layer_head_mask[i])

            hidden_states = layer_outputs[0]
        return hidden_states

class BertBaseOperator(BertOperator):
    pass


class BertLargeOperator(BertOperator):
    pass
