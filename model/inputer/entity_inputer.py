from collections import OrderedDict
from typing import Dict, List, Optional
import os

from pigmento import pnt

import torch
from unitok import UniTok, Vocab

from loader.env import Env
from model.inputer.concat_inputer import ConcatInputer


class EntityConcatInputer(ConcatInputer):
    """
    Entity-aware inputer that extends ConcatInputer to seamlessly integrate three
    entity feature sources into the same flattened sequence layout produced by the
    parent class.

    Design goals:
    - Keep full compatibility with ConcatInputer: outputs remain
      - sample_rebuilder -> { 'input_ids': Dict[str, Tensor], 'attention_mask': Tensor }
      - get_mask -> Tensor
      - get_embeddings -> Tensor with shape [B, L, D]
    - Provide a clean and explicit organization for three entity sources:
      1) entity_id            (uses the UT column as the anchor, e.g. 'all_ent_wikidata_ids')
      2) entity_relation      (virtual layer; shares positions with entity_id)
      3) entity_description   (virtual layer; shares positions with entity_id)

    Two modes:
    - 'sum' (default): three entity features (id/relation/description) are aligned at anchor positions and summed.
    - 'concat': keep the original (parent) sequence untouched, then append two segments to the tail,
      where each segment is a copy of the anchor entity ids and will be embedded by entity_relation/entity_description respectively.
    """

    # names for additional virtual layers backed by pretrained embeddings in EmbeddingHub
    ENTITY_RELATION = 'entity_relation'
    ENTITY_DESCRIPTION = 'entity_description'
    FILE_DIR = os.path.join('data', 'embeddings')

    # combination modes
    MODE_SUM = 'sum'
    MODE_CONCAT = 'concat'

    def __init__(
        self,
        ut,
        inputs: List[str],
        embedding_hub,
        max_entity_num: int = 5,
        entity_anchor_col: str = 'all_ent_wikidata_ids',
        entity_mode: str = MODE_CONCAT,
        **kwargs,
    ):
        # set anchor/mode BEFORE super so max_sequence_len calculation can see them
        self.entity_anchor_col = entity_anchor_col
        self.entity_mode = entity_mode
        # anchor max len is needed for concat length extension
        self._anchor_max_len = (ut.meta.jobs[entity_anchor_col].max_len or 1) if ut is not None else 1

        super().__init__(ut=ut, inputs=inputs, embedding_hub=embedding_hub, **kwargs)
        self.max_entity_num = max_entity_num

        # virtual sources that should align with the anchor
        self._entity_virtual_cols: List[str] = [
            self.ENTITY_RELATION,
            self.ENTITY_DESCRIPTION,
        ]

    # ------------------------------
    # Vocabulary exposure
    # ------------------------------
    def get_vocabs(self) -> Optional[List[Vocab]]:
        """
        Expose special token vocab (parent) and register shadow vocabs for
        entity_relation and entity_description so EmbeddingHub can load their
        pretrained weights. The two shadow vocabs strictly follow the same
        token order as the anchor UT vocab (entities), ensuring they share the
        exact same indexing with entity_id. Works for both 'sum' and 'concat' modes.
        """
        # base vocabs (e.g., special tokens) from parent
        vocabs = super().get_vocabs() or []

        # Build shadow vocabs for virtual sources with identical tokens/order
        with UniTok() as ut:
            rel_vocab = Vocab(name=self.ENTITY_RELATION).load(self.FILE_DIR)
            desc_vocab = Vocab(name=self.ENTITY_DESCRIPTION).load(self.FILE_DIR)

        return vocabs + [rel_vocab, desc_vocab]

    # ------------------------------
    # Lengths
    # ------------------------------
    def get_max_sequence_len(self):
        """
        Extend sequence length in 'concat' mode to accommodate two appended segments
        that mirror the anchor entity ids. In 'sum' mode, keep parent's length.
        """
        base_len = super().get_max_sequence_len()
        if self.entity_mode == self.MODE_CONCAT:
            # two extra segments, each up to anchor max length
            return base_len + 2 * self._anchor_max_len
        return base_len

    # ------------------------------
    # Sample -> Sparse layout
    # ------------------------------
    def sample_rebuilder(self, sample: Dict) -> Dict:
        """
        Build the base sparse layout via the parent.
        - sum mode: inject two virtual layers ('entity_relation', 'entity_description') that mirror
          the anchor entity column's token positions and indices.
        - concat mode: keep the base layout unchanged, then append two new segments to the tail,
          copying the anchor entity ids into the respective virtual layers. Attention mask is extended accordingly.
        """
        result = super().sample_rebuilder(sample)

        # If the anchor column is not part of the inputs (edge case), just return base
        input_ids: Dict[str, torch.Tensor] = result['input_ids']
        if self.entity_anchor_col not in input_ids:
            return result

        if self.entity_mode == self.MODE_SUM:
            # align-and-sum: create two virtual sparse layers aligned with the anchor positions
            anchor_vec: torch.Tensor = input_ids[self.entity_anchor_col]  # [L]
            valid_pos = anchor_vec > Env.UNSET
            for col in self._entity_virtual_cols:
                vec = torch.ones_like(anchor_vec) * Env.UNSET
                vec[valid_pos] = anchor_vec[valid_pos]
                input_ids[col] = vec
            return result

        # concat mode: append two segments to the tail
        # base_end is the current effective length in the base layout
        attention_mask: torch.Tensor = result['attention_mask']
        base_end = int(attention_mask.sum().item())
        total_len = attention_mask.shape[0]

        # prepare virtual layers if not existing, with UNSET everywhere
        for col in self._entity_virtual_cols:
            if col not in input_ids:
                input_ids[col] = torch.ones(total_len, dtype=torch.long) * Env.UNSET

        # determine how many anchor ids are valid in this sample
        anchor_vec: torch.Tensor = input_ids[self.entity_anchor_col]
        # valid positions only within the base part
        base_anchor_slice = anchor_vec[:base_end]
        valid_mask = base_anchor_slice > Env.UNSET
        anchor_ids = base_anchor_slice[valid_mask]
        actual_count = int(anchor_ids.shape[0])

        # append window ranges
        seg_len = self._anchor_max_len
        rel_start = base_end
        rel_end = min(rel_start + seg_len, total_len)
        desc_start = rel_end
        desc_end = min(desc_start + seg_len, total_len)

        # fill relation segment
        if actual_count > 0 and rel_start < rel_end:
            fill_count = min(actual_count, rel_end - rel_start)
            input_ids[self.ENTITY_RELATION][rel_start: rel_start + fill_count] = anchor_ids[:fill_count]
            attention_mask[rel_start: rel_start + fill_count] = 1

        # fill description segment
        if actual_count > 0 and desc_start < desc_end:
            fill_count = min(actual_count, desc_end - desc_start)
            input_ids[self.ENTITY_DESCRIPTION][desc_start: desc_start + fill_count] = anchor_ids[:fill_count]
            attention_mask[desc_start: desc_start + fill_count] = 1

        return result

    # ------------------------------
    # Mask
    # ------------------------------
    # Inherit parent's get_mask

    # ------------------------------
    # Sparse -> Dense embeddings
    # ------------------------------
    def _resolve_vocab_name(self, col_name: str) -> str:
        """
        Resolve the vocab to be used by EmbeddingHub for a given sparse layer key.
        Priority:
        1) UT-backed column -> tokenizer vocab name from UT
        2) virtual entity cols -> the column name itself
        3) fallback -> special token vocab name (from parent)
        """
        # UT-backed column
        if self.ut.meta.jobs.has(col_name):
            return self.ut.meta.jobs[col_name].tokenizer.vocab.name
        # virtual entity sources backed by pretrained embeddings
        if col_name in self._entity_virtual_cols:
            return col_name
        # treat any other layer as special tokens layer
        return self.vocab.name

    def get_embeddings(self, batched_samples: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Combine all sparse layers into a single dense embedding sequence by summation,
        consistent with ConcatInputer behavior. In 'concat' mode, since the appended
        segments occupy disjoint positions, the summation naturally acts as concatenation.
        """
        input_ids = batched_samples['input_ids']
        shape = list(input_ids.values())[0].shape  # [B, L]

        input_embeddings = torch.zeros(
            *shape,
            self.embedding_hub.embedding_dim,
            dtype=torch.float,
        ).to(Env.device)

        for col in input_ids:
            vocab_name = self._resolve_vocab_name(col)
            seq = input_ids[col].to(Env.device)  # [B, L] or [L] will be batched by DataLoader
            # mask: 1 for valid positions, 0 for padding (Env.UNSET)
            mask = (seq > Env.UNSET).long().to(Env.device)
            seq = seq * mask

            # query EmbeddingHub by vocab name
            embedding = self.embedding_hub(vocab_name)(seq)  # [B, L, E]
            embedding = embedding * mask.unsqueeze(-1)
            input_embeddings += embedding

        return input_embeddings