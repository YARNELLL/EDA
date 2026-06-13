"""
manager.py

One-stop convenience wrapper that ties together *everything* required to
run an experiment with **Legommender**:

    • loads / prepares all UnitTypes (items, users, interactions)
    • selects the concrete *operator / predictor* classes from
      `ClassHub` according to the yaml-config
    • builds a fully fledged `LegoConfig`   (operators, predictor, …)
    • instantiates
          – `Legommender` (the neural network)
          – `Resampler`   (dataset pre-processing helper)
    • creates the individual `DataSet` objects for
          train / dev / test / fast-eval
    • hands out ready-to-use `DataLoader`s
    • switches `loader.env.Env` flags when switching between
      train / dev / test (so that the model behaves accordingly)
    • performs negative-sample filtering on the interaction UT when the
      corresponding flag is enabled

Despite its length **Manager** only contains *glue* code – it does *not*
implement any ML logic on its own.

Public interface
----------------
manager = Manager(cfg_data, cfg_embed, cfg_model, cfg_exp)

loader_train = manager.get_train_loader()
loader_dev   = manager.get_dev_loader()
loader_test  = manager.get_test_loader()

The instance also exposes a bunch of shortcuts such as `.train_ut`,
`.item_ut`, `.lego_config`, `.legommender`, … which are useful during
debugging.

Implementation notes
--------------------
1) All heavy-weight objects (datasets, models, embedding hub) are built
   exactly *once* inside the constructor – `Manager` is intended to live
   for the whole lifetime of the experiment script.

2) The class carefully respects the **negative-sampling** and
   **fast-evaluation** modes requested by the yaml:
        • `_negative_sampling()` removes positive samples from the dev
          set when the user opted for x-entropy training.
        • `create_fast_ut()` creates an artificial interaction UT that
          contains one dummy candidate per user (needed by FastItemPager
          and similar helpers).

3) A global `Env` object is used to signal the current phase
   (train / dev / test) to many sub-modules – `Manager.setup()` is the
   single place where these flags are set.

Only comments / doc-strings have been added – **runtime behaviour is
unchanged**.
"""

from __future__ import annotations

import os
from typing import Type, Optional

from pigmento import pnt
from torch.utils.data import DataLoader
from unitok import Symbol

from loader.class_hub import ClassHub
from loader.column_map import ColumnMap
from loader.data_set import DataSet
from loader.embedding_hub import EmbeddingHub
from loader.env import Env
from loader.resampler import Resampler
from loader.symbols import Symbols
from loader.ut.lego_ut import LegoUT
from loader.ut.ut_hub import UTHub

from model.lego_config import LegoConfig
from model.legommender import Legommender
from model.operators.base_operator import BaseOperator
from model.predictors.base_predictor import BasePredictor
from utils.structure import Structure

# Manager类核心作用：

# 数据管理：统一加载物品、用户、交互数据，处理列映射、过滤、缓存。

# 模型配置：根据配置选择模型组件（编码器、预测器），初始化全局配置。

# 嵌入管理：加载预训练嵌入并注册到嵌入中心。

# 数据集构建：生成PyTorch兼容的DataSet和DataLoader。

# 流程控制：管理训练/评估模式切换、负采样、快速评估等流程。

class Manager:
    item_ut: LegoUT # 物品数据单元
    user_ut: LegoUT # 用户数据单元
    fast_ut: LegoUT  # for fast evaluation # 快速评估专用数据单元
    item_inputs: list[str]  # 物品特征输入列名列表
    inter_uts: dict[str, LegoUT] # 交互数据单元（按模式划分）
    inter_sets: dict[str, DataSet]  # 交互数据集（按模式划分）
    cm: ColumnMap # 列名映射配置

    item_operator_class: Optional[Type[BaseOperator]] # 物品编码器类
    user_operator_class: Type[BaseOperator] # 用户编码器类
    predictor_class: Type[BasePredictor] # 预测器类
    lego_config: LegoConfig # 全局配置对象
    # 模式
    modes = {Symbols.train, Symbols.dev, Symbols.test} # 支持的模式（训练/验证/测试）

    embedding_hub: EmbeddingHub # 嵌入管理组件

    checkpoint_paths: list[str] # 模型检查点路径列表

    # ------------------------------------------------------------------ #
    # Constructor                                                        #
    # ------------------------------------------------------------------ #
    def __init__(self, data, embed, model, exp):
        """
        Parameters correspond to the four yaml sections:
            • data
            • embed
            • model
            • exp
        The concrete structure is already validated by the surrounding
        config loader – `Manager` just calls the `.xyz()` helpers.
        """
        self.data = data
        self.embed = embed
        self.model = model
        self.exp = exp

        self.load_data()
        self.load_model_configs()
        self.load_embeddings()
        self.lego_config.build_components() # 构建模型组件
        self.lego_config.register_inputer_vocabs()  # 注册词表 目前看到的用处是针对[PAD]、[CLS]、[SEP]构造词表

        self.legommender = Legommender(self.lego_config)    # 推荐系统主模块
        self.resampler = Resampler(self.lego_config)    # 数据重采样模块

        self.load_datasets()    # 加载数据集
        # self.load_checkpoint_paths()

    # ------------------------------------------------------------------ #
    # 1) Dataset / UnitType handling                                     #
    # ------------------------------------------------------------------ #
    def load_items(self):
        ut = UTHub.get(self.data.item.ut) # 获取路径 # 从UTHub获取LegoUT实例
        # inputs = self.data.item.inputs()
        inputs = self.data.item.inputs  # 获取配置中的输入列

        input_cols = [] # 最终输入列列表
        selected_attrs = dict() # 列名与截断配置的映射
        for value in inputs:
            # Check if value is dict-like (including oba.Obj)
            col, truncate = None, None

            if isinstance(value, str) and '|' in value:
                maybe_col, maybe_truncate = value.rsplit('|', 1)
                maybe_col = maybe_col.strip()
                maybe_truncate = maybe_truncate.strip()
                if maybe_col:
                    col = maybe_col
                    try:
                        truncate = int(maybe_truncate)
                    except (TypeError, ValueError):
                        truncate = None
            
            if (hasattr(value, 'items') and callable(value.items)) or isinstance(value, dict):
                items = list(value.items())
                if len(items) == 1:
                    col, truncate = items[0]
            
            if col is None:
                col, truncate = value, None
            
            # Ensure col is string (e.g. from oba.Obj)
            col_str = str(col)
            
            # Filter out empty Obj artifacts or invalid columns
            if col_str == 'Obj()':
                continue
                
            col = col_str

            # 处理列复制逻辑（如 "current_col -> new_col"）
            with ut:
                current_col = None
                if '->' in col:
                    # 立即复制列（非延迟）
                    current_col, col = list(map(str.strip, col.split('->')))
                    ut.replicate(current_col, col, lazy=False)
                elif '-->' in col:
                    # 延迟复制列（lazy=True）
                    current_col, col = list(map(str.strip, col.split('-->')))
                    ut.replicate(current_col, col, lazy=True)
                if current_col is not None:
                    pnt(f'Replicated {current_col} to {col}') # 打印日志
            
            # 记录最终列名和截断配置
            selected_attrs[col] = truncate
            input_cols.append(col)

        entity_col = 'all_ent_wikidata_ids'
        item_config = getattr(getattr(self.model, 'config', None), 'item_config', None)
        injection_layers = getattr(item_config, 'entity_injection_layer', None) if item_config is not None else None
        injection_enabled = (
            injection_layers is not None
            and str(injection_layers) != 'Obj()'
            and not (isinstance(injection_layers, list) and len(injection_layers) == 0)
        )
        if injection_enabled and entity_col not in input_cols:
            raise ValueError(
                f'entity injection enabled but item inputs missing {entity_col}. '
                f'resolved inputs: {input_cols}'
            )

        # 添加主键列并重建UT
        selected_attrs[ut.key_job.name] = None
        ut.rebuild(selected_attrs)  # 根据选中列重建数据单元
        pnt(f'item inputs resolved: {input_cols}')
        return ut, input_cols

    def load_users(self):
        ut = UTHub.get(self.data.user.ut)
        # 按配置截断用户历史序列
        if self.data.user.truncate:
            ut.retruncate(
                self.cm.history_col,
                self.data.user.truncate
            )
        return ut

    def load_interactions(self):
        uts = dict()
        for mode in self.modes: # 遍历所有模式（train/dev/test）
            uts[mode] = UTHub.get(self.data.inter[mode.name], use_filter_cache=True)    # 获取对应模式的交互数据路径 # 启用过滤缓存 #get函数里面也是LegoUT.load，加了一层缓存机制
        return uts

    def create_fast_ut(self):
        ut: LegoUT = LegoUT.load(self.data.inter.test)  # 加载测试集UT，不使用过滤的缓存数据
        user_num = len(self.user_ut)
        # 生成虚拟数据用于快速评估
        reset_data = {
            ut.key_job.name: list(range(user_num)), # 主键
            self.cm.item_col: [[0] for _ in range(user_num)],
            self.cm.user_col: list(range(user_num)),
            self.cm.label_col: [[0] for _ in range(user_num)],
        }
        # reset_data = {
        #     'index': [0, 1, 2, ...],
        #     'item_id': [[0], [0], [0], ...],
        #     'user_id': [0, 1, 2, ...],
        #     'click': [[0], [0], [0], ...]
        # }
        # the group column may be the same as the user column
        # 分组ID（通常=用户ID）
        reset_data.update({
            self.cm.group_col: list(range(user_num)),
        })
        # 重置数据内容
        ut.reset(reset_data)
        return ut

    def load_data(self):
        """
        Collect all UnitTypes and apply column-map & optional filters.
        """
        # Column map is global for the whole project
        self.cm = ColumnMap(**self.data.column_map())

        # Item / User UTs
        self.item_ut, self.item_inputs = self.load_items()
        self.user_ut = self.load_users()

        # Interaction UTs (train / dev / test)
        self.inter_uts = self.load_interactions()

        # Synthetic UT for fast evaluation
        self.fast_ut = self.create_fast_ut()
        self.inter_uts[Symbols.fast_eval] = self.fast_ut

        # 将用户数据合并到交互数据中
        for mode in self.inter_uts:
            with self.inter_uts[mode] as ut:
                # 存在vocab_size大小不一致问题
                ut.union(self.user_ut, soft_union=False)

        # Optional filters defined in yaml
        if self.data.inter.filters:
            for col in self.data.inter.filters:
                for filter_str in self.data.inter.filters[col]:
                    for mode in self.inter_uts:
                        ut = self.inter_uts[mode]
                        sample_num = len(ut)
                        ut.filter(filter_str, col=col) # 目前满足条件被过滤的数据
                        pnt(f'Filter {col} with {filter_str} in {mode} phase, sample num: {sample_num} -> {len(ut)}')

        # Final step: teach ColumnMap all vocab columns
        self.cm.set_column_vocab(self.fast_ut)

    # ------------------------------------------------------------------ #
    # 2) Model / operator config                                         #
    # ------------------------------------------------------------------ #
    def load_model_configs(self):
        """
        Retrieve the *classes* of item/user operators and predictor,
        instantiate a `LegoConfig`, and (optionally) perform basic
        negative-sample filtering.
        """
        operators = ClassHub.operators()
        predictors = ClassHub.predictors()

        # Item operator may be disabled
        self.item_operator_class = (
            operators(self.model.meta.item) if self.model.meta.item else None
        )
        self.user_operator_class = operators(self.model.meta.user)
        self.predictor_class = predictors(self.model.meta.predictor)

        pnt(
            f"Selected Item Encoder : "
            f"{self.item_operator_class.__name__ if self.item_operator_class else 'null'}"
        )
        pnt(f"Selected User Encoder : {self.user_operator_class.__name__}")
        pnt(f"Selected Predictor     : {self.predictor_class.__name__}")

        self.lego_config = LegoConfig(**self.model.config())
        self.lego_config.set_component_classes(
            item_operator_class=self.item_operator_class,
            user_operator_class=self.user_operator_class,
            predictor_class=self.predictor_class,
        )
        self.lego_config.set_item_ut(self.item_ut, self.item_inputs)
        self.lego_config.set_user_ut(self.user_ut, [self.cm.history_col])
        self.lego_config.set_column_map(self.cm)

        if self.lego_config.use_neg_sampling:
            self.negative_sampling()

    # ------------------------------------------------------------------ #
    # 3) Embedding hub                                                   #
    # ------------------------------------------------------------------ #
    def load_embeddings(self):
        self.eh = EmbeddingHub(
            embedding_dim=self.lego_config.item_hidden_size,
            transformation=self.embed.transformation,
            transformation_dropout=self.embed.transformation_dropout,
        )
        for info in self.embed.embeddings: # 这里可以添加多个嵌入向量源
            self.eh.load_pretrained_embedding(**info)
        if self.lego_config.use_item_content:   # 注册词表或数据单元
            self.eh.register_ut(self.item_ut, self.item_inputs)
        else:
            self.eh.register_vocab(self.item_ut.key_feature.tokenizer.vocab)

        self.lego_config.set_embedding_hub(self.eh)

    # ------------------------------------------------------------------ #
    # 4) Optional negative-sampling filter                               #
    # ------------------------------------------------------------------ #
    def negative_sampling(self):
        modes = [Symbols.train]
        if self.exp.policy.simple_dev:
            modes.append(Symbols.dev)

        filter_str = 'lambda x: x == 1' # 这里使用了新的过滤机制，会缓存，这里过滤的是正样本

        for mode in modes:
            ut = self.inter_uts[mode]
            if not ut:
                continue
            before = len(ut)
            ut.filter(filter_str, col=self.cm.label_col)
            pnt(
                f"Filter {self.cm.label_col} with {filter_str} in {mode} phase: "
                f"{before} → {len(ut)}"
            )

    # ------------------------------------------------------------------ #
    # 5) Wrap UTs in DataSet + Resampler                                 #
    # ------------------------------------------------------------------ #
    def load_datasets(self):
        self.inter_sets = {
            mode: DataSet(ut, resampler=self.resampler)
            for mode, ut in self.inter_uts.items()
        }

    # ------------------------------------------------------------------ #
    # Pretty printing helpers                                            #
    # ------------------------------------------------------------------ #
    def stringify(self):
        for mode in self.modes:
            if mode in self.inter_uts:
                pnt(self.inter_uts[mode][0])
                break
        for mode in self.modes:
            if mode in self.inter_uts:
                pnt(Structure().analyse_and_stringify(self.inter_sets[mode][0]))
                break

    # ------------------------------------------------------------------ #
    # DataLoader helpers                                                 #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_num_workers(raw_num_workers) -> int:
        num_workers = int(raw_num_workers)
        if num_workers >= 0:
            return num_workers
        cpu_count = os.cpu_count() or 1
        return max(min(cpu_count - 1, 32), 1)

    def _get_loader(self, mode: Symbol):
        num_workers = self._resolve_num_workers(getattr(self.exp.policy, "num_workers", 5))
        persistent_workers = (
            bool(getattr(self.exp.policy, "persistent_workers", num_workers > 0))
            if num_workers > 0 else False
        )
        prefetch_factor = getattr(self.exp.policy, "prefetch_factor", None)

        loader_kwargs = dict(
            dataset=self.inter_sets[mode],
            shuffle=mode is Symbols.train,
            batch_size=self.exp.policy.batch_size,
            pin_memory=self.exp.policy.pin_memory,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
        )

        if num_workers > 0 and prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor

        return DataLoader(**loader_kwargs)

    # Shortcuts
    train_ut = property(lambda self: self.inter_uts[Symbols.train])
    dev_ut = property(lambda self: self.inter_uts[Symbols.dev])
    test_ut = property(lambda self: self.inter_uts[Symbols.test])

    train_set = property(lambda self: self.inter_sets[Symbols.train])
    dev_set = property(lambda self: self.inter_sets[Symbols.dev])
    test_set = property(lambda self: self.inter_sets[Symbols.test])

    # Public loaders
    def get_train_loader(self, setup=Symbols.train):
        self.setup(setup)
        return self._get_loader(Symbols.train)

    def get_dev_loader(self, setup=Symbols.dev):
        self.setup(setup)
        return self._get_loader(Symbols.dev)

    def get_test_loader(self, setup=Symbols.test):
        self.setup(setup)
        return self._get_loader(Symbols.test)

    # ------------------------------------------------------------------ #
    # Phase switching                                                    #
    # ------------------------------------------------------------------ #
    def setup(self, mode: Symbol):
        """
        Switch the global `Env` flags, set PyTorch modules to the
        correct state (train / eval) and handle *representation caches*.
        """
        if mode is Symbols.train:
            Env.train()
            self.legommender.train()
            self.legommender.cacher.clean()
            self.resampler.clear_user_cache()
            return

        # ─ evaluation / test ─
        if mode is Symbols.dev:
            Env.dev()
        else:  # Symbols.test
            Env.test()

        self.legommender.eval()

        # Build (or refresh) the item / user caches
        self.legommender.cacher.cache(
            item_contents=self.resampler.item_cache,
            user_contents=self.inter_sets[Symbols.fast_eval],
        )
