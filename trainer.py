"""
trainer.py

Full *train → dev-eval → test* pipeline including
------------------------------------------------
• model initialisation (handled by `BaseLego`)
• optimizer & LR-scheduler setup
• training loop with gradient accumulation
• periodic *dev* set evaluation (+ early stopping)
• final *test* set evaluation
• optional live experiment tracking via a remote «lego-server»

The class hierarchy looks as follows::

    BaseLego
        ▲
        ├── Tester     (adds evaluate / latency benchmark)
        │        ▲
        │        └── Trainer  ←  THIS FILE
        │
        └── Sizer / Splitter / …

Key features
------------
1. *Live* experiment
   If the user passes `--session <SESSION_ID>` the script connects to a
   lego-server instance, verifies that the local signature / seed match
   the remote record and then periodically pushes updates (log file,
   final metrics, …).

2. *Early stopping*
   Implemented via `utils.monitor.Monitor` which tracks a target metric
   (`exp.store.metric`) and stops training once the validation score
   stops improving for `patience` epochs.

3. *Gradient accumulation*
   The inner loop aggregates gradients over
   `exp.policy.accumulate_batch` mini-batches before calling
   `optimizer.step()`.  This is handy when GPU memory is limited.

4. *Checkpointing*
   The best model according to the monitor metric is stored via
   `self.save()` so that the subsequent `test()` phase can reload it.

CLI usage
---------
python trainer.py \
    --data  movielens \
    --model config/model/bert_recommender.yaml \
    --embed config/embed/bert.yaml \
    --exp   config/exp/default.yaml
"""

from __future__ import annotations

import os
import psutil
import torch
from typing import Dict, Any, Optional

from pigmento import pnt

# Project modules
from loader.env import Env
from loader.symbols import Symbols
from tester import Tester
from utils import bars, io
from utils.config_init import CommandInit
from utils.meaner import Meaner
from utils.metrics import MetricPool
from utils.server import Server, ExperimentBody


class Trainer(Tester):
    """
    Adds *training* capability on top of the evaluation logic provided
    by `Tester`.
    """

    BETTER_DELTA = 1e-4

    @staticmethod
    def _is_better(current: float, reference: float, minimize: bool) -> bool:
        delta = Trainer.BETTER_DELTA
        return current <= reference - delta if minimize else current >= reference + delta

    @staticmethod
    def _is_drop(current: float, previous: float, minimize: bool) -> bool:
        return not Trainer._is_better(current, previous, minimize)

    @staticmethod
    def _policy_or_default(value, default):
        if value is None:
            return default
        if type(value).__name__ == 'NotFound':
            return default
        if str(value) == 'Obj()':
            return default
        return value

    # Will be populated in `prepare_live_experiment` if `--session` is set.
    server: Optional[Server] = None

    # ------------------------------------------------------------------ #
    # Live experiment integration                                        #
    # ------------------------------------------------------------------ #
    def prepare_live_experiment(self) -> None:  # override BaseLego hook
        """
        Connect to the lego-server and perform a series of sanity checks
        (signature, seed, duplicate process, …).

        Raises
        ------
        ValueError  If any of the validations fails.
        """
        if not self.config.session:
            return  # local run, nothing to do

        # Authenticate + retrieve meta-information
        self.server = Server.auto_auth()
        experiment_info = self.server.get_experiment_info(session=self.config.session)
        experiment = ExperimentBody(experiment_info.body)

        # Ensure local run matches the server record
        if experiment.signature != Env.ph.signature:
            pnt(f"Signature mismatch: {Env.ph.signature} != {experiment.signature}")
            raise ValueError("Signature mismatch")

        if experiment.seed != self.config.seed:
            pnt(f"Seed mismatch: {self.config.seed} != {experiment.seed}")
            raise ValueError("Seed mismatch")

        if experiment.is_completed:
            pnt(f"Experiment {Env.ph.signature} is already completed.")
            raise ValueError("Experiment already completed")

        if experiment.pid is not None and psutil.pid_exists(experiment.pid):
            pnt(f"Experiment {Env.ph.signature} is already running (pid={experiment.pid}).")
            raise ValueError("Experiment already running")

        # All good – register *this* process id at the server
        self.server.register_experiment(session=self.config.session)

    # ------------------------------------------------------------------ #
    # Dev-set evaluation helpers                                         #
    # ------------------------------------------------------------------ #
    def _move_batch_to_device(self, obj):
        if torch.is_tensor(obj):
            return obj.to(Env.device, non_blocking=True)
        if isinstance(obj, dict):
            return {k: self._move_batch_to_device(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._move_batch_to_device(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self._move_batch_to_device(v) for v in obj)
        return obj

    def simple_evaluate(self, dev_bar: bars.Bar):
        """
        Compute the *training* loss over the dev loader.
        Used when `Env.simple_dev` is enabled (i.e. no additional metrics
        requested).
        """
        loader = self.manager.get_dev_loader()
        meaner = Meaner()

        for step, batch in enumerate(bar := dev_bar(loader, disable=self.disable_tqdm)):
            with torch.no_grad():
                loss = self.legommender(batch=batch)
            bar.set_postfix_str(f'loss: {meaner(loss.item()):.4f}')

        return dict(loss=meaner.mean), meaner.mean

    def dev(self, dev_bar: bars.Bar):
        """
        Full dev-set evaluation that calculates the target metric defined
        in the experiment config (`exp.store.metric`).
        """
        assert self.exp.store.metric, "A dev metric must be specified (`exp.store.metric`)."
        loader = self.manager.get_dev_loader()

        metrics = [self.exp.store.metric]
        if hasattr(self.exp, 'metrics') and self.exp.metrics:
            metrics.extend(self.exp.metrics)
        metrics = list(set(metrics))

        results = self.evaluate(loader,
                                metrics=metrics,
                                bar=dev_bar)
        return results, results[self.exp.store.metric]
    # 训练程序
    def train(self):
        dev_func = self.simple_evaluate if Env.simple_dev else self.dev
        minimize = Env.simple_dev or MetricPool.is_minimize(self.exp.store.metric)
        best_metric = None
        prev_metric = None
        consecutive_drop = 0
        lr_decay_factor = self._policy_or_default(getattr(self.exp.policy, 'lr_decay_factor', None), 0.5)
        try:
            lr_decay_factor = float(lr_decay_factor)
        except (TypeError, ValueError):
            lr_decay_factor = 0.5
        if not (0 < lr_decay_factor < 1):
            lr_decay_factor = 0.5
        # 训练需要的步数
        train_steps = len(self.manager.train_set) // self.exp.policy.batch_size
        accumulate_step = 0
        # 累积训练的步数间隔
        accumulate_batch = self._policy_or_default(getattr(self.exp.policy, 'accumulate_batch', None), 1)
        try:
            accumulate_batch = int(accumulate_batch)
        except (TypeError, ValueError):
            accumulate_batch = 1
        accumulate_batch = max(accumulate_batch, 1)

        # Interval at which we log `loss=` lines to the .log file
        check_interval = self._policy_or_default(getattr(self.exp.policy, 'check_interval', None), 0)
        try:
            check_interval = int(check_interval)
        except (TypeError, ValueError):
            check_interval = 0
        if check_interval and check_interval < 0:
            # Interpret negative value as "n chunks per epoch"
            check_interval = max(train_steps // (-check_interval), 1)

        loader = self.manager.get_train_loader()

        use_amp = self._policy_or_default(getattr(self.exp.policy, 'bf16', None), False)
        if use_amp:
            pnt("Using BF16 Mixed Precision Training")
        use_flash_attention = self._policy_or_default(getattr(self.exp.policy, 'flash_attention', None), True)
        if isinstance(use_flash_attention, str):
            use_flash_attention = use_flash_attention.strip().lower() in {'true', '1', 'yes', 'y', 'on'}
        else:
            use_flash_attention = bool(use_flash_attention)
        if use_flash_attention and torch.cuda.is_available():
            if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
                torch.backends.cuda.enable_flash_sdp(True)
            if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            if hasattr(torch.backends.cuda, 'enable_math_sdp'):
                torch.backends.cuda.enable_math_sdp(True)
            pnt('Flash attention backend preference enabled (SDPA)')
        use_compile = self._policy_or_default(getattr(self.exp.policy, 'compile', None), False)
        if isinstance(use_compile, str):
            use_compile = use_compile.strip().lower() in {'true', '1', 'yes', 'y', 'on'}
        else:
            use_compile = bool(use_compile)
        compile_mode = self._policy_or_default(getattr(self.exp.policy, 'compile_mode', None), 'reduce-overhead')
        compile_backend = self._policy_or_default(getattr(self.exp.policy, 'compile_backend', None), 'inductor')
        compile_dynamic = self._policy_or_default(getattr(self.exp.policy, 'compile_dynamic', None), False)
        if isinstance(compile_dynamic, str):
            compile_dynamic = compile_dynamic.strip().lower() in {'true', '1', 'yes', 'y', 'on'}
        else:
            compile_dynamic = bool(compile_dynamic)
        has_entity_injection = bool(
            hasattr(self.legommender, 'item_op')
            and getattr(self.legommender.item_op, 'enable_entity_injection', False)
        )
        if has_entity_injection and compile_mode == 'reduce-overhead':
            compile_mode = 'max-autotune-no-cudagraphs'
            pnt('Detected entity injection, switch compile_mode to max-autotune-no-cudagraphs')
        train_model = self.legommender
        if use_compile:
            if hasattr(torch, 'compile'):
                train_model = torch.compile(
                    self.legommender,
                    mode=compile_mode,
                    backend=compile_backend,
                    dynamic=compile_dynamic,
                )
                pnt(
                    f'Using torch.compile mode={compile_mode}, '
                    f'backend={compile_backend}, dynamic={compile_dynamic}'
                )
            else:
                pnt('torch.compile is not available in current torch build, fallback to eager mode')
        postfix_interval = self._policy_or_default(getattr(self.exp.policy, 'postfix_interval', None), 0)
        try:
            postfix_interval = int(postfix_interval)
        except (TypeError, ValueError):
            postfix_interval = 0
        postfix_interval = max(postfix_interval, 0)
        epoch_batch = self._policy_or_default(getattr(self.exp.policy, 'epoch_batch', None), 0)
        try:
            epoch_batch = int(epoch_batch)
        except (TypeError, ValueError):
            epoch_batch = 0

        self.optimizer.zero_grad(set_to_none=True)
        for epoch in range(self.exp.policy.epoch):
            self.legommender.train()
            self.manager.setup(Symbols.train)
            epoch_loss_sum = 0.0
            epoch_contrastive_loss_sum = 0.0
            epoch_loss_count = 0

            for step, batch in enumerate(bar := bars.TrainBar(epoch=epoch)(loader,
                                                                           disable=self.disable_tqdm)):
                batch = self._move_batch_to_device(batch)
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                    loss = train_model(batch=batch)
                loss.backward()
                epoch_loss_sum += loss.detach().item()
                loss_breakdown = getattr(self.legommender, 'latest_loss_breakdown', None)
                if isinstance(loss_breakdown, dict):
                    contrastive = loss_breakdown.get('contrastive_loss')
                    if isinstance(contrastive, torch.Tensor):
                        epoch_contrastive_loss_sum += contrastive.detach().item()
                    elif contrastive is not None:
                        epoch_contrastive_loss_sum += float(contrastive)
                epoch_loss_count += 1

                if postfix_interval and (step + 1) % postfix_interval == 0:
                    train_loss = epoch_loss_sum / epoch_loss_count
                    train_contrastive_loss = epoch_contrastive_loss_sum / epoch_loss_count
                    bar.set_postfix_str(f'loss: {train_loss:.4f}, ctr: {train_contrastive_loss:.6f}')

                accumulate_step += 1
                if accumulate_step == accumulate_batch:
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    accumulate_step = 0

                if check_interval and (step + 1) % check_interval == 0:
                    train_loss = epoch_loss_sum / epoch_loss_count
                    train_contrastive_loss = epoch_contrastive_loss_sum / epoch_loss_count
                    self.log_interval(epoch, step, train_loss, train_contrastive_loss)

                if epoch_batch:
                    if epoch_batch < 0:
                        if step > max(train_steps // (-epoch_batch), 1):
                            break
                    else:
                        if step > epoch_batch:
                            break

            if accumulate_step:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                accumulate_step = 0
            train_loss = epoch_loss_sum / max(epoch_loss_count, 1)
            dev_bar = bars.DevBar(epoch=epoch, train_loss=train_loss)
            dev_results, monitor_metric = dev_func(dev_bar)
            self.log_epoch(epoch, dev_results)

            if best_metric is None or self._is_better(monitor_metric, best_metric, minimize):
                best_metric = monitor_metric
                self.save()
                consecutive_drop = 0
                if self.config.model.name == 'BERT-MINER-Entity' and hasattr(self.legommender, 'item_op'):
                    try:
                        item_op = self.legommender.item_op
                        if not bool(getattr(item_op, 'enable_entity_injection', False)):
                            continue
                        path = os.path.join(Env.ph.run_dir, 'miner_entity_best.pt')
                        knowledge_injection = getattr(item_op, 'knowledge_injection', None)
                        if knowledge_injection is not None:
                            custom_state = {
                                'knowledge_injection': knowledge_injection.state_dict(),
                                'entity_injection_layer': getattr(item_op, 'entity_injection_layer', []),
                                'config': self.config.model.config.item_config
                            }
                        else:
                            legacy_modules = ['entity_compressor', 'id_proj', 'kg_proj', 'text_proj', 'entity_id_embedding']
                            if not all(hasattr(item_op, module_name) for module_name in legacy_modules):
                                continue
                            custom_state = {
                                'entity_compressor': item_op.entity_compressor.state_dict(),
                                'id_proj': item_op.id_proj.state_dict(),
                                'kg_proj': item_op.kg_proj.state_dict(),
                                'text_proj': item_op.text_proj.state_dict(),
                                'entity_id_embedding': item_op.entity_id_embedding.state_dict(),
                                'entity_injection_layer': item_op.entity_injection_layer,
                                'config': self.config.model.config.item_config
                            }
                        torch.save(custom_state, path)
                        pnt(f"Saved custom entity checkpoint to {path}")
                    except Exception as e:
                        pnt(f"Failed to save custom entity checkpoint: {e}")
            elif prev_metric is not None and self._is_drop(monitor_metric, prev_metric, minimize):
                consecutive_drop += 1
                old_lrs = [param_group['lr'] for param_group in self.optimizer.param_groups]
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = param_group['lr'] * lr_decay_factor
                new_lrs = [param_group['lr'] for param_group in self.optimizer.param_groups]
                pnt(f"Metric dropped. Reduce lr by factor {lr_decay_factor}: {old_lrs} -> {new_lrs}")
                if consecutive_drop >= 2:
                    pnt('Early stop triggered due to two consecutive metric drops.')
                    break
            else:
                consecutive_drop = 0
            prev_metric = monitor_metric

        pnt('Training Ended')

    # ------------------------------------------------------------------ #
    # Overwrite `Tester.test()` to also upload results                    #
    # ------------------------------------------------------------------ #
    def test(self):
        results = super().test()
        self.complete_live_experiment(results)

    # ------------------------------------------------------------------ #
    # Custom Logging (Requirement 4.3)                                   #
    # ------------------------------------------------------------------ #
    def log_interval(self, epoch: int, step: int, loss: float, contrastive_loss: float = 0.0) -> None:
        grad_norm = 0.0
        log_grad_norm = getattr(self.exp.policy, 'log_grad_norm', False)
        if log_grad_norm and hasattr(self.legommender, 'item_op') and hasattr(self.legommender.item_op, 'entity_compressor'):
            params = []
            item_op = self.legommender.item_op
            for module in [item_op.entity_compressor, item_op.id_proj, item_op.kg_proj, item_op.text_proj, item_op.entity_id_embedding]:
                if hasattr(module, 'parameters'):
                    params.extend(module.parameters())
            grads = [p.grad for p in params if p.grad is not None]
            if grads:
                grad_norm = torch.norm(torch.stack([torch.norm(g.detach()) for g in grads])).item()

        if torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated() / 1024 / 1024
            gpu_reserved = torch.cuda.memory_reserved() / 1024 / 1024
            gpu_peak = torch.cuda.max_memory_allocated() / 1024 / 1024
        else:
            gpu_allocated = 0.0
            gpu_reserved = 0.0
            gpu_peak = 0.0
        cpu_rss = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

        msg = (
            f'[epoch {epoch}] step {step}, loss {loss:.4f}, contrastive_loss {contrastive_loss:.6f}, '
            f'entity_grad_norm {grad_norm:.4f}, '
            f'gpu_allocated {gpu_allocated:.2f}MB, gpu_reserved {gpu_reserved:.2f}MB, '
            f'gpu_peak {gpu_peak:.2f}MB, cpu_rss {cpu_rss:.2f}MB'
        )
        pnt(msg)
        io.file_save(
            Env.ph.log_path,
            msg + '\n',
            append=True
        )

    # ------------------------------------------------------------------ #
    # Helper: purify console log before uploading                         #
    # ------------------------------------------------------------------ #
    @staticmethod
    def get_pured_log() -> str:
        """
        Remove carriage-return artifacts from the console log so that the
        file is nicely readable in a browser.
        """
        log_bin = io.file_load(Env.ph.log_path, binary=True)
        lines = log_bin.split(b'\n')
        cleaned_lines = [
            line[line.rfind(b'\r') + 1:] if b'\r' in line else line
            for line in lines
        ]
        return b'\n'.join(cleaned_lines).decode('utf-8', errors='replace')

    # ------------------------------------------------------------------ #
    # Notify lego-server that the experiment is finished                  #
    # ------------------------------------------------------------------ #
    def complete_live_experiment(self, results: Dict[str, float]) -> None:
        if not self.config.session:
            return  # local run

        log = self.get_pured_log()
        performance = io.json_dumps(results)

        self.server.complete_experiment(
            session=self.config.session,
            log=log,
            performance=performance
        )
        pnt(f"Experiment {Env.ph.signature} completed and uploaded to lego-server.")

    # ------------------------------------------------------------------ #
    # `BaseLego` hook                                                    #
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        """
        Full workflow:
        1. optimiser / scheduler init
        2. (optional) checkpoint load
        3. training
        4. reload best checkpoint
        5. final test evaluation
        """
        self.init_optimizer()
        self.init_scheduler()
        self.load()                   # might load previous weights
        self.train()                  # dev evaluation + early stop inside
        self.load(Env.ph.signature)   # reload best model
        self.test()                   # test set evaluation


def get_configurations(kwargs=None):
    # print(kwargs)
    return CommandInit(
        required_args=['data', 'model'],
        default_args=dict(
            embed='config/embed/null.yaml',
            exp='config/exp/default.yaml',
            hidden_size=256,
            item_hidden_size='${hidden_size}$',
            item_page_size=64,
        ),
    ).parse(kwargs=kwargs)


# ---------------------------------------------------------------------- #
# Stand-alone CLI                                                        #
# ---------------------------------------------------------------------- #
if __name__ == '__main__':
    configuration = get_configurations()
    trainer = Trainer(config=configuration)
    trainer.run()
