# inspiration:
# 1. https://github.com/kzl/decision-transformer/blob/master/gym/decision_transformer/models/decision_transformer.py  # noqa
# 2. https://github.com/karpathy/minGPT
import os, sys
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from typing import Optional, Tuple
import math
import traceback
import time
import json
import d4rl  # noqa
import gym
import numpy as np
import pyrallis
import torch
import wandb
from utils import fixed_eval, score_history
import utils.functions as func
import utils.dt_functions_UDT as dt_func

from torch.nn import functional as F
from tqdm.auto import trange  # noqa
from dataclasses import dataclass
from utils.logger import init_logger, Logger
from utils.attack import Evaluation_Attacker
from utils.run_mean_std import RunningMeanStd
from datetime import datetime

MODEL_PATH = {
    "IQL": os.path.join(os.path.dirname(os.path.dirname(__file__)), "IQL_model"),
}


@dataclass
class TrainConfig:
    # Experiment
    eval_every: int = 10
    n_episodes: int = 10  # How many episodes run during evaluation
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_epochs: int = 100
    eval_final: int =100
    num_updates_on_epoch: int = 1000
    # model params
    embedding_dim: int = 128 # 768
    num_layers: int = 3
    num_heads: int = 1
    seq_len: int = 20
    episode_len: int = 1000
    attention_dropout: float = 0.0
    residual_dropout: float = 0.1
    embedding_dropout: float = None
    mlp_embedding: bool = False
    mlp_head: bool = False
    mlp_reward: bool = True
    embed_order: str = "rsa"
    # training params
    learning_rate: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-4
    clip_grad: Optional[float] = 0.25
    batch_size: int = 64
    update_steps: int = 100_000
    reward_scale: float = 0.001
    normalize: bool = True # Normalize states
    normalize_reward: bool = False  # Normalize reward
    recalculate_return: bool = False
    # evaluation params
    target_returns: Tuple[float, ...] = (12000.0, 6000.0)
    eval_id: str = "attack"
    eval_only: bool = False
    eval_attack: bool = False
    checkpoint_dir: str = None
    test_time: str = None
    # Wandb logging
    use_wandb: int = 1
    group: str = os.path.basename(__file__).rstrip(".py")
    env: str = ""
    seed: int = 0  # Sets Gym, PyTorch and Numpy seeds
    # dataset
    down_sample: bool = True
    sample_ratio: float = 1.0
    # others
    debug: bool = False
    alg_type: str = os.path.basename(__file__).rstrip(".py")
    logdir: str = "results"
    dataset_path: str = os.path.expanduser("~/Offline_RL/")
    save_model: bool = False
    debug_eval: bool = False
    # corruption
    corruption_agent: str = "IQL"
    corruption_seed: int = 0
    corruption_mode: str = ""  # random, adversarial
    corruption_tag: str = "" # obs, act, rew
    corruption_next_obs: float = 0.0  # 0 or 1
    corruption_rate: float = 0.3
    use_original: int = 0  # 0 or 1
    same_index: int = 0
    froce_attack: int = 0

    test_attack_mode: str = ""   # 留空表示跟随 corruption_mode，设为 "nsaop" 启用新基准

    use_udt: bool = True

    # ========== 新增：RDT 训练策略参数 ==========
    loss_fn: str = "wmse"                   # 使用 WMSE 损失
    wmse_coef: Tuple[float, float] = (0.0, 0.0)  # (act, rew) 的 WMSE 系数
    reward_coef: float = 1.0                # 奖励预测损失的权重
    recalculate_return: bool = False        # 是否重新计算回报
    correct_freq: int = 1                   # 异常值校正频率
    correct_start: int = 50                 # 从第几个 epoch 开始校正
    correct_thershold: Tuple[float] = None  # 异常值校正阈值 (act, rew)
    # ===========================================
    # 消融实验开关
    use_uncertainty_weighting: bool = True  # True = 完整 UDT，False = 消融掉不确定性加权
    use_gating: bool = True  # True = 完整 UDT，False = 全局关闭门控

    # Optional fixed-checkpoint evaluation (--eval_only True)
    eval_all_checkpoints: bool = False
    eval_epoch: Optional[int] = None
    eval_seed: Optional[int] = None
    eval_target_return: Optional[float] = None

    def __post_init__(self):
        # train
        # if not self.eval_only:
        if True:
            if self.corruption_tag == "obs":
                self.corruption_obs = 1.0
                self.corruption_act = 0.0
                self.corruption_rew = 0.0
            if self.corruption_tag == "act":
                self.corruption_obs = 0.0
                self.corruption_act = 1.0
                self.corruption_rew = 0.0
            if self.corruption_tag == "rew":
                self.corruption_obs = 0.0
                self.corruption_act = 0.0
                self.corruption_rew = 1.0
            # target_returns and reward_scale
            if self.env.startswith("antmaze"):
                self.target_returns = [1.0, 0.5]
                self.reward_scale = 1.0
            if self.env.startswith("hopper"):
                self.target_returns = [3600, 1800]
                self.reward_scale = 0.001
            if self.env.startswith("halfcheetah"):
                self.target_returns = [12000, 6000]
                self.reward_scale = 0.001
            if self.env.startswith("walker"):
                self.target_returns = [5000, 2500]
                self.reward_scale = 0.001
            if self.env.startswith("kitchen"):
                self.target_returns = [400, 500] # 500
                self.reward_scale = 1.0
            if self.env.startswith("door"):
                self.target_returns = [2900, 1450]
                self.reward_scale = 1.0
            if self.env.startswith("pen"):
                self.target_returns = [3100, 1550]
                self.reward_scale = 1.0
            if self.env.startswith("hammer"):
                self.target_returns = [12800, 6400]
                self.reward_scale = 1.0
            if self.env.startswith("relocate"):
                self.target_returns = [4300, 2150]
                self.reward_scale = 1.0
            # sample ratio
            if self.down_sample:
                if self.env.startswith("kitchen"):
                    self.sample_ratio = 1.0
                if "medium-expert" in self.env:
                    self.sample_ratio = 0.01
                if "medium-replay" in self.env:
                    self.sample_ratio = 0.1
                if "medium-v2" in self.env:
                    self.sample_ratio = 0.02
                key = self.env.split("-")[0]
                if key in ["door", "pen", "hammer", "relocate"]:
                    self.sample_ratio = 0.01
            # others
            if self.env.startswith("antmaze"):
                self.num_epochs = 100
                self.n_episodes = 100
            if self.corruption_mode == "random" and self.corruption_rew > 0.0:
                self.corruption_rew *= 30
                # RDT params
            if "medium-replay" in self.env and self.sample_ratio == 0.1:
                self.reward_coef = 1.0
                self.wmse_coef = (1.0, 1.0)
                self.embedding_dropout = 0.2
                if self.corruption_obs > 0.0:
                    self.correct_thershold = None
                if self.corruption_act > 0.0:
                    self.correct_thershold = (6.0, 0.0)
                if self.corruption_rew > 0.0:
                    self.correct_thershold = (0.0, 6.0)
                if self.corruption_rew > 0.0 and self.corruption_obs > 0.0 and self.corruption_act > 0.0:
                    self.wmse_coef = (0.1, 0.1)
                    self.correct_thershold = (6.0, 6.0)
                    self.correct_freq = 50
            if self.env.startswith("kitchen"):
                self.reward_coef = 0.1
                self.wmse_coef = (30.0, 30.0)
                self.embedding_dropout = 0.1
                self.correct_thershold = (5.0, 0.0)
                if self.corruption_obs > 0.0:
                    self.correct_thershold = None
                if self.corruption_act > 0.0:
                    self.correct_thershold = (5.0, 0.0)
                if self.corruption_rew > 0.0:
                    self.correct_thershold = (0.0, 6.0)
                if self.corruption_rew > 0.0 and self.corruption_obs > 0.0 and self.corruption_act > 0.0:
                    self.embedding_dropout = 0.2
                    self.correct_thershold = (6.0, 6.0)
                    self.correct_freq = 10
            if self.env.split("-")[0] in ["door", "pen", "hammer", "relocate"]:
                self.reward_coef = 1.0
                self.embedding_dropout = 0.1
                if self.corruption_obs > 0.0:
                    self.wmse_coef = (0.1, 0.0)
                    self.correct_thershold = None
                if self.corruption_act > 0.0:
                    self.wmse_coef = (10.0, 0.0)
                    self.correct_thershold = (6.0, 0.0)
                if self.corruption_rew > 0.0:
                    self.wmse_coef = (0.1, 0.1)
                    self.correct_thershold = (0.0, 6.0)
                if self.corruption_rew > 0.0 and self.corruption_obs > 0.0 and self.corruption_act > 0.0:
                    self.wmse_coef = (0.1, 0.1)
                    self.correct_thershold = (6.0, 6.0)
                    self.correct_freq = 10
            # auto set
            self.update_steps = int(self.num_epochs * self.num_updates_on_epoch)
            self.warmup_steps = int(0.1 * self.update_steps)
            self.decay_steps = int(0.1 * self.update_steps)
        # evaluation
        # if self.eval_only:
            # assert self.checkpoint_dir is not None, "Please provide checkpoint_dir for evaluation."
            #self.checkpoint_dir = os.path.join(self.logdir, self.group, self.env, self.checkpoint_dir)
            #with open(os.path.join(self.checkpoint_dir, "params.json"), "r") as f:
                #config = json.load(f)
            #unoverwritten_keys = ["eval_id", "test_time", "group", "checkpoint_dir", "eval_only", "eval_attack", "eval_attack_mode", "eval_attack_eps", "eval_corruption_rate"]
            #for key, value in config.items():
                #if key not in unoverwritten_keys:
                    #try:
                        #value = eval(value)
                    #except:
                        #pass
                    #self.__dict__[key] = value
                    # print(f"Set {key} to {value}")
        self.eval_attack_mode = self.corruption_mode # random, adversarial
        self.eval_attack_eps = 1
        self.eval_corruption_rate = 0.3
        if self.eval_attack_mode == "random" and self.corruption_tag == "rew":
            self.eval_attack_eps *= 30
        # 如果指定了 test_attack_mode，则使用指定的模式；否则跟随训练模式
        # if self.test_attack_mode:
        #     self.eval_attack_mode = self.test_attack_mode
        # else:
        #     self.eval_attack_mode = self.corruption_mode


def set_model(config: TrainConfig):
    model = dt_func.DecisionTransformer(
        state_dim=config.state_dim,
        action_dim=config.action_dim,
        embedding_dim=config.embedding_dim,
        seq_len=config.seq_len,
        episode_len=config.episode_len,
        num_layers=config.num_layers,
        predict_reward=True,
        num_heads=config.num_heads,
        attention_dropout=config.attention_dropout,
        residual_dropout=config.residual_dropout,
        embedding_dropout=config.embedding_dropout,
        mlp_embedding=config.mlp_embedding,
        mlp_head=config.mlp_head,
        mlp_reward=config.mlp_reward,
        use_udt=config.use_udt,
        embed_order=config.embed_order,
    ).to(config.device)
    return model


def correct_outliers(config, data_info, data_dist, correct=False):  # New
    mask = data_info.pop("mask")
    time_steps = data_info.pop("time_steps")
    traj_indexs = data_info.pop("traj_indexs")

    attack_mask = data_info.pop("attack_mask")
    attack_num = len(torch.where(attack_mask == 1)[0])

    correct_info, correct_dict = {}, {}
    for name, data, dist in zip(data_info.keys(), data_info.values(), data_dist):
        if dist is not None:
            predicted, target = data
            with torch.no_grad():
                diff = torch.square(predicted.detach() - target.detach()).sum(-1)
            diff = diff.cpu().numpy()
            if correct:
                z_scores = (diff - dist.mean) / np.sqrt(dist.var)
                outlier_indices = np.where(np.abs(z_scores) > dist.thershold)
                correct_traj_indexs = traj_indexs.index_select(0, torch.tensor(outlier_indices[0], device=config.device))
                correct_time_steps = time_steps[outlier_indices]
                correct_data = predicted[outlier_indices]
                correct_info[name] = {
                    "traj_indexs": correct_traj_indexs.tolist(),
                    "time_steps": correct_time_steps.tolist(),
                    "correct_data": correct_data.detach().cpu().numpy(),
                }

                outlier_num = torch.where(mask[outlier_indices] == 1)[0].shape[0]
                correct_num = torch.where(attack_mask[outlier_indices] == 1)[0].shape[0]
                correct_ratio = correct_num / (outlier_num + 1e-6) # recall
                attack_ratio = correct_num / (attack_num + 1e-6) # precision
                correct_dict.update({
                    f"{name}/mean": dist.mean, f"{name}/var": dist.var,
                    f"{name}/outlier_num": outlier_num, f"{name}/correct_num": correct_num,
                    f"{name}/correct_recall": correct_ratio, f"{name}/correct_precision": attack_ratio
                })
            diff = diff[np.where(mask.cpu().numpy() == 1)]
            dist.update(diff)
    return correct_info, correct_dict

def train(config: TrainConfig, logger: Logger):
    # Set seeds
    func.set_seed(config.seed)

    if config.use_wandb:
        func.wandb_init(config)

    env = gym.make(config.env)
    config.state_dim = env.observation_space.shape[0]
    config.action_dim = env.action_space.shape[0]
    config.max_action = float(env.action_space.high[0])
    config.action_range = [
            float(env.action_space.low.min()) + 1e-6,
            float(env.action_space.high.max()) - 1e-6,
    ]

    # data & dataloader setup
    dataset = dt_func.SequenceDataset(config, logger, env=env)
    # ===== 模型 preprocessing 统计量 =====
    config.norm_state_mean = dataset.state_mean
    config.norm_state_std = dataset.state_std

    # ===== Drift-Attack 固定物理尺度 =====
    clean_state_std, clean_act_std, clean_rew_std, _ = func.get_state_std(config)

    config.attack_state_std = clean_state_std
    config.attack_act_std = clean_act_std
    config.attack_rew_std = clean_rew_std
    logger.info(f"Dataset: {len(dataset.dataset)} trajectories")

    num_trajectories = len(dataset.dataset)
    logger.info(f"Num trajectories: {num_trajectories}")
    # logger.info(f"State mean: {dataset.state_mean}, std: {dataset.state_std}")
    env = func.wrap_env(
        env,
        state_mean=dataset.state_mean,
        state_std=dataset.state_std,
        reward_scale=config.reward_scale,
    )
    env.seed(config.seed)

    # model
    # model
    model = set_model(config)
    if config.use_gating:
        # if any(name in config.env for name in ["hopper-medium", "walker2d-medium"]):
        # model.skip_gating = True
        # else:
        model.skip_gating = False
    else:
        model.skip_gating = True  # 消融：全局关闭门控
    # logger.info(f"Network: \n{str(model)}")
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

    # optimizer
    optim = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=config.betas,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lambda steps: min((steps + 1) / config.warmup_steps, 1),
    )

    if config.eval_attack:
        if config.test_attack_mode == "nsaop":
            eval_attacker = None  # 由 eval_rollout 内部创建 NSAOP 攻击器
            print("eval_attack: NSAOP enabled during training eval")
        else:
            state_std, act_std, rew_std, rew_min = func.get_state_std(config)
            print(config.eval_attack_mode)
            eval_attacker = Evaluation_Attacker(
                config, config.env, config.corruption_agent, config.eval_attack_eps,
                config.state_dim, config.action_dim, state_std, act_std, rew_std, rew_min,
                config.eval_attack_mode,
                MODEL_PATH[config.corruption_agent],
            )
            eval_attacker.attack_mode = config.eval_attack_mode
            print("eval_attack: True (original attacker)")
    else:
        eval_attacker = None
        print("eval_attack: False")

    if config.debug_eval:
        print(eval_attacker.attack_mode)
        model.eval()
        # model.skip_gating = True  # 关闭门控
        eval_log = dt_func.eval_fn(config, env, model, eval_attacker)
        # model.skip_gating = False  # 恢复门控
        model.train()
        logger.record("epoch", 0)
        for k, v in eval_log.items():
            logger.record(k, v)
        logger.dump(0)

    # if config.use_wandb:
    #     wandb.log({"epoch": 0, **eval_log})
    # 初始化异常值校正所需的统计量
    data_dist = []
    if config.correct_thershold is not None:
        for thershold in config.correct_thershold:
            data_dist.append(RunningMeanStd(thershold=thershold) if thershold > 0.0 else None)

    total_updates = 0
    best_score_att = -np.inf
    best_score_raw = 0.0
    best_epoch = 0
    best_score_50_att = -np.inf
    best_score_50_raw = 0.0

    for epoch in trange(1, config.num_epochs + 1, desc="Training"):
        time_start = time.time()  # 添加这一行
        # log_lambda 默认 requires_grad=True，无需手动设置
        for step in trange(config.num_updates_on_epoch, desc="Epoch", leave=False):
            log_dict = {}
            # batch = next(trainloader_iter)
            batch = dataset.get_batch(config.batch_size, config.recalculate_return)
            states, actions, returns, rewards, time_steps, mask, attack_mask, traj_indexs = [b.to(config.device) for b
                                                                                             in batch]
            padding_mask = ~mask.to(torch.bool)

            predicted = model(
                states=states,
                actions=actions,
                returns_to_go=returns,
                time_steps=time_steps,
                padding_mask=padding_mask,
            )
            predicted_actions = predicted[0]
            predicted_rewards = predicted[1]  # 奖励预测，WMSE 和异常值校正需要
            # UDT 特有的嵌入参数
            udt_info = predicted[2]
            # 提前提取贝叶斯方差，用于不确定性加权
            act_logvar_for_loss = None
            ret_logvar_for_loss = None
            if config.use_udt and udt_info is not None:
                _, _, _, act_logvar, _, ret_logvar = udt_info
                act_logvar_for_loss = act_logvar
                ret_logvar_for_loss = ret_logvar

            def wmse_loss(pred, target, mask, coef, logvar_for_loss=None):
                with torch.no_grad():
                    diff = torch.square(pred.detach() - target.detach()).mean(-1, keepdim=True)
                    weight = torch.exp(-coef * diff)
                    if logvar_for_loss is not None and config.use_uncertainty_weighting:
                        var = logvar_for_loss.exp().mean(dim=-1, keepdim=True)
                        uncertainty_weight = torch.exp(-2.0 * var)
                        weight = weight * uncertainty_weight
                loss = F.mse_loss(pred, target.detach(), reduction="none")
                loss = (loss * weight) * mask.unsqueeze(-1)
                return loss.mean()

            loss_action = wmse_loss(predicted_actions, actions, mask, config.wmse_coef[0], act_logvar_for_loss)
            loss_reward = wmse_loss(predicted_rewards, rewards, mask, config.wmse_coef[1], ret_logvar_for_loss)
            # ---------- 总损失 ----------
            loss_total = loss_action + config.reward_coef * loss_reward
            optim.zero_grad()
            loss_total.backward()

            # 梯度裁剪
            if config.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad)
            optim.step()

            # 记录日志
            log_dict.update({
                "loss_action": loss_action.item(),
                "loss_reward": loss_reward.item(),
                "policy_loss": loss_total.item(),
                "learning_rate": scheduler.get_last_lr()[0],
                "lambda": torch.exp(model.log_lambda).item() if config.use_udt else 1.0,
            })
            scheduler.step()
            total_updates += 1

            # ========== 新增：异常值校正 ==========
            correct_dict = {}
            if config.correct_thershold is not None:
                # 每隔 correct_freq 步且在 correct_start 之后才执行
                correct = epoch > config.correct_start and step % config.correct_freq == 0
                data_info = {
                    "actions": [predicted_actions, actions],
                    "rewards": [predicted_rewards, rewards],
                    "mask": mask,
                    "attack_mask": attack_mask,
                    "traj_indexs": traj_indexs,
                    "time_steps": time_steps,
                }
                correct_info, correct_dict = correct_outliers(config, data_info, data_dist, correct=correct)
                if correct:
                    for name, info in correct_info.items():
                        dataset.correct(info["traj_indexs"], info["time_steps"], info["correct_data"], name)
                    if config.correct_thershold is not None and config.correct_thershold[1] > 0.0:
                        config.recalculate_return = True
            # ====================================
        time_end = time.time()
        epoch_time = time_end - time_start

        # validation in the env for the actual online performance
        if epoch % config.eval_every == 0 and epoch > (config.num_epochs - config.eval_final):
            model.eval()
            # model.skip_gating = True      # 关闭门控
            eval_log = score_history.training_eval(
                config, logger, epoch, dt_func.eval_fn, env, model, eval_attacker,
            )
            # model.skip_gating = False
            model.train()
            logger.record("epoch", epoch)
            logger.record("epoch_time", epoch_time)
            for k, v in eval_log.items():
                logger.record(k, v)
            for k, v in log_dict.items():
                logger.record(f"update/{k}", v)
            logger.record("update/gradient_step", total_updates)
            logger.dump(epoch)
            if config.save_model:
                torch.save(
                    model.state_dict(),
                    os.path.join(logger.get_dir(), f"policy_{epoch}.pth"),
                )

            if config.use_wandb:
                update_log = {f"update/{k}": v for k, v in log_dict.items()}
                wandb.log({"epoch": epoch, **update_log})
                wandb.log({"epoch": epoch, **eval_log})

            score_att = max(eval_log[f"eval/{config.target_returns[0]}_normalized_score_mean_att"],
                            eval_log[f"eval/{config.target_returns[1]}_normalized_score_mean_att"])
            score_raw = max(eval_log[f"eval/{config.target_returns[0]}_normalized_score_mean_raw"],
                            eval_log[f"eval/{config.target_returns[1]}_normalized_score_mean_raw"])
            with open(os.path.join(logger.get_dir(), "eval_scores.txt"), "a") as f:
                f.write(f"att:{score_att:.4f}_raw:{score_raw:.4f}_epoch{epoch}\n")
            if score_att > best_score_att:
                best_score_att = score_att
                best_score_raw = score_raw
                best_epoch = epoch
                with open(os.path.join(logger.get_dir(), "best_score.txt"), "w") as f:
                    f.write(f"{best_score_att:.4f}_{best_score_raw:.4f}_{best_epoch}")
                if config.save_model:
                    torch.save(
                        model.state_dict(),
                        os.path.join(logger.get_dir(), f"best_policy.pth"),
                    )
            if epoch > config.num_epochs - 50:
                if score_att > best_score_50_att:
                    best_score_50_att = score_att
                    best_score_50_raw = score_raw
                    with open(os.path.join(logger.get_dir(), "best_score_50.txt"), "w") as f:
                        f.write(f"{best_score_50_att:.4f}_{best_score_50_raw:.4f}_{epoch}")
                    if config.save_model:
                        torch.save(
                            model.state_dict(),
                            os.path.join(logger.get_dir(), f"best_policy_50.pth"),
                        )
            if epoch == config.num_epochs:
                with open(os.path.join(logger.get_dir(), "final_score.txt"), "w") as f:
                    f.write(f"att:{score_att:.4f}_raw:{score_raw:.4f}_{epoch}")
                if config.save_model:
                    torch.save(
                        model.state_dict(),
                        os.path.join(logger.get_dir(), f"final_policy.pth"),
                    )


def test(config: TrainConfig, logger: Logger):
    # Set seeds
    func.set_seed(config.seed)

    env = gym.make(config.env)
    config.state_dim = env.observation_space.shape[0]
    config.action_dim = env.action_space.shape[0]
    config.max_action = float(env.action_space.high[0])
    config.action_range = [
            float(env.action_space.low.min()) + 1e-6,
            float(env.action_space.high.max()) - 1e-6,
    ]

    # data & dataloader setup
    dataset = dt_func.SequenceDataset(config, logger, env=env)
    # ===== 模型 preprocessing 统计量 =====
    config.norm_state_mean = dataset.state_mean
    config.norm_state_std = dataset.state_std

    # ===== Drift-Attack 固定物理尺度 =====
    clean_state_std, clean_act_std, clean_rew_std, _ = func.get_state_std(config)

    config.attack_state_std = clean_state_std
    config.attack_act_std = clean_act_std
    config.attack_rew_std = clean_rew_std
    logger.info(f"Dataset: {len(dataset.dataset)} trajectories")
    # logger.info(f"State mean: {dataset.state_mean}, std: {dataset.state_std}")

    env = func.wrap_env(
        env,
        state_mean=dataset.state_mean,
        state_std=dataset.state_std,
        reward_scale=config.reward_scale,
    )
    env.seed(config.seed)

    if config.eval_attack:
        if config.test_attack_mode == "nsaop":
            eval_attacker = None
            print("eval_attack: NSAOP (原有攻击器已禁用)")
        else:
            state_std, act_std, rew_std, rew_min = func.get_state_std(config)
            print(config.eval_attack_mode)
            eval_attacker = Evaluation_Attacker(
                config, config.env, config.corruption_agent, config.eval_attack_eps,
                config.state_dim, config.action_dim, state_std, act_std, rew_std, rew_min,
                config.eval_attack_mode,
                MODEL_PATH[config.corruption_agent],
            )
            eval_attacker.attack_mode = config.eval_attack_mode
            print("eval_attack: True")
    else:
        eval_attacker = None
        print("eval_attack: False")

    if config.eval_epoch is not None:
        model = set_model(config)
        model.skip_gating = not config.use_gating
        return fixed_eval.evaluate(
            config, env, model, eval_attacker, dt_func.eval_fn, env_reward_scale=config.reward_scale,
        )

    all_files = os.listdir(config.checkpoint_dir)
    model_epoches = [
        f for f in all_files
        if f.startswith("policy") and f.endswith(".pth")
    ]
    model_epoches.sort(key=lambda x: int(x.split(".")[0].split("_")[1]))

    best_score_att = -np.inf
    best_score_raw_at_best = 0.0
    best_score_50_att = -np.inf
    best_epoch = 0
    for i, model_epoch in enumerate(model_epoches):
        epoch = int(model_epoch.split(".")[0].split("_")[1])
        print(f"eval epoch: {epoch}")

        # model
        model = set_model(config)
        model.load_state_dict(torch.load(os.path.join(config.checkpoint_dir, model_epoch)), strict=False)
        model.eval()
        if config.use_gating:
            # if any(name in config.env for name in ["hopper-medium", "walker2d-medium"]):
            #     model.skip_gating = True
            # else:
            model.skip_gating = False
        else:
            model.skip_gating = True  # 消融：全局关闭门控
        # logger.info(f"Network: \n{str(model)}")
        # logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

        eval_log = dt_func.eval_fn(config, env, model, eval_attacker)
        for k, v in eval_log.items():
            logger.record(k, v)
        logger.dump(0)

        score_att = max(eval_log[f"eval/{config.target_returns[0]}_normalized_score_mean_att"],
                        eval_log[f"eval/{config.target_returns[1]}_normalized_score_mean_att"])
        score_raw = max(eval_log[f"eval/{config.target_returns[0]}_normalized_score_mean_raw"],
                        eval_log[f"eval/{config.target_returns[1]}_normalized_score_mean_raw"])
        if i == 0:
            with open(os.path.join(logger.get_dir(), "eval_scores.txt"), "w") as f:
                f.write(f"att:{score_att:.4f}_raw:{score_raw:.4f}_epoch{epoch}\n")
        if i > 0:
            with open(os.path.join(logger.get_dir(), "eval_scores.txt"), "a") as f:
                f.write(f"att:{score_att:.4f}_raw:{score_raw:.4f}_epoch{epoch}\n")
        if score_att > best_score_att:
            best_score_att = score_att
            best_score_raw_at_best = score_raw
            best_epoch = epoch
            with open(os.path.join(logger.get_dir(), "best_score.txt"), "w") as f:
                f.write(f"{best_score_att:.4f}_{best_score_raw_at_best:.4f}_{best_epoch}")
        if epoch > config.num_epochs - 50:
            if score_att > best_score_50_att:
                best_score_50_att = score_att
                with open(os.path.join(logger.get_dir(), "best_score_50.txt"), "w") as f:
                    f.write(f"{best_score_50_att:.4f}_{epoch}")
        if epoch == config.num_epochs:
            with open(os.path.join(logger.get_dir(), "final_score.txt"), "w") as f:
                f.write(f"att:{score_att:.4f}_raw:{score_raw:.4f}_{epoch}")

@pyrallis.wrap()
def main(config: TrainConfig):
    if fixed_eval.requested(config):
        return fixed_eval.run(config, test)
    logger = init_logger(config)
    # train(config, logger)
    try:
        if config.eval_only:
            test(config, logger)
        else:
            train(config, logger)
    except Exception:
        error_info = traceback.format_exc()
        logger.error(f"\n{error_info}")
        raise


if __name__ == "__main__":
    main()