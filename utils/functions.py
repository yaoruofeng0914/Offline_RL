import os, sys

from tqdm import trange
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from utils import score_history
from typing import Any, Dict, Union, Tuple, Optional
import gym
import uuid
import wandb
import random
import numpy as np
import torch
import torch.nn as nn
from utils.attack import Evaluation_Attacker, MODEL_PATH
from utils.dt_functions import NSAOPObsAttacker, NSAOPActAttacker, NSAOPRewAttacker


def extend_and_repeat(tensor: torch.Tensor, dim: int, repeat: int) -> torch.Tensor:
    return tensor.unsqueeze(dim).repeat_interleave(repeat, dim=dim)


def init_module_weights(module: torch.nn.Module, orthogonal_init: bool = False):
    if isinstance(module, nn.Linear):
        if orthogonal_init:
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            nn.init.constant_(module.bias, 0.0)
        else:
            nn.init.xavier_uniform_(module.weight, gain=1e-2)


def asymmetric_l2_loss(u: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.abs(tau - (u < 0).float()) * u**2


def asymmetric_l1_loss(u: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.abs(tau - (u < 0).float()) * torch.abs(u)


def l2_loss(u: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return u**2


def l1_loss(u: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return torch.abs(u)


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_((1 - tau) * target_param.data + tau * source_param.data)


def compute_mean_std(states: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    mean = states.mean(0)
    std = states.std(0) + eps
    return mean, std


def normalize_states(states: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return (states - mean) / std


def wrap_env(
    env: gym.Env,
    state_mean: Union[np.ndarray, float] = 0.0,
    state_std: Union[np.ndarray, float] = 1.0,
    reward_scale: float = 1.0,
) -> gym.Env:
    # PEP 8: E731 do not assign a lambda expression, use a def
    def normalize_state(state):
        return (
            state - state_mean
        ) / state_std  # epsilon should be already added in std.

    def scale_reward(reward):
        # Please be careful, here reward is multiplied by scale!
        return reward_scale * reward

    env = gym.wrappers.TransformObservation(env, normalize_state)
    if reward_scale != 1.0:
        env = gym.wrappers.TransformReward(env, scale_reward)
    return env


def set_seed(seed: int, env: Optional[gym.Env] = None):
    if env is not None:
        env.seed(seed)
        env.action_space.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    # torch.use_deterministic_algorithms(deterministic_torch)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # some cudnn methods can be random even after fixing the seed unless you tell it to be deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_eval_attacker(config, env, rew_min):
    """Build the pointwise attacker only when evaluation needs it."""
    if not config.eval_attack or config.test_attack_mode == "nsaop":
        return None
    return Evaluation_Attacker(
        config, config.env, config.corruption_agent, config.eval_attack_eps,
        env.observation_space.shape[0], env.action_space.shape[0],
        config.attack_state_std, config.attack_act_std, config.attack_rew_std,
        rew_min, config.eval_attack_mode, MODEL_PATH[config.corruption_agent],
    )


def make_nsaop_attacker(config, env):
    """New drift state per episode, using the policy's observation normalization."""
    if not config.eval_attack:
        return None
    kwargs = dict(eps_coeff=config.nsaop_eps_coeff, device=config.device)
    if config.corruption_tag == "obs":
        return NSAOPObsAttacker(
            state_dim=env.observation_space.shape[0],
            attack_state_std=config.attack_state_std,
            norm_state_mean=config.norm_state_mean,
            norm_state_std=config.norm_state_std, **kwargs,
        )
    if config.corruption_tag == "act":
        return NSAOPActAttacker(
            action_dim=env.action_space.shape[0], action_std=config.attack_act_std,
            action_low=env.action_space.low, action_high=env.action_space.high, **kwargs,
        )
    if config.corruption_tag == "rew":
        return NSAOPRewAttacker(rew_std=config.attack_rew_std, reward_scale=1.0, **kwargs)
    raise ValueError(f"Unsupported drift component: {config.corruption_tag!r}")


@torch.no_grad()
def _actor_returns(env, actor, device, n_episodes, eval_attack_tag,
                   eval_attacker=None, eval_corruption_rate=0.0, drift_config=None):
    action_range = [
        float(env.action_space.low.min()) + 1e-6,
        float(env.action_space.high.max()) - 1e-6,
    ]
    actor.eval()
    raw_returns, attacked_returns = [], []
    drift = drift_config is not None
    for _ in trange(n_episodes):
        attacker = make_nsaop_attacker(drift_config, env) if drift else eval_attacker

        def should_attack(tag):
            # Drift has its own burst/recovery process. Only pointwise attacks
            # use an independent Bernoulli draw at each step.
            return (attacker is not None and eval_attack_tag == tag
                    and (drift or np.random.rand() < eval_corruption_rate))

        state, done = env.reset(), False
        if should_attack("obs"):
            state = attacker.attack_obs(state)
        raw_return, attacked_return = 0.0, 0.0
        while not done:
            action = actor.act(state, device)
            if should_attack("act"):
                action = attacker.attack_act(action)
            state, reward, done, _ = env.step(np.clip(action, *action_range))
            if should_attack("obs"):
                state = attacker.attack_obs(state)
            raw_return += reward
            attacked_return += attacker.attack_rew(reward) if should_attack("rew") else reward
        raw_returns.append(raw_return)
        attacked_returns.append(attacked_return)
    actor.train()
    return np.asarray(raw_returns), np.asarray(attacked_returns)


def eval_actor(
    env: gym.Env, actor: nn.Module, device: str, n_episodes: int, seed: int, eval_attacker: Evaluation_Attacker = None,
    eval_corruption_rate: float = 0.0, eval_attack_tag: str = "obs"
) -> np.ndarray:
    """Preserve the original raw-return array API."""
    env.seed(seed)
    raw, _ = _actor_returns(env, actor, device, n_episodes, eval_attack_tag,
                            eval_attacker, eval_corruption_rate)
    return raw


def _actor_metrics(config, env, raw, attacked):
    metrics = {}
    normalized = {}
    for suffix, returns in (("raw", raw), ("att", attacked)):
        scores = env.get_normalized_score(returns) * 100.0
        normalized[suffix] = scores
        metrics.update({
            f"eval/reward_mean_{suffix}": np.mean(returns),
            f"eval/reward_std_{suffix}": np.std(returns),
            f"eval/normalized_score_mean_{suffix}": np.mean(scores),
            f"eval/normalized_score_std_{suffix}": np.std(scores),
        })
    score_history.capture(config, None, raw, attacked, normalized["raw"], normalized["att"])
    # The original unsuffixed fields always tracked environment rewards.
    for key in ("reward_mean", "reward_std", "normalized_score_mean", "normalized_score_std"):
        metrics[f"eval/{key}"] = metrics[f"eval/{key}_raw"]
    return metrics


def eval_actor_nsaop(config, env, actor):
    """Shared by BC, RBC, CQL, RIQL and UWMSG. Keep the original drift RNG stream."""
    raw, attacked = _actor_returns(
        env, actor, config.device, config.eval_episodes, config.corruption_tag,
        drift_config=config if config.eval_attack else None,
    )
    return _actor_metrics(config, env, raw, attacked)


def eval(config, env, actor, eval_attacker=None):
    if not config.eval_attack:
        eval_attacker = None
    elif config.test_attack_mode == "nsaop":
        return eval_actor_nsaop(config, env, actor)

    env.seed(config.seed)
    raw, attacked = _actor_returns(
        env, actor, config.device, config.eval_episodes, config.corruption_tag,
        eval_attacker, config.eval_corruption_rate,
    )
    return _actor_metrics(config, env, raw, attacked)


def return_reward_range(dataset, max_episode_steps):
    returns, lengths = [], []
    ep_ret, ep_len = 0.0, 0
    for r, d in zip(dataset["rewards"], dataset["terminals"]):
        ep_ret += float(r)
        ep_len += 1
        if d or ep_len == max_episode_steps:
            returns.append(ep_ret)
            lengths.append(ep_len)
            ep_ret, ep_len = 0.0, 0
    lengths.append(ep_len)  # but still keep track of number of steps
    assert sum(lengths) == len(dataset["rewards"])
    return min(returns), max(returns)


def modify_reward_for_CQL(
    dataset: Dict,
    env_name: str,
    max_episode_steps: int = 1000,
    reward_scale: float = 1.0,
    reward_bias: float = 0.0,
):
    if any(s in env_name for s in ("halfcheetah", "hopper", "walker2d")):
        min_ret, max_ret = return_reward_range(dataset, max_episode_steps)
        dataset["rewards"] /= max_ret - min_ret
        dataset["rewards"] *= max_episode_steps
    dataset["rewards"] = dataset["rewards"] * reward_scale + reward_bias


def modify_reward(dataset, env_name, max_episode_steps=1000):
    if any(s in env_name for s in ("halfcheetah", "hopper", "walker2d")):
        min_ret, max_ret = return_reward_range(dataset, max_episode_steps)
        dataset["rewards"] /= max_ret - min_ret
        dataset["rewards"] *= max_episode_steps
    elif "antmaze" in env_name:
        dataset["rewards"] -= 1.0


def normalize_dataset(config, dataset):
    if config.normalize_reward:
        if config.alg_type == "CQL":
            modify_reward_for_CQL(
                dataset, config.env,
                reward_scale=config.reward_scale, reward_bias=config.reward_bias
                )
        else:
            modify_reward(dataset, config.env)

    if config.normalize:
        state_mean, state_std = compute_mean_std(
            np.concatenate(
                [dataset["observations"], dataset["next_observations"]], axis=0
            ),
            eps=1e-3,
        )
    else:
        state_mean, state_std = 0.0, 1.0

    dataset["observations"] = normalize_states(
        dataset["observations"], state_mean, state_std
    )
    if "next_observations" in dataset.keys():
        dataset["next_observations"] = normalize_states(
            dataset["next_observations"], state_mean, state_std
        )
    return dataset, state_mean, state_std


def asdict(config):
    dic = {}
    config_dict = config.__dict__
    for key, value in config_dict.items():
        if not key.startswith("__"):
            dic[key] = value
    return dic


def wandb_init(config) -> None:
    env_name = config.env.split('-')[1] if "kitchen" in config.env else config.env.split('-')[0]
    corruption_info = config.corruption_mode
    if config.corruption_mode != "none":
        if config.use_original:
            corruption_info += f"_only_original"
            corruption_info += f"_{1 - config.corruption_rate}"
        else:
            # if config.corruption_obs > 0:
            #     corruption_info += f"_obs_{config.corruption_obs}"
            # if config.corruption_act > 0:
            #     corruption_info += f"_act_{config.corruption_act}"
            # if config.corruption_rew > 0:
            #     corruption_info += f"_rew_{config.corruption_rew}"
            # if config.corruption_next_obs > 0:
            #     corruption_info += f"_next_obs_{config.corruption_next_obs}"
            corruption_info += f"_{config.corruption_tag}"
            # corruption_info += f"_{config.corruption_rate}"
    # name = f"{config.alg_type}-{corruption_info}-{config.seed}"
    name = f"{config.alg_type}-{env_name}-{corruption_info}-{config.seed}"
    # group = f"{config.group}-{config.env.split('-')[0]}-{corruption_info}"
    group = f"{config.group}-{env_name}-{corruption_info}"
    project = "CorruptionOffline"
    wandb_dir = os.path.expanduser(os.path.join(config.logdir, config.group))
    wandb.init(
        config=asdict(config),
        project=project,
        group=group,
        name=name,
        id=str(uuid.uuid4()),
        dir=wandb_dir,
        mode="disabled",
        save_code=True,
    )
    # wandb.run.save()


def load_clean_dataset(config):
    if config.sample_ratio < 1.0:
        dataset_path = os.path.join(config.dataset_path, "datasets", f"{config.env}_ratio_{config.sample_ratio}.pt")
        dataset = torch.load(dataset_path)
    else:
        h5path = (
            config.dataset_path
            if config.dataset_path is None
            else os.path.join(config.dataset_path, "original", f"{config.env}.hdf5")
        )
        dataset = gym.make(config.env).get_dataset(h5path=h5path)
    return dataset


def get_state_std(config):
    clean_dataset = load_clean_dataset(config)
    state_std = compute_mean_std(clean_dataset["observations"], eps=1e-3)[1]
    act_std = compute_mean_std(clean_dataset["actions"], eps=1e-3)[1]
    rew_std = compute_mean_std(clean_dataset["rewards"], eps=1e-3)[1]
    rew_min = clean_dataset["rewards"].min()
    return state_std, act_std, rew_std, rew_min



# if __name__ == '__main__':
#     # 1. 模拟一个 config 对象（可以使用简单的 dataclass 或 dict 转换）
#     class MockConfig:
#         def __init__(self):
#             self.sample_ratio = 1.0  # 设为 1.0 走 hdf5 分支，设为 0.1 走 .pt 分支
#             self.dataset_path = "/home/user/Offline_RL"# 替换成你本地实际的 D4RL 数据集路径
#             self.env = "kitchen-complete-v0"   # 替换成你测试用的环境名
#
#
#     test_config = MockConfig()
#
#     # 2. 在这里打个断点 (红点)
#     print(f"开始测试加载环境: {test_config.env}")
#
#     try:
#         # 3. 调用你要 debug 的函数
#         dataset = load_clean_dataset(test_config)
#
#         # 4. 检查输出结果
#         print("✅ 数据集加载成功！")
#         print(f"数据集包含的键值: {dataset.keys()}")
#         print(f"observations 形状: {dataset['observations'].shape}")
#     except Exception as e:
#         print(f"❌ 数据集加载失败: {e}")
