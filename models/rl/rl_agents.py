"""
Reinforcement Learning Agents: PPO and DQN via stable-baselines3.
Train, save and run RL trading policies.
"""

import os
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Callable
from loguru import logger

from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, StopTrainingOnNoModelImprovement, BaseCallback
)
from stable_baselines3.common.monitor import Monitor

from models.rl.trading_env import TradingEnv


class SharpeCallback(BaseCallback):
    """Custom callback that logs Sharpe ratio during training."""

    def __init__(self, eval_env: TradingEnv, eval_freq: int = 10_000, verbose: int = 0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.sharpe_history = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            obs, _ = self.eval_env.reset()
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = self.eval_env.step(int(action))
                done = terminated or truncated
            perf = self.eval_env.get_performance()
            self.sharpe_history.append(perf["sharpe_ratio"])
            logger.info(f"[RL Eval] Sharpe={perf['sharpe_ratio']:.3f} | "
                        f"Return={perf['total_return']:.2%} | "
                        f"MaxDD={perf['max_drawdown']:.2%}")
        return True


def train_ppo_agent(
    env: TradingEnv,
    total_timesteps: int = 500_000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    save_path: Optional[str] = None,
    eval_env: Optional[TradingEnv] = None,
) -> PPO:
    """Train a PPO agent on the TradingEnv.

    PPO uses clipped surrogate objective for stable policy updates.
    Well-suited to continuous action spaces and portfolio management.

    Args:
        env: Training environment.
        total_timesteps: Total environment interactions for training.
        learning_rate: Adam learning rate.
        n_steps: Steps per rollout collection per update.
        batch_size: SGD minibatch size.
        n_epochs: Update epochs per rollout.
        gamma: Discount factor.
        gae_lambda: GAE advantage smoothing.
        clip_range: PPO clip range ε.
        ent_coef: Entropy bonus coefficient.
        save_path: Where to save the best model.
        eval_env: Separate environment for evaluation callbacks.

    Returns:
        Trained stable_baselines3.PPO model.
    """
    vec_env = DummyVecEnv([lambda: Monitor(env)])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    policy_kwargs = dict(
        net_arch=[dict(pi=[256, 256, 128], vf=[256, 256, 128])]
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        policy_kwargs=policy_kwargs,
        verbose=0,
        tensorboard_log="logs/rl_ppo/",
    )

    callbacks = []
    if eval_env is not None:
        sharpe_cb = SharpeCallback(eval_env, eval_freq=20_000)
        callbacks.append(sharpe_cb)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        eval_cb = EvalCallback(
            DummyVecEnv([lambda: Monitor(eval_env or env)]),
            best_model_save_path=str(Path(save_path).parent),
            log_path="logs/rl_ppo/",
            eval_freq=20_000,
            n_eval_episodes=3,
            deterministic=True,
            verbose=0,
        )
        callbacks.append(eval_cb)

    logger.info(f"Training PPO for {total_timesteps:,} timesteps …")
    model.learn(total_timesteps=total_timesteps, callback=callbacks or None, progress_bar=False)

    if save_path:
        model.save(save_path)
        vec_env.save(save_path + "_vecnorm.pkl")
        logger.info(f"PPO model saved → {save_path}")

    return model


def train_dqn_agent(
    env: TradingEnv,
    total_timesteps: int = 300_000,
    learning_rate: float = 1e-4,
    buffer_size: int = 100_000,
    learning_starts: int = 10_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    target_update_interval: int = 1000,
    exploration_fraction: float = 0.2,
    exploration_final_eps: float = 0.05,
    save_path: Optional[str] = None,
) -> DQN:
    """Train a Double DQN agent.

    Args:
        env: TradingEnv instance.
        total_timesteps: Total training steps.
        learning_rate: Adam LR.
        buffer_size: Replay buffer capacity.
        learning_starts: Steps before first gradient update.
        batch_size: Replay batch size.
        gamma: Discount factor.
        target_update_interval: Steps between target network updates.
        exploration_fraction: Fraction of training for ε-decay.
        exploration_final_eps: Minimum exploration probability.
        save_path: Save location.

    Returns:
        Trained DQN model.
    """
    vec_env = DummyVecEnv([lambda: Monitor(env)])

    policy_kwargs = dict(net_arch=[256, 256, 128])

    model = DQN(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        gamma=gamma,
        target_update_interval=target_update_interval,
        exploration_fraction=exploration_fraction,
        exploration_final_eps=exploration_final_eps,
        policy_kwargs=policy_kwargs,
        verbose=0,
        optimize_memory_usage=True,
    )

    logger.info(f"Training DQN for {total_timesteps:,} timesteps …")
    model.learn(total_timesteps=total_timesteps, progress_bar=False)

    if save_path:
        model.save(save_path)
        logger.info(f"DQN model saved → {save_path}")
    return model


def load_rl_agent(model_path: str, algo: str = "PPO",
                  env: Optional[TradingEnv] = None) -> object:
    """Load a saved RL agent.

    Args:
        model_path: Path to the saved model zip.
        algo: 'PPO' | 'DQN' | 'A2C'.
        env: Optional environment to set on the loaded model.

    Returns:
        Loaded stable-baselines3 model.
    """
    algo_map = {"PPO": PPO, "DQN": DQN, "A2C": A2C}
    cls = algo_map.get(algo.upper(), PPO)
    model = cls.load(model_path, env=env)
    logger.info(f"{algo} agent loaded ← {model_path}")
    return model


def run_rl_policy(model, env: TradingEnv,
                  deterministic: bool = True) -> Dict:
    """Run a trained RL policy on an environment and return performance.

    Args:
        model: Trained stable-baselines3 model.
        env: TradingEnv instance for evaluation.
        deterministic: Use deterministic policy (no exploration).

    Returns:
        dict: Performance metrics from env.get_performance().
    """
    obs, _ = env.reset()
    done = False
    actions_taken = []

    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        actions_taken.append(int(action))

    perf = env.get_performance()
    perf["actions"] = actions_taken
    action_counts = {
        "hold": actions_taken.count(0),
        "buy": actions_taken.count(1),
        "sell": actions_taken.count(2),
    }
    perf["action_counts"] = action_counts
    logger.info(f"RL Policy run complete: {perf}")
    return perf
