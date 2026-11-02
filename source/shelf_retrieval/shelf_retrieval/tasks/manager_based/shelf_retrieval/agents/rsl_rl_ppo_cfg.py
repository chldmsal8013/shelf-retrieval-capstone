# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg



@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "shelf_retrieval_ur5"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg  # noqa: E402


@configclass
class CappedGaussianDistributionCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    """Gaussian output distribution with rsl_rl's std clamp (std_range) exposed."""

    std_range: tuple[float, float] = (1e-6, 1e6)


@configclass
class PPORunnerPrecisionCfg(PPORunnerCfg):
    """GearBase precision fine-tune: less exploration noise than PPORunnerCfg.

    The axle extraction needs the EE within ~1 cm of the axle and a near-vertical pull
    (experiments/2026-11-02_gearbase_gap_analysis.txt), while the policy explores with std 0.83 (x action scale 0.5,
    ~0.4 rad per arm joint; wrist_3 1.67). The std is clamped to <= 0.5 and the entropy bonus is cut 0.005 -> 0.001.
    The clamp acts on the loaded checkpoint's std too (rsl_rl clamps std_param when building the distribution).
    """

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.001
        self.actor = RslRlMLPModelCfg(
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=CappedGaussianDistributionCfg(init_std=1.0, std_type="scalar", std_range=(1e-6, 0.5)),
        )
