import gymnasium as gym

from .joint_pos_env_cfg import UR5ShelfRetrievalEnvCfg

gym.register(
    id="Isaac-ShelfRetrieval-Home-UR5-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


gym.register(
    id="Isaac-ShelfRetrieval-Pregrasp-UR5-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPregraspEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


for _name, _cls in [
    ("Home-V2", "UR5ShelfRetrievalHomeV2EnvCfg"),
    ("Pregrasp-V2", "UR5ShelfRetrievalPregraspV2EnvCfg"),
    ("Pregrasp-V2-Smooth", "UR5ShelfRetrievalPregraspV2SmoothEnvCfg"),
]:
    gym.register(
        id=f"Isaac-ShelfRetrieval-{_name}-UR5-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:{_cls}",
            "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        },
    )


gym.register(
    id="Isaac-ShelfRetrieval-Pregrasp-GearBase-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPregraspGearBaseEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        # precision fine-tune (std <= 0.5, entropy 0.001): train.py --agent rsl_rl_precision_cfg_entry_point
        "rsl_rl_precision_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerPrecisionCfg",
    },
)


gym.register(
    id="Isaac-ShelfRetrieval-Pregrasp-GearBase-Large-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPregraspGearBaseLargeEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_precision_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerPrecisionCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Pregrasp-GearBase-Centered-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPregraspGearBaseCenteredEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_precision_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerPrecisionCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Pregrasp-GearBase-Centered-MediumOnly-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPregraspGearBaseCenteredMediumOnlyEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_precision_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerPrecisionCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Pregrasp-GearBase-Centered-MediumOnly-LargeMatch-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPregraspGearBaseCenteredMediumOnlyLargeMatchEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_precision_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerPrecisionCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-LowStart-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceLowStartEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-LowStart-Large-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceLowStartLargeEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


gym.register(
    id="Isaac-ShelfRetrieval-Place-LowStart-3Axle-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceLowStart3AxleEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-LowStart-Large-3Axle-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceLowStartLarge3AxleEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceLowStartSmall3AxleEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-CarryTilt-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceCarryTiltEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-CarryFix-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceCarryFixEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-CarryFix-Large-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceCarryFixLargeEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Isaac-ShelfRetrieval-Place-CarryFix-Small-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:UR5ShelfRetrievalPlaceCarryFixSmallEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
