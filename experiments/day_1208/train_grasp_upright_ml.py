"""12-07 (user: upright grasp for medium / large): registers the two Upright carry ids (config/ur5/grasp_upright_ml_env_cfg.py) and
runs scripts/rsl_rl/train.py unchanged with the same command line. The package's registrations are not touched."""
import os, sys, runpy
import gymnasium as gym
M = "shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5.grasp_upright_ml_env_cfg"
for i, c in (("Isaac-ShelfRetrieval-Place-CarryFix-Medium-Upright-V0", "UR5ShelfRetrievalPlaceCarryFixMediumUprightEnvCfg"),
             ("Isaac-ShelfRetrieval-Place-CarryFix3-Large-Upright-V0", "UR5ShelfRetrievalPlaceCarryFix3LargeUprightEnvCfg")):
    gym.register(id=i, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{M}:{c}",
                         "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg"})
T = os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl/train.py")
sys.path.insert(0, os.path.dirname(T)); sys.argv[0] = T
runpy.run_path(T, run_name="__main__")
