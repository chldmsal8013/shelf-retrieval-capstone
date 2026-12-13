"""12-06 (user queue to 12-07 13:00): registers Isaac-ShelfRetrieval-Place-InsertTiltComp-HybridLarge-V0 / -HybridMedium-V0
(config/ur5/tiltcomp_hybrid2_env_cfg.py) and -HybridSmall-V0 (config/ur5/tiltcomp_hybrid_env_cfg.py, as experiments/day_1206/train_tiltcomp_hybrid.py),
then runs scripts/rsl_rl/train.py unchanged with the same command line. The package's own registrations are not touched."""
import os, sys, runpy
import gymnasium as gym

M = "shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5"
for G, mod in (("HybridLarge", "tiltcomp_hybrid2_env_cfg"), ("HybridMedium", "tiltcomp_hybrid2_env_cfg"), ("HybridSmall", "tiltcomp_hybrid_env_cfg")):
    gym.register(id=f"Isaac-ShelfRetrieval-Place-InsertTiltComp-{G}-V0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{M}.{mod}:UR5ShelfRetrievalPlaceInsertTiltComp{G}EnvCfg",
                         "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg"})
T = os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl/train.py")
sys.path.insert(0, os.path.dirname(T))
sys.argv[0] = T
runpy.run_path(T, run_name="__main__")
