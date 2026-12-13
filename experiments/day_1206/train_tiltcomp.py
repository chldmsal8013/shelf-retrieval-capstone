"""12-03 (user item ②): registers Isaac-ShelfRetrieval-Place-InsertTiltComp-Large-V0 (config/ur5/tiltcomp_env_cfg.py) and runs
scripts/rsl_rl/train.py unchanged with the same command line. The package's own registrations (config/ur5/__init__.py) are not
touched."""
import os, sys, runpy
import gymnasium as gym

gym.register(
    id="Isaac-ShelfRetrieval-Place-InsertTiltComp-Large-V0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5.tiltcomp_env_cfg:UR5ShelfRetrievalPlaceInsertTiltCompLargeEnvCfg",
        "rsl_rl_cfg_entry_point": "shelf_retrieval.tasks.manager_based.shelf_retrieval.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
T = os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl/train.py")
sys.path.insert(0, os.path.dirname(T))
sys.argv[0] = T
runpy.run_path(T, run_name="__main__")
