# Shelf gear retrieval with a UR5: all-RL vs cuRobo + RL hybrid

A UR5 with a Robotiq 2F-85 gripper takes a gear (large, medium or small) out of a shelf, carries it and inserts it onto an axle
(Isaac Lab, 256 parallel envs). Two ways of doing it are compared:

- **all-RL**: grasp/carry RL → Reorient RL (move and turn the gear upright) → insertion RL
- **cuRobo + RL hybrid**: grasp/carry RL → move and upright with the cuRobo motion planner → insertion RL

## Videos: same start scene, both methods succeed (left all-RL, right hybrid)

**Medium gear**: all-RL is faster but much rougher; the hybrid moves smoothly and drops the gear far less often.

![medium gear, all-RL vs hybrid](docs/media/medium_allrl_vs_hybrid.gif)

<details>
<summary>Large and small gear</summary>

**Large gear**

![large gear, all-RL vs hybrid](docs/media/large_allrl_vs_hybrid.gif)

**Small gear**

![small gear, all-RL vs hybrid](docs/media/small_allrl_vs_hybrid.gif)

</details>

The on-screen labels are in Korean (전체 RL = all-RL, 삽입 = insertion, 성공 = success). Full-quality mp4 files, with and without
labels, are in [`final_videos/final_1207/`](final_videos/final_1207/README.md).

## Results (success rate, 5 seeds × 256 envs)

| gear | all-RL | cuRobo + RL hybrid |
|---|---|---|
| large | 53.9 % | 57.3 % |
| medium | 44.6 % | **64.8 %** |
| small | 53.4 % | 53.4 % |

- The hybrid helps most where carrying is the bottleneck (medium): fewer drops and arm jerk in the move/upright segment tens of times
  lower.
- For small, the bottleneck is how straight the gear is held; grasping it upright and refitting the next stage raised both methods.
- Reports: [`experiments/2026-12-09_final_comparison.md`](experiments/2026-12-09_final_comparison.md) and the later dated reports in
  [`experiments/`](experiments/) (2026-12-11 small refits, 2026-12-14 hybrid hand-off fix for medium).

## Project setup (Isaac Lab extension template)

### Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
  We recommend using the conda or uv installation as it simplifies calling Python scripts from the terminal.

- Clone or copy this project/repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):

- Using a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    # use 'PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python -m pip install -e source/shelf_retrieval

- Verify that the extension is correctly installed by:

    - Listing the available tasks:

        Note: It the task name changes, it may be necessary to update the search pattern `"Template-"`
        (in the `scripts/list_envs.py` file) so that it can be listed.

        ```bash
        # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
        python scripts/list_envs.py
        ```

    - Running a task:

        ```bash
        # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
        python scripts/<RL_LIBRARY>/train.py --task=<TASK_NAME>
        ```

    - Running a task with dummy agents:

        These include dummy agents that output zero or random agents. They are useful to ensure that the environments are configured correctly.

        - Zero-action agent

            ```bash
            # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
            python scripts/zero_agent.py --task=<TASK_NAME>
            ```
        - Random-action agent

            ```bash
            # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
            python scripts/random_agent.py --task=<TASK_NAME>
            ```

### Set up IDE (Optional)

To setup the IDE, please follow these instructions:

- Run VSCode Tasks, by pressing `Ctrl+Shift+P`, selecting `Tasks: Run Task` and running the `setup_python_env` in the drop down menu.
  When running this task, you will be prompted to add the absolute path to your Isaac Sim installation.

If everything executes correctly, it should create a file .python.env in the `.vscode` directory.
The file contains the python paths to all the extensions provided by Isaac Sim and Omniverse.
This helps in indexing all the python modules for intelligent suggestions while writing code.

### Setup as Omniverse Extension (Optional)

We provide an example UI extension that will load upon enabling your extension defined in `source/shelf_retrieval/shelf_retrieval/ui_extension_example.py`.

To enable your extension, follow these steps:

1. **Add the search path of this project/repository** to the extension manager:
    - Navigate to the extension manager using `Window` -> `Extensions`.
    - Click on the **Hamburger Icon**, then go to `Settings`.
    - In the `Extension Search Paths`, enter the absolute path to the `source` directory of this project/repository.
    - If not already present, in the `Extension Search Paths`, enter the path that leads to Isaac Lab's extension directory directory (`IsaacLab/source`)
    - Click on the **Hamburger Icon**, then click `Refresh`.

2. **Search and enable your extension**:
    - Find your extension under the `Third Party` category.
    - Toggle it to enable your extension.

### Code formatting

We have a pre-commit template to automatically format your code.
To install pre-commit:

```bash
pip install pre-commit
```

Then you can run pre-commit with:

```bash
pre-commit run --all-files
```

### Troubleshooting

### Pylance Missing Indexing of Extensions

In some VsCode versions, the indexing of part of the extensions is missing.
In this case, add the path to your extension in `.vscode/settings.json` under the key `"python.analysis.extraPaths"`.

```json
{
    "python.analysis.extraPaths": [
        "<path-to-ext-repo>/source/shelf_retrieval"
    ]
}
```

### Pylance Crash

If you encounter a crash in `pylance`, it is probable that too many files are indexed and you run out of memory.
A possible solution is to exclude some of omniverse packages that are not used in your project.
To do so, modify `.vscode/settings.json` and comment out packages under the key `"python.analysis.extraPaths"`
Some examples of packages that can likely be excluded are:

```json
"<path-to-isaac-sim>/extscache/omni.anim.*"         // Animation packages
"<path-to-isaac-sim>/extscache/omni.kit.*"          // Kit UI tools
"<path-to-isaac-sim>/extscache/omni.graph.*"        // Graph UI tools
"<path-to-isaac-sim>/extscache/omni.services.*"     // Services tools
...
```