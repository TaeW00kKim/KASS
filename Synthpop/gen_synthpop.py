import os
import shutil
import subprocess
from pathlib import Path

def run_synthpop(conda_env="r_synthpop", check=True):

    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if conda is None:
        raise FileNotFoundError(
            "Could not find `conda` executable. Make sure conda is on PATH or set CONDA_EXE."
        )

    script = Path(__file__).resolve().with_suffix(".R")
    if not script.exists():
        raise FileNotFoundError(f"R script not found: {script}")

    repo_dir = script.parent.parent

    cmd = [conda, "run", "--no-capture-output", "-n", conda_env, "Rscript", str(script)]
    print("RUN:", " ".join(cmd))
    print("CWD:", str(repo_dir))

    p = subprocess.run(cmd, cwd=str(repo_dir), text=True)
    if check:
        p.check_returncode()
    return p