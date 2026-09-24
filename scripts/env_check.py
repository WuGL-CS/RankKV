from pathlib import Path
import subprocess

import torch
import transformers
import accelerate
import datasets
import spacy

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "env_report.txt"


def _run(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gpu_info = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    cuda_version = _run(["nvidia-smi"])

    lines = [
        f"GPU: {gpu_info}",
        f"CUDA available: {torch.cuda.is_available()}",
        f"torch: {torch.__version__}",
        f"transformers: {transformers.__version__}",
        f"accelerate: {accelerate.__version__}",
        f"datasets: {datasets.__version__}",
        f"spacy: {spacy.__version__}",
        f"nvidia-smi:\n{cuda_version}",
        "ALL IMPORTS OK",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(REPORT_PATH)
    print("ALL IMPORTS OK")


if __name__ == "__main__":
    main()
