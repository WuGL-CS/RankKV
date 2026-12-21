"""Offline checks for paired summarization job definitions."""

import subprocess
import sys

import pytest

from matrix_common import COUNTS, HOSTS, ROOT, TASKS, read, save
from prepare_paired import METHODS, prepare


@pytest.mark.parametrize("size", COUNTS)
def test_paired_design(tmp_path, size):
    outputs = set()
    for host in HOSTS:
        paths = prepare("llama8b", host, size, METHODS, tmp_path)
        jobs = [read(path) for path in paths]
        assert len(jobs) == 15
        for arm in METHODS:
            group = [job for job in jobs if job["arm"] == arm]
            assert [job["dataset"] for job in group] == list(TASKS)
            assert sum(job["n"] for job in group) == size
            assert [job["max_length"] for job in group] == [16384, 15360, 16384]
            assert [job["max_new_tokens"] for job in group] == [256, 1024, 512]
            if arm == "fixed_lambda":
                assert [job["lambda"] for job in group] == [0.1, 0.1, 0.3]
        outputs.update(job["output"] for job in jobs)
    # Three shared Full KV outputs and four methods per host and task.
    assert len(outputs) == 3 + 4 * 4 * 3
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("model,layers,chunk,dtype,gpu", [
    ("llama8b", 32, 1024, "float16", "0"),
    ("qwen25_14b", 48, 1024, "float16", "0"),
    ("qwen3_32b", 64, 256, "bfloat16", "0,1"),
])
def test_runner_accepts_jobs(tmp_path, model, layers, chunk, dtype, gpu):
    paths = prepare(model, "ada", 300, ["g4"], tmp_path)
    assert len(paths) == 3
    for path in paths:
        job = read(path)
        assert (job["num_layers"], job["chunk"], job["dtype"]) == (layers, chunk, dtype)
        assert job["gpu_count"] == len(gpu.split(","))
        subprocess.run([sys.executable, "reproduction/run_matrix_arm.py", "--check-only",
                        "--gpu", gpu, "--job", str(path)], cwd=ROOT, check=True)


def test_distinct_arms_and_no_overwrite(tmp_path):
    for invalid in (["value"], ["host", "host"]):
        with pytest.raises(ValueError):
            prepare("llama8b", "snap", 150, invalid, tmp_path)
    path = prepare("llama8b", "snap", 150, ["full"], tmp_path)[0]
    save(path, {"model_path": "different-checkpoint"})
    with pytest.raises(FileExistsError):
        prepare("llama8b", "h2o", 150, ["full"], tmp_path)
    assert read(path) == {"model_path": "different-checkpoint"}
