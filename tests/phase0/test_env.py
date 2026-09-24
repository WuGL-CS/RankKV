from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "results" / "env_report.txt"


def test_imports():
    import accelerate
    import datasets
    import spacy
    import torch
    import transformers

    assert torch.cuda.is_available()
    assert hasattr(transformers, "__version__")
    assert hasattr(accelerate, "__version__")
    assert hasattr(datasets, "__version__")
    assert hasattr(spacy, "__version__")


def test_env_report_exists():
    assert REPORT_PATH.exists()
    content = REPORT_PATH.read_text(encoding="utf-8")
    assert "ALL IMPORTS OK" in content
