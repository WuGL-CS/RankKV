from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.longbench import get_context_text, load_longbench_samples


def main():
    samples = load_longbench_samples(n=1)
    sample = samples[0]
    context = get_context_text(sample)
    print("keys:", list(sample.keys()))
    print("context_length:", len(context))
    print("context_preview:", context[:200].replace("\n", " "))


if __name__ == "__main__":
    main()
