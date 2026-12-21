from setuptools import find_packages, setup

setup(
    name="rankkv",
    version="0.1.0",
    description="Attention-constrained reranking for KV cache eviction",
    packages=find_packages(include=("rankkv", "rankkv.*")),
    python_requires=">=3.10",
    install_requires=["numpy>=1.26,<3"],
)
