"""Package setup for cla-credit-pipeline."""
from setuptools import find_packages, setup

setup(
    name="cla-credit-pipeline",
    version="0.1.0",
    description=(
        "Three-stage consumer credit decision pipeline: "
        "approval prediction, credit limit tier assignment, profitability estimation."
    ),
    author="",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "joblib>=1.3.0",
        "pyyaml>=6.0.0",
        "flask>=3.0.0",
        "imbalanced-learn>=0.11.0",
        "scipy>=1.11.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "pylint>=3.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "cla-stage1=pipelines.run_stage1:main",
            "cla-stage2=pipelines.run_stage2:main",
            "cla-stage3=pipelines.run_stage3:main",
            "cla-train=pipelines.run_all:main",
        ],
    },
)
