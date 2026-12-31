"""Editable package setup for MoEAD (built on NAVSIM v1.1 + DiffusionDrive)."""
from pathlib import Path
import setuptools

ROOT = Path(__file__).resolve().parent

setuptools.setup(
    name="moead",
    version="1.0.0",
    description="MoEAD: Heterogeneous Behavior Mixture-of-Experts for End-to-End Diffusion Driving",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    packages=setuptools.find_packages(include=["moead", "moead.*", "navsim", "navsim.*"]),
    include_package_data=True,
    license="MIT",
)
