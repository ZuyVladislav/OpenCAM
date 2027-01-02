"""Setuptools build shim to include frontend/ as opencam._frontend inside the wheel without duplicating files in git."""

from setuptools import find_packages, setup

packages = find_packages(where=".", include=["opencam*"])
if "opencam._frontend" not in packages:
    packages.append("opencam._frontend")

setup(packages=packages)
