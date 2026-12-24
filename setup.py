from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[Pybind11Extension("lab.native", ["lab/book.cpp"], cxx_std=17)])
