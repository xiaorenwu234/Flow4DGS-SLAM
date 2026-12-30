# NVOFA extension build (isomorphic to diff-gaussian-rasterization: torch
# CUDAExtension). Links the driver's libnvidia-opticalflow; headers from
# third_party/OpticalFlowSDK (NVIDIA/NVIDIAOpticalFlowSDK, MIT-0).
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SDK = os.path.abspath(os.path.join(HERE, "..", "..", "third_party", "OpticalFlowSDK"))

setup(
    name="nvofa_ext",
    ext_modules=[
        CUDAExtension(
            name="nvofa_ext",
            sources=["nvofa_ext.cu"],
            include_dirs=[SDK],
            libraries=["nvidia-opticalflow", "cuda"],
            library_dirs=["/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu"],
            extra_compile_args={"cxx": ["-O2"], "nvcc": ["-O2"]},
            # conda's old ld cannot parse system glibc .relr.dyn sections;
            # -B/usr/bin/ makes the compiler driver use the system ld.
            extra_link_args=["-B/usr/bin/"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)