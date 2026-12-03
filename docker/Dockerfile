# CUDA 12.0 + oneAPI 2023.2 + DPC++ (intel/llvm 2023-06-01) con backend CUDA.
ARG DPCPP_SHA=57187f6f14c1a9e9ed669bcfb2432f4ebfc90dbb

# --- Etapa 1: compilar solo el plugin CUDA (libpi_cuda.so) de DPC++ ----------
FROM nvidia/cuda:12.0.1-devel-ubuntu22.04 AS picuda
ARG DPCPP_SHA
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build build-essential python3 \
    && rm -rf /var/lib/apt/lists/*
RUN git init /llvm && cd /llvm \
    && git remote add origin https://github.com/intel/llvm.git \
    && git fetch --depth 1 origin ${DPCPP_SHA} && git checkout FETCH_HEAD
RUN cd /llvm && python3 buildbot/configure.py --cuda -o /llvm/build \
        --cmake-opt=-DCUDA_CUDA_LIBRARY=/usr/local/cuda/lib64/stubs/libcuda.so \
    && ninja -C /llvm/build pi_cuda \
    && mkdir -p /out && cp -av /llvm/build/lib/libpi_cuda.so* /out/

# --- Etapa 2: imagen final ----------------------------------------------------
FROM nvidia/cuda:12.0.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git cmake ninja-build build-essential \
        python3 python3-pip python3-venv numactl hwloc pkg-config libtinfo5 \
    && rm -rf /var/lib/apt/lists/*

# --- oneAPI 2023.2 (apt de Intel, versiones fijadas) -------------------------
RUN curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        | gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
        > /etc/apt/sources.list.d/oneAPI.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        intel-oneapi-compiler-dpcpp-cpp-2023.2.1 \
        intel-oneapi-mkl-devel-2023.2.0 \
        intel-oneapi-mpi-devel-2021.10.0 \
        intel-oneapi-libdpstd-devel-2022.2.0 \
        intel-oneapi-tbb-devel-2021.10.0 \
    && rm -rf /var/lib/apt/lists/*

# --- DPC++ open-source con soporte CUDA --------------------------------------
ARG DPCPP_TAG=sycl-nightly/20230601
RUN mkdir -p /opt/dpcpp \
    && curl -fsSL "https://github.com/intel/llvm/releases/download/${DPCPP_TAG}/dpcpp-compiler.tar.gz" \
        | tar xz -C /opt/dpcpp --strip-components=1
COPY --from=picuda /out/ /opt/dpcpp/lib/

# Dos entornos:
#   env-cpu.sh  -> icpx 2023.2.1 (SYCL sobre CPU vía OpenCL) + MPI/MKL/DPL
#   env-cuda.sh -> clang++ DPC++ con backend CUDA + MPI/MKL/DPL de oneAPI
RUN printf '%s\n' \
      'source /opt/intel/oneapi/setvars.sh --force > /dev/null' \
      'export CXX=icpx CC=icx' > /opt/env-cpu.sh \
 && printf '%s\n' \
      'source /opt/intel/oneapi/setvars.sh --force > /dev/null' \
      'export PATH=/opt/dpcpp/bin:$PATH' \
      'export LD_LIBRARY_PATH=/opt/dpcpp/lib:$LD_LIBRARY_PATH' \
      'export CXX=clang++ CC=clang' > /opt/env-cuda.sh

WORKDIR /work
CMD ["bash"]
