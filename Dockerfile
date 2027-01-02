FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# System dependencies:
# - C++ toolchain + Eigen (builds nanobind extensions and supports ssdem_box.py --backend cpu)
# - GLVND + Mesa EGL/OpenGL (NVIDIA EGL when GPU is passed through, llvmpipe fallback on CPU)
# - X11/OpenCV/GLFW runtime libs, FFmpeg, curl
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        pkg-config \
        libeigen3-dev \
        libgomp1 \
        libegl1 \
        libgl1 \
        libgles2 \
        libglvnd0 \
        libglx0 \
        libopengl0 \
        libgbm1 \
        libegl-mesa0 \
        libgl1-mesa-dri \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libx11-6 \
        libxi6 \
        libxrandr2 \
        libxinerama1 \
        libxcursor1 \
        ffmpeg \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install all Python dependencies (including native, gpu, aero, gui) first for layer caching
COPY pyproject.toml README.md ./
RUN mkdir -p src && touch src/__init__.py \
    && pip install --upgrade pip setuptools wheel \
    && pip install -e ".[native,gpu,aero,gui]"

# Copy repository and finalize editable install without re-resolving dependencies
COPY . .
RUN pip install --no-deps --no-build-isolation -e .

# Build all 8 C++ nanobind native modules
RUN set -eu; \
    PY_EXE="$(which python)"; \
    NB_DIR="$(python -m nanobind --cmake_dir)"; \
    EIGEN_DIR="/usr/include/eigen3"; \
    BUILD_ROOT="/tmp/native-build"; \
    mkdir -p "${BUILD_ROOT}"; \
    \
    cmake -S /app/cpp -B "${BUILD_ROOT}/native" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DRSIM_MARCH_NATIVE=OFF \
    && cmake --build "${BUILD_ROOT}/native" -j; \
    \
    cmake -S /app/cpp/fem -B "${BUILD_ROOT}/fem" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DFEM_NATIVE_MARCH=OFF \
        -DFEM_EIGEN_DIR="${EIGEN_DIR}" \
    && cmake --build "${BUILD_ROOT}/fem" -j \
    && cp "${BUILD_ROOT}/fem"/_fem_native*.so /app/src/native_fem/; \
    \
    cmake -S /app/cpp/flight -B "${BUILD_ROOT}/flight" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DFLIGHT_NATIVE_MARCH=OFF \
    && cmake --build "${BUILD_ROOT}/flight" -j \
    && cp "${BUILD_ROOT}/flight"/_flight_native*.so /app/src/aero/; \
    \
    cmake -S /app/cpp/rod -B "${BUILD_ROOT}/rod" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DROD_NATIVE_MARCH=OFF \
        -DROD_EIGEN_DIR="${EIGEN_DIR}" \
    && cmake --build "${BUILD_ROOT}/rod" -j \
    && cp "${BUILD_ROOT}/rod"/_rod_native*.so /app/src/rod/; \
    \
    cmake -S /app/cpp/robot -B "${BUILD_ROOT}/robot" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DROBOT_NATIVE_MARCH=OFF \
        -DROBOT_EIGEN_DIR="${EIGEN_DIR}" \
    && cmake --build "${BUILD_ROOT}/robot" -j \
    && cp "${BUILD_ROOT}/robot"/_robot_native*.so /app/src/robot/; \
    \
    cmake -S /app/cpp/floating_base -B "${BUILD_ROOT}/floating_base" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DFBASE_NATIVE_MARCH=OFF \
        -DFBASE_EIGEN_DIR="${EIGEN_DIR}" \
    && cmake --build "${BUILD_ROOT}/floating_base" -j \
    && cp "${BUILD_ROOT}/floating_base"/_fbase_native*.so /app/src/robot/; \
    \
    cmake -S /app/cpp/cloth -B "${BUILD_ROOT}/cloth" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DCLOTH_NATIVE_MARCH=OFF \
        -DCLOTH_EIGEN_DIR="${EIGEN_DIR}" \
    && cmake --build "${BUILD_ROOT}/cloth" -j \
    && cp "${BUILD_ROOT}/cloth"/_cloth_native*.so /app/src/cloth/; \
    \
    cmake -S /app/cpp/cloth_mj -B "${BUILD_ROOT}/cloth_mj" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PY_EXE}" \
        -Dnanobind_DIR="${NB_DIR}" \
        -DCLOTH_MJ_MARCH=OFF \
        -DCLOTH_MJ_EIGEN_DIR="${EIGEN_DIR}" \
    && cmake --build "${BUILD_ROOT}/cloth_mj" -j \
    && cp "${BUILD_ROOT}/cloth_mj"/_cloth_mj_native*.so /app/src/cloth/; \
    \
    rm -rf "${BUILD_ROOT}"; \
    python -c "import src.native._native, src.native_fem._fem_native, src.aero._flight_native, src.rod._rod_native, src.robot._robot_native, src.robot._fbase_native, src.cloth._cloth_native, src.cloth._cloth_mj_native; print('All 8 native modules loaded OK')"

# Register NVIDIA EGL ICD so headless moderngl uses hardware EGL when GPU is passed through
# (GLVND cleanly ignores this file and falls back to 50_mesa.json in CPU-only mode)
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
    && printf '{\n    "file_format_version" : "1.0.0",\n    "ICD" : {\n        "library_path" : "libEGL_nvidia.so.0"\n    }\n}\n' \
       > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
