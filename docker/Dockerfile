# Environment for reproducing "Residual Reinforcement Learning for Robot Control"
# (Johannink et al., arXiv 1812.03201) with a modern stack:
# MuJoCo 3 + Gymnasium + PyTorch, Ubuntu 24.04 / Python 3.12.
FROM nvidia/cuda:12.6.0-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip git parallel ffmpeg \
        libgl1 libegl1 libglfw3 libglew2.2 libosmesa6 \
        libxrandr2 libxinerama1 libxcursor1 libxi6 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

# Python packages in a venv (Ubuntu 24.04 blocks system-wide pip installs)
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        "mujoco>=3.2,<4" "gymnasium[mujoco]>=1.0,<2" \
        numpy scipy pandas matplotlib pyyaml tqdm imageio imageio-ffmpeg
# CPU-only PyTorch: the networks are small MLPs and many runs go in parallel on CPU cores
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && python -c "import mujoco, gymnasium, torch; print('mujoco', mujoco.__version__, 'gymnasium', gymnasium.__version__, 'torch', torch.__version__)"

# Let the NVIDIA runtime expose OpenGL/EGL libraries for the viewer and offscreen rendering
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV MPLBACKEND=Agg

# The base image's 'ubuntu' user is UID 1000, the same as the host user,
# so files written to the bind-mounted workspace stay owned by the host user.
RUN chown -R ubuntu:ubuntu $VIRTUAL_ENV
USER ubuntu
ENV PYTHONPATH=/ws
WORKDIR /ws
