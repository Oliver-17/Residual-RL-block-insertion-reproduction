#!/usr/bin/env bash
# Start the residualrl container with the workspace mounted at /ws.
#   ./docker/run.sh                       -> interactive shell
#   ./docker/run.sh python scripts/x.py   -> run one command
# The X11 socket and the host's Xauthority file are passed through so that the
# MuJoCo viewer can open a window on the host display. No xhost change is needed:
# the container user has the same UID as the host user.
set -e
WS="$(cd "$(dirname "$0")/.." && pwd)"
XAUTH_FILE="${XAUTHORITY:-$HOME/.Xauthority}"

X11_ARGS=()
if [ -n "$DISPLAY" ]; then
  X11_ARGS+=(-e DISPLAY="$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
  if [ -f "$XAUTH_FILE" ]; then
    X11_ARGS+=(-e XAUTHORITY=/tmp/.xauth -v "$XAUTH_FILE":/tmp/.xauth:ro)
  fi
fi

TTY_ARGS=()
[ -t 0 ] && TTY_ARGS=(-it)

exec docker run --rm "${TTY_ARGS[@]}" --gpus all --ipc=host \
  "${X11_ARGS[@]}" \
  -v "$WS":/ws \
  --name "residualrl_$$" \
  residualrl:latest "${@:-bash}"
