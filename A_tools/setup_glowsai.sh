#!/usr/bin/env bash
# One-step setup for a fresh GlowsAI instance (image: Isaac Sim 5.1.0 / Isaac Lab 2.3.2).
# The team account has no snapshot storage, so every new instance starts from this.
#
# Usage, right after logging in (run "conda deactivate" first if the prompt shows a conda env):
#   curl -fsSL https://raw.githubusercontent.com/Elinor-248/physical-ai26-course-project/advanced_project/A_tools/setup_glowsai.sh -o setup_glowsai.sh
#   bash setup_glowsai.sh [branch]        # default branch: advanced_project
#
# What it does (each step is skipped if already done):
#   1. stops ~/.bashrc from activating env_isaaclab in new shells
#   2. installs uv, ffmpeg, cmake and build tools
#   3. clones the group fork with submodules and adds the course repo as upstream
#   4. runs make install-gen and make install-sim
# Afterwards: hf auth login (in make launch-gen) and git config user.name / user.email.

set -euo pipefail

BRANCH="${1:-advanced_project}"
FORK="https://github.com/Elinor-248/physical-ai26-course-project"
UPSTREAM="https://github.com/HCIS-lab/physical-ai26-course-project"
REPO_DIR="$HOME/physical-ai26-course-project"

if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
    echo "A conda env ($CONDA_DEFAULT_ENV) is active. Run 'conda deactivate' and start this script again."
    exit 1
fi

echo "== 1/4 ~/.bashrc: stop auto-activating env_isaaclab"
if grep -qE '^\s*conda activate env_isaaclab' "$HOME/.bashrc" 2>/dev/null; then
    sed -i 's/^\(\s*\)conda activate env_isaaclab/\1: # conda activate env_isaaclab/' "$HOME/.bashrc"
    bash -n "$HOME/.bashrc" && echo "   done"
else
    echo "   nothing to change"
fi

echo "== 2/4 uv, ffmpeg, cmake"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
grep -q 'HOME/.local/bin' "$HOME/.bashrc" || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq ffmpeg cmake build-essential
fi
uv --version; ffmpeg -version | head -1; cmake --version | head -1

echo "== 3/4 clone $FORK ($BRANCH)"
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone --recurse-submodules --branch "$BRANCH" "$FORK" "$REPO_DIR"
fi
cd "$REPO_DIR"
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream "$UPSTREAM"
git submodule update --init --recursive
git status -sb | head -1

echo "== 4/4 make install-gen / install-sim"
make install-gen
make install-sim

echo
echo "Setup finished. Next:"
echo "  cd $REPO_DIR"
echo "  git config --global user.name  \"<your GitHub name>\""
echo "  git config --global user.email \"<your GitHub email>\""
echo "  make launch-gen   then   hf auth login"
