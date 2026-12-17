#!/bin/sh
# Run at the repository root after tests/test.py and build.ps1.
# On Ubuntu use libsimavr-dev, or set SIM_PREFIX to an extracted package's usr.
set -eu
prefix=${SIM_PREFIX:-/usr}
lib="$prefix/lib/$(cc -dumpmachine)"
mkdir -p tools-local
cc -Wall -Wextra -Werror -O2 -I"$prefix/include/simavr" host/sim.c \
    -L"$lib" -lsimavr -o tools-local/neuro-sim

export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
ulimit -c 0
release_dir=${RELEASE_DIR:-release}
tools-local/neuro-sim "$release_dir/diagnostic.elf" diagnostic
tools-local/neuro-sim "$release_dir/final.elf" "${SIM_FINAL_MODE:-final}"
tools-local/neuro-sim tools-local/target.elf cases
