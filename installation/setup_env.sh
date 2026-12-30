#!/bin/bash
set -e
cd "$(dirname "$0")"
conda env create --file motion_env.yaml
