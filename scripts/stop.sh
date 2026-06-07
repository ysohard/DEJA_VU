#!/usr/bin/env bash
# 停止服务器上某个 tmux 会话。
# 用法: ./scripts/stop.sh dejavu_05_run_preprocessing
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SESSION="${1:?用法: ./scripts/stop.sh <会话名,如 dejavu_05_run_preprocessing>}"
remote "tmux kill-session -t $SESSION 2>/dev/null && echo '✓ 已停止 $SESSION' || echo '(无此会话)'"
