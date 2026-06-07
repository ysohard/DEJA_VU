#!/usr/bin/env bash
# 看服务器上的会话、日志、GPU。
# 用法: ./scripts/status.sh [会话名]   不带参数=全部
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SESSION="${1:-}"
echo "=== tmux 会话 ==="
remote "tmux ls 2>/dev/null || echo '(无会话)'"
echo ""
echo "=== GPU ==="
remote "command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv || echo '(无 nvidia-smi)'"
echo ""
if [[ -n "$SESSION" ]]; then
  echo "=== 日志末尾: $SESSION ==="
  remote "tail -n 40 $REMOTE_DIR/logs/${SESSION}.log 2>/dev/null || echo '(暂无日志)'"
else
  echo "=== 最近日志文件 ==="
  remote "ls -lt $REMOTE_DIR/logs/ 2>/dev/null | head || echo '(暂无日志)'"
fi
