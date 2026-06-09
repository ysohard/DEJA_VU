#!/usr/bin/env bash
# 在服务器后台(tmux)跑某个流水线脚本。
# 用法: ./scripts/run.sh 05_run_preprocessing.py
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SCRIPT="${1:?用法: ./scripts/run.sh <脚本名,如 05_run_preprocessing.py>}"
SESSION="dejavu_${SCRIPT%%.*}"   # 例: dejavu_05_run_preprocessing
LOG="$REMOTE_DIR/logs/${SESSION}.log"

echo "→ 在服务器 tmux 会话 [$SESSION] 启动 $SCRIPT ..."
remote "
  set -e
  mkdir -p $REMOTE_DIR/logs
  cd $REMOTE_DIR
  for base in \$HOME/miniconda3 /root/miniconda3 /opt/conda; do
    [ -f \"\$base/etc/profile.d/conda.sh\" ] && CONDA_SH=\"\$base/etc/profile.d/conda.sh\" && break
  done
  [ -z \"\${CONDA_SH:-}\" ] && { echo '✗ 找不到 conda'; exit 1; }
  tmux has-session -t $SESSION 2>/dev/null && { echo '会话已存在,先 stop 再跑'; exit 1; }
  tmux new-session -d -s $SESSION \"cd $REMOTE_DIR && source \$CONDA_SH && conda activate dissertation && export DEJA_VU_ROOT=$REMOTE_ROOT && python -u scripts/$SCRIPT 2>&1 | tee $LOG\"
"
echo "✓ 已启动。看进度: ./scripts/status.sh   或  ./scripts/status.sh $SESSION"
