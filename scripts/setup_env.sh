#!/usr/bin/env bash
# 在服务器上(tmux 后台)用 environment-linux.yml 建/更新 conda 环境 dissertation。
# 建环境较慢,放 tmux 里跑,断线不影响。看进度: ./scripts/status.sh dejavu_setup_env
# 用法: ./scripts/setup_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SESSION="dejavu_setup_env"
LOG="$REMOTE_DIR/logs/${SESSION}.log"

echo "→ 在服务器 tmux 会话 [$SESSION] 创建/更新 conda 环境 dissertation ..."
remote "
  set -e
  mkdir -p $REMOTE_DIR/logs
  cd $REMOTE_DIR
  # 定位 conda(AutoDL 常见两处)
  for base in \$HOME/miniconda3 /root/miniconda3 /opt/conda; do
    [ -f \"\$base/etc/profile.d/conda.sh\" ] && CONDA_SH=\"\$base/etc/profile.d/conda.sh\" && break
  done
  [ -z \"\${CONDA_SH:-}\" ] && { echo '✗ 找不到 conda'; exit 1; }
  tmux has-session -t $SESSION 2>/dev/null && { echo '会话已存在,先 ./scripts/stop.sh $SESSION'; exit 1; }
  tmux new-session -d -s $SESSION \"source \$CONDA_SH && conda env create -f $REMOTE_DIR/environment-linux.yml 2>&1 | tee $LOG; echo DONE_EXIT=\\\$? | tee -a $LOG\"
"
echo "✓ 已启动建环境。看进度: ./scripts/status.sh $SESSION"
