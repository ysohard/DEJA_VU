#!/usr/bin/env bash
# 把本地代码推到服务器(不含数据/产物/CLAUDE 文件)。
# 用法: ./scripts/deploy.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

echo "→ 在服务器创建目录 $REMOTE_DIR ..."
remote "mkdir -p $REMOTE_DIR"

echo "→ 同步代码到服务器 ..."
rsync_to \
  --exclude '.git/' \
  --exclude 'data/' \
  --exclude 'results/' \
  --exclude 'replication/' \
  --exclude 'papers/' \
  --exclude 'logs/' \
  --exclude 'CLAUDE*.md' \
  --exclude '.claude/' \
  --exclude '__pycache__/' \
  --exclude 'scripts/server.env' \
  "$PROJECT_DIR/" "$SERVER_USER@$SERVER_IP:$REMOTE_DIR/"

echo "✓ 代码已部署到 $SERVER_USER@$SERVER_IP:$REMOTE_DIR"
echo "  注意:数据(data/)需另行上传,不随代码同步。"
