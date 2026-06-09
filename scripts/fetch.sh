#!/usr/bin/env bash
# 把服务器的 results/ 和 logs/ 拉回本地。
# 用法: ./scripts/fetch.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

mkdir -p "$PROJECT_DIR/results" "$PROJECT_DIR/logs"
echo "→ 拉取 results/ ..."
rsync_from "$SERVER_USER@$SERVER_IP:$REMOTE_ROOT/results/" "$PROJECT_DIR/results/" || echo "(服务器暂无 results/)"
echo "→ 拉取 logs/ ..."
rsync_from "$SERVER_USER@$SERVER_IP:$REMOTE_DIR/logs/" "$PROJECT_DIR/logs/" || echo "(服务器暂无 logs/)"
echo "✓ 已拉回本地 results/ 和 logs/"
