#!/usr/bin/env bash
# 公共函数:被其他脚本 source。不要直接运行。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$SCRIPT_DIR/server.env"
ASKPASS="$SCRIPT_DIR/_askpass.exp"

# --- 读取并校验配置 ---
if [[ ! -f "$ENV_FILE" ]]; then
  echo "✗ 找不到 $ENV_FILE。先填好 IP/密码。" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

# --- 从 SSH_CMD 解析 端口/用户/地址 ---
if [[ -z "${SSH_CMD:-}" || -z "${SERVER_PASSWORD:-}" ]]; then
  echo "✗ 请在 scripts/server.env 填好 SSH_CMD 和 SERVER_PASSWORD 两行。" >&2
  exit 1
fi

SERVER_PORT="22"
[[ "$SSH_CMD" =~ -p[[:space:]]+([0-9]+) ]] && SERVER_PORT="${BASH_REMATCH[1]}"

SERVER_USER=""; SERVER_IP=""
for _tok in $SSH_CMD; do
  if [[ "$_tok" == *@* ]]; then
    SERVER_USER="${_tok%@*}"
    SERVER_IP="${_tok#*@}"
  fi
done

if [[ -z "$SERVER_IP" || -z "$SERVER_USER" ]]; then
  echo "✗ 解析不出 user@host,请确认 SSH_CMD 形如: ssh -p 15682 root@host.com" >&2
  exit 1
fi

REMOTE_DIR="${REMOTE_DIR:-~/deja_vu}"
REMOTE_ROOT="${REMOTE_ROOT:-$REMOTE_DIR}"

# --- 依赖检查:expect(macOS 自带) ---
if ! command -v expect >/dev/null 2>&1; then
  echo "✗ 找不到 expect(macOS 一般自带)。可装: brew install expect" >&2
  exit 1
fi

export SERVER_PASSWORD   # 供 _askpass.exp 读取

SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p "$SERVER_PORT")

# 在服务器执行一条命令
remote() {
  expect "$ASKPASS" ssh "${SSH_OPTS[@]}" "$SERVER_USER@$SERVER_IP" "$@"
}

# rsync 封装(密码经 expect 应答)
rsync_to() {
  expect "$ASKPASS" rsync -az --delete -e "ssh ${SSH_OPTS[*]}" "$@"
}
rsync_from() {
  expect "$ASKPASS" rsync -az -e "ssh ${SSH_OPTS[*]}" "$@"
}

echo "→ 目标服务器: $SERVER_USER@$SERVER_IP:$SERVER_PORT  远程目录: $REMOTE_DIR"
