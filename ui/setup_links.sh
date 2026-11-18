#!/bin/bash
# ui 실행에 필요한 샘플 데이터 디렉토리(ui/data)의 심볼릭 링크를 생성합니다.
#
# 사용법:
#   ./setup_links.sh [샘플_데이터_경로]
#   경로를 인자로 주지 않으면 실행 중에 입력을 요청합니다.

set -e

UI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LINK_PATH="$UI_DIR/data"

DATA_PATH="$1"
if [ -z "$DATA_PATH" ]; then
    read -r -e -p "ui/data 에 연결할 샘플 데이터 경로를 입력하세요: " DATA_PATH || true
fi

if [ -z "$DATA_PATH" ]; then
    echo "[건너뜀] 데이터 경로가 입력되지 않았습니다."
    exit 0
fi

if [ ! -d "$DATA_PATH" ]; then
    echo "[오류] 디렉토리가 존재하지 않습니다: $DATA_PATH"
    exit 1
fi

if [ -e "$LINK_PATH" ] && [ ! -L "$LINK_PATH" ]; then
    echo "[건너뜀] $LINK_PATH 가 실제 파일/디렉토리로 존재합니다. 직접 확인해 주세요."
    exit 0
fi

TARGET="$(cd "$DATA_PATH" && pwd)"
ln -sfn "$TARGET" "$LINK_PATH"
echo "[완료] $LINK_PATH -> $TARGET"
