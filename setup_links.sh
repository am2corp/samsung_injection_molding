#!/bin/bash
# 저장소 내부 패키지 및 데이터 디렉토리의 심볼릭 링크를 생성합니다.
#
# 사용법:
#   ./setup_links.sh [데이터_경로]
#   데이터 경로를 인자로 주지 않으면 실행 중에 입력을 요청합니다.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# make_link <링크 위치> <대상>
make_link() {
    local link_path="$1"
    local target="$2"

    if [ -e "$link_path" ] && [ ! -L "$link_path" ]; then
        echo "[건너뜀] $link_path 가 실제 파일/디렉토리로 존재합니다. 직접 확인해 주세요."
        return
    fi

    ln -sfn "$target" "$link_path"
    echo "[완료] $link_path -> $target"
}

# 1. 저장소 내부 패키지 (상대 경로로 연결)
make_link "$ROOT_DIR/model_export/injection_simulation" "../samsung_release/injection_simulation"
make_link "$ROOT_DIR/samsung_release/test_scripts/model_pkg" "../../model_export/model_pkg"

# 2. 데이터 디렉토리 (사용자 입력)
DATA_PATH="$1"
if [ -z "$DATA_PATH" ]; then
    read -r -e -p "samsung_release/data 에 연결할 데이터 경로를 입력하세요 (빈 값이면 건너뜀): " DATA_PATH || true
fi

if [ -z "$DATA_PATH" ]; then
    echo "[건너뜀] 데이터 경로가 입력되지 않았습니다."
elif [ ! -d "$DATA_PATH" ]; then
    echo "[오류] 디렉토리가 존재하지 않습니다: $DATA_PATH"
    exit 1
else
    make_link "$ROOT_DIR/samsung_release/data" "$(cd "$DATA_PATH" && pwd)"
fi
