#!/usr/bin/env bash
# download_amazon2023.sh
# Usage: bash download_amazon2023.sh

set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-}

ROOT_DIR="/data/wuyu/Legommenders/raw_data"
# Honor HF mirror if provided; fallback to huggingface
DEFAULT_BASE_URL="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
if [[ -n "${HF_ENDPOINT}" ]]; then
  BASE_URL="${HF_ENDPOINT%/}/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
else
  BASE_URL="$DEFAULT_BASE_URL"
fi

# 数据集及文件映射
declare -A DATASETS=(
  ["Books"]="Books.jsonl.gz,meta_Books.jsonl.gz"
  ["Electronics"]="Electronics.jsonl.gz,meta_Electronics.jsonl.gz"
  ["Automotive"]="Automotive.jsonl.gz,meta_Automotive.jsonl.gz"
)

mkdir -p "$ROOT_DIR"
cd "$ROOT_DIR"

# 进度条检测（根据 wget 支持情况选择最佳参数）
WGET_HELP="$(wget --help 2>&1 || true)"
if grep -q -- "--show-progress" <<<"$WGET_HELP"; then
  WGET_PROGRESS_FLAGS="--show-progress"
elif grep -q "progress=bar" <<<"$WGET_HELP"; then
  WGET_PROGRESS_FLAGS="--progress=bar:force:noscroll"
else
  WGET_PROGRESS_FLAGS="--progress=dot:mega"
fi

# 获取 Content-Length 以用于非 gzip 文件的尺寸校验
# 返回空字符串表示无法获取
get_content_length() {
  local url="$1"
  local size=""
  # 使用 wget --spider 跟随重定向并打印响应头，从最后一个 Content-Length 提取
  size=$(wget --spider -S "$url" 2>&1 | awk '/Content-Length:/ {print $2}' | tail -n1 | tr -d '\r') || true
  echo "$size"
}

# 可靠下载 + 校验（支持断点续传）
# $1=url  $2=out_path  $3=label(optional)
download_and_verify() {
  local url="$1"
  local out="$2"
  local label="${3:-$2}"
  local tmp="${out}.part"

  # 预测期望大小（非 .gz 用于尺寸校验）
  local expected_size=""
  if [[ "$out" != *.gz ]]; then
    expected_size="$(get_content_length "$url")"
  fi

  # 若已存在完整 .part（仅在已知 expected_size 时判定），直接完成
  if [[ -n "$expected_size" && -f "$tmp" ]]; then
    local cur_size
    cur_size=$(stat -c%s "$tmp" 2>/dev/null || echo "0")
    if [[ "$cur_size" == "$expected_size" ]]; then
      mv -f "$tmp" "$out"
      echo "OK: $label already fully downloaded (size match)."
      return 0
    fi
  fi

  # 最多重试 10 次，支持断点续传
  for attempt in $(seq 1 10); do
    echo "Downloading $label (attempt $attempt/10) ..."
    if wget --no-check-certificate $WGET_PROGRESS_FLAGS \
            --continue \
            --retry-connrefused --waitretry=5 --tries=3 \
            --timeout=120 --read-timeout=120 --dns-timeout=30 --connect-timeout=30 \
            --max-redirect=20 \
            -O "$tmp" "$url"; then
      # 成功返回后做完整性/尺寸校验
      if [[ "$out" == *.gz ]]; then
        if gzip -t "$tmp" >/dev/null 2>&1; then
          mv -f "$tmp" "$out"
          echo "OK: $label downloaded and verified (gzip)."
          return 0
        else
          echo "WARN: gzip test failed for $label, will retry ..."
        fi
      else
        local cur_size
        cur_size=$(stat -c%s "$tmp" 2>/dev/null || echo "0")
        if [[ -n "$expected_size" ]]; then
          if [[ "$cur_size" == "$expected_size" ]]; then
            mv -f "$tmp" "$out"
            echo "OK: $label downloaded (size verified)."
            return 0
          else
            echo "WARN: size mismatch ($cur_size != $expected_size) for $label, will retry ..."
          fi
        else
          if [[ "$cur_size" -gt 0 ]]; then
            mv -f "$tmp" "$out"
            echo "OK: $label downloaded (no size available, non-empty)."
            return 0
          else
            echo "WARN: empty file for $label, will retry ..."
          fi
        fi
      fi
    else
      echo "WARN: wget returned non-zero for $label, will retry ..."
    fi
    # 退避等待，避免频繁触发限流
    sleep 5
  done
  echo "ERROR: Failed to download a valid file for $label after 10 attempts." >&2
  return 1
}

# 仅在是 .gz 且未解压时解压，且保持原 gzip
# $1=path (maybe .gz)
extract_if_needed() {
  local gz="$1"
  # 非 .gz 文件不需要解压
  if [[ "$gz" != *.gz ]]; then
    echo "Skip extracting $(basename "$gz"): not a gzip file."
    return 0
  fi
  local out="${gz%.gz}"
  if [[ -f "$out" ]]; then
    echo "Skip extracting $(basename "$gz"): $(basename "$out") already exists."
    return 0
  fi
  echo "Extracting $(basename "$gz") ..."
  if gunzip -k "$gz"; then
    echo "OK: Extracted to $(basename "$out")."
  else
    echo "ERROR: Failed to extract $(basename "$gz")." >&2
    return 1
  fi
}

for DATASET in "${!DATASETS[@]}"; do
  IFS=',' read -r REV_FILE META_FILE <<< "${DATASETS[$DATASET]}"

  # 根据是否使用 HF（含镜像）决定候选顺序：HF 优先 .jsonl，其它优先 .jsonl.gz
  hf_style=0
  if [[ -n "${HF_ENDPOINT:-}" || "$BASE_URL" == *"huggingface.co"* || "$BASE_URL" == *"hf-mirror.com"* ]]; then
    hf_style=1
  fi

  rev_plain="${REV_FILE%.gz}"
  rev_gz="$REV_FILE"
  meta_plain="${META_FILE%.gz}"
  meta_gz="$META_FILE"

  if [[ "$hf_style" -eq 1 ]]; then
    rev_candidates=("$rev_plain" "$rev_gz")
    meta_candidates=("$meta_plain" "$meta_gz")
  else
    rev_candidates=("$rev_gz" "$rev_plain")
    meta_candidates=("$meta_gz" "$meta_plain")
  fi

  echo "==== Processing dataset: $DATASET ===="
  mkdir -p "$DATASET"
  cd "$DATASET"

  chosen_rev=""
  for name in "${rev_candidates[@]}"; do
    url="$BASE_URL/review_categories/$name?download=true"
    if download_and_verify "$url" "$name" "$name"; then
      chosen_rev="$name"
      break
    else
      echo "INFO: falling back to next candidate for reviews ($name failed)."
    fi
  done
  if [[ -z "$chosen_rev" ]]; then
    echo "ERROR: All review candidates failed for $DATASET." >&2
    cd "$ROOT_DIR"; exit 1
  fi

  chosen_meta=""
  for name in "${meta_candidates[@]}"; do
    url="$BASE_URL/meta_categories/$name?download=true"
    if download_and_verify "$url" "$name" "$name"; then
      chosen_meta="$name"
      break
    else
      echo "INFO: falling back to next candidate for meta ($name failed)."
    fi
  done
  if [[ -z "$chosen_meta" ]]; then
    echo "ERROR: All meta candidates failed for $DATASET." >&2
    cd "$ROOT_DIR"; exit 1
  fi

  # 解压（仅对 .gz 执行）
  extract_if_needed "$chosen_rev"
  extract_if_needed "$chosen_meta"

  cd "$ROOT_DIR"
  echo "==== Finished $DATASET ===="
  echo
done

echo "All datasets downloaded, verified, and extracted under $ROOT_DIR"
# 如需删除压缩包，请取消下行注释
# find "$ROOT_DIR" -name '*.jsonl.gz' -delete