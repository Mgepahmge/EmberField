#!/usr/bin/env bash
# 从项目根目录运行 Doxygen，生成项目接口文档。
set -euo pipefail

projectRoot="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v doxygen >/dev/null 2>&1; then
    printf 'Doxygen is required. Install doxygen and retry.\n' >&2
    exit 1
fi
cd "$projectRoot"
outputRoot="$projectRoot/build/docs"
mkdir -p -- "$outputRoot"
physicalRoot="$(pwd -P)"
if [[ "$(cd -- "$outputRoot" && pwd -P)" != "$physicalRoot/build/docs" || -L "$outputRoot/html" ]]; then
    printf 'Documentation output must remain inside build/docs.\n' >&2
    exit 1
fi

# 先在独立目录生成，成功后替换旧站点，防止已移出输入范围的页面残留。
staging="$(mktemp -d "$outputRoot/.doxygen.XXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
# Doxygen 接受以标准输入提供的配置，末尾赋值覆盖默认输出目录。
{
    cat docs/Doxyfile
    printf '\nOUTPUT_DIRECTORY = "build/docs/%s"\n' "${staging##*/}"
} | doxygen -
test -f "$staging/html/index.html"
rm -rf -- "$outputRoot/html"
mv -- "$staging/html" "$outputRoot/html"
printf 'Documentation: %s/html/index.html\n' "$outputRoot"
