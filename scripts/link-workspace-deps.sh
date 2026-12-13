#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
	echo "usage: link-workspace-deps.sh <repo_root> <target_dir>" >&2
	exit 2
fi

repo="$1"
target="$2"

if [ ! -d "$repo/node_modules" ]; then
	echo "link-workspace-deps: missing $repo/node_modules; run bun install first" >&2
	exit 1
fi

if [ ! -f "$target/bun.lock" ] || [ ! -f "$repo/bun.lock" ] || ! cmp -s "$target/bun.lock" "$repo/bun.lock"; then
	echo "link-workspace-deps: bun.lock differs from working tree; run bun install before committing/pushing" >&2
	exit 1
fi

shopt -s nullglob dotglob

mkdir -p "$target/node_modules"
for entry in "$repo/node_modules"/*; do
	name="${entry##*/}"
	case "$name" in
		.|..|@kiwy|.vite|.vite-temp) continue ;;
	esac
	ln -sfn "$entry" "$target/node_modules/$name"
done

if [ -d "$repo/node_modules/@kiwy" ]; then
	mkdir -p "$target/node_modules/@kiwy"
	for pkg in shared core web; do
		if [ -d "$target/packages/$pkg" ]; then
			ln -sfn "../../packages/$pkg" "$target/node_modules/@kiwy/$pkg"
		fi
	done
fi

for pkg in shared core web; do
	if [ -d "$repo/packages/$pkg/node_modules" ] && [ -d "$target/packages/$pkg" ]; then
		mkdir -p "$target/packages/$pkg/node_modules"
		for entry in "$repo/packages/$pkg/node_modules"/*; do
			name="${entry##*/}"
			case "$name" in
				.|..|@kiwy|.vite|.vite-temp) continue ;;
			esac
			ln -sfn "$entry" "$target/packages/$pkg/node_modules/$name"
		done
		if [ -d "$repo/packages/$pkg/node_modules/@kiwy" ] && [ -d "$target/packages/shared" ]; then
			mkdir -p "$target/packages/$pkg/node_modules/@kiwy"
			ln -sfn "../../../shared" "$target/packages/$pkg/node_modules/@kiwy/shared"
		fi
	fi
done
