#!/bin/sh
# Same dependency policy for the development machine and the owned Linux runner.
set -eu
tool_dir="$(mktemp -d)"
trap 'rm -rf -- "$tool_dir"' EXIT
name=cargo-deny-0.22.3-x86_64-unknown-linux-musl
curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 --max-time 120 \
  -o "$tool_dir/deny.tgz" "https://github.com/EmbarkStudios/cargo-deny/releases/download/0.22.3/$name.tar.gz"
echo "f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c  $tool_dir/deny.tgz" | sha256sum -c -
tar -xzf "$tool_dir/deny.tgz" -C "$tool_dir" --strip-components=1 "$name/cargo-deny"
PATH="$tool_dir:$PATH" cargo deny --all-features --locked check
