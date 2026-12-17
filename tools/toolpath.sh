# Finds a development tool this port uses (docs/rebuild/BUILD.md names each one and its version):
# in PORT_TOOLS (a folder of tool folders), then the shared tools beside this checkout
# (../Tools/tools), then local-data/tools. The port needs none of these places: whatever holds the
# named folder does.
# The same order as scripts/tools.ps1.
#   . "$root/tools/toolpath.sh"; vb=$(port_tool rga-2.13-windows-x64 utils/vulkan/vulkan_backend.exe) || exit 2
port_tool() {
  local root base
  root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  for base in ${PORT_TOOLS:+"$(cygpath -u "$PORT_TOOLS")"} "$(dirname "$root")/Tools/tools" "$root/local-data/tools"; do
    if [ -e "$base/$1/$2" ]; then
      echo "$base/$1/$2"
      return 0
    fi
  done
  echo "port_tool: $1/$2 not found in PORT_TOOLS, ../Tools/tools or local-data/tools (docs/rebuild/BUILD.md)" >&2
  return 1
}
