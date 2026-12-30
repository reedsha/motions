#!/bin/sh
# Pre-remove maintainer script for motions-lab Debian package.
# Stops any running bundled /usr/bin/motions-workbench process on remove/purge.
# User data under ~/.local/share/org.motions.lab is never touched.

case "${1:-}" in
  remove|purge)
    if command -v pkill >/dev/null 2>&1; then
      pkill -f '^/usr/bin/motions-workbench' >/dev/null 2>&1 || true
    fi
    ;;
esac

exit 0
