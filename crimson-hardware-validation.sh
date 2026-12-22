#!/bin/sh
# Local, opt-in PR25 validation. The default check never enumerates devices.
set -eu
umask 077
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 -EB "$here/tools/rdna3/pr25_volunteer.py" "$@"
