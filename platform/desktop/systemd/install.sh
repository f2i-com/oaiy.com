#!/bin/sh
# Install, or update, the headless OAIY server as a systemd service. Run it from the unpacked download:
#
#   sudo ./install.sh                 install this version (over an older one: an update; settings and data stay)
#   sudo ./install.sh --uninstall     remove the service and the programs; the data and settings stay
#
# What goes where:
#   /opt/oaiy/<version>/              the programs, one folder a version (going back is install.sh of the older one)
#   /usr/local/bin/oaiy-server, oaiyctl
#   /etc/oaiy/oaiy.env                the settings (kept as they are on an update)
#   /etc/systemd/system/oaiy-server.service
#   /var/lib/oaiy/                    the data: models, flows, logins (the user `oaiy` alone can read it)
#
# It downloads nothing and opens nothing to the network: the server and its AI engines listen on this computer only.
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
base=/opt/oaiy
data=/var/lib/oaiy
unit=/etc/systemd/system/oaiy-server.service

say() { printf '%s\n' "$*"; }
fail() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || fail "this is the Linux installer"
[ "$(id -u)" -eq 0 ] || fail "run it as root: sudo ./install.sh"
command -v systemctl >/dev/null 2>&1 || fail "there is no systemd here. OAIY still runs by itself: see README.txt"

case ${1:-} in
  '') ;;
  --uninstall)
    systemctl disable --now oaiy-server 2>/dev/null || true
    rm -f "$unit" /usr/local/bin/oaiy-server /usr/local/bin/oaiyctl
    rm -rf "$base"
    systemctl daemon-reload
    say "OAIY is removed. Its data is still in $data and its settings in /etc/oaiy: delete them yourself if you are done with them."
    exit 0 ;;
  *) fail "unknown option $1 (there is only --uninstall)" ;;
esac

for f in oaiy-server resources/cli/oaiy.mjs resources/engines/oaiy-llm-server-webgpu systemd/oaiy-server.service systemd/oaiy.env.example systemd/oaiyctl; do
  [ -f "$here/$f" ] || fail "$f is missing: run this from the whole unpacked download"
done
version=$("$here/oaiy-server" --version 2>/dev/null | sed -n 's/^oaiy-server //p') || true
[ -n "$version" ] || fail "the server does not start here. This download is for $(sed -n 's/^  "arch": "\(.*\)",*$/\1/p' "$here/distribution.json"), and this computer is $(uname -m)"
case $version in *[!A-Za-z0-9.+-]*) fail "unexpected version '$version'" ;; esac

# ---- the user it runs as, and what may open a graphics card
id oaiy >/dev/null 2>&1 || useradd --system --user-group --home-dir "$data" --shell /usr/sbin/nologin oaiy
for group in video render; do
  if getent group "$group" >/dev/null 2>&1; then usermod -aG "$group" oaiy; fi
done
# (only where they are new: an existing folder keeps the mode its owner gave it)
[ -d "$data" ] || install -d -m 0700 -o oaiy -g oaiy "$data"
[ -d "$data/models" ] || install -d -m 0700 -o oaiy -g oaiy "$data/models"

# ---- the programs: copied whole beside the old ones, then switched to
new=$base/$version
install -d -m 0755 "$base"
rm -rf "$new.part"
mkdir "$new.part"
cp -R "$here/." "$new.part/"
chown -R root:root "$new.part"
chmod -R go-w,a+rX "$new.part"
was_running=no
if systemctl is-active --quiet oaiy-server; then was_running=yes; systemctl stop oaiy-server; fi
rm -rf "$new"
mv "$new.part" "$new"
ln -sfn "$new/oaiy-server" /usr/local/bin/oaiy-server
ln -sfn "$new/systemd/oaiyctl" /usr/local/bin/oaiyctl

# ---- the settings: the owner's are never written over
install -d -m 0755 /etc/oaiy
[ -f /etc/oaiy/oaiy.env ] || install -m 0640 -o root -g oaiy "$here/systemd/oaiy.env.example" /etc/oaiy/oaiy.env
install -m 0644 "$here/systemd/oaiy-server.service" "$unit"
systemctl daemon-reload

# ---- the owner login, the first time
password=
if [ ! -f "$data/auth/owner.json" ]; then
  say "Making the owner login..."
  password=yes
  oaiyctl auth init --generate --new-folder
fi

systemctl enable --quiet oaiy-server
systemctl start oaiy-server || { systemctl status --no-pager oaiy-server || true; fail "the service did not start: journalctl -u oaiy-server"; }

say ""
if [ "$was_running" = yes ]; then say "OAIY $version is running (updated)."; else say "OAIY $version is running."; fi
[ -z "$password" ] || say "Keep the password above: it is not shown again."
say ""
say "From your own computer, keep this running:"
say "            ssh -L 17972:127.0.0.1:17972 -L 7860:127.0.0.1:7860 -L 8080:127.0.0.1:8080 $(hostname)"
say "Dashboard   http://dash.oaiy.localhost:17972"
say "AI models   http://127.0.0.1:7860 (choose one under Get models)"
say "MCP client  sudo oaiyctl auth token create --preset mcp"
say "            then http://127.0.0.1:17972/api/mcp with that token as its bearer token."
say "Settings    /etc/oaiy/oaiy.env, then: sudo systemctl restart oaiy-server"
say "Logs        journalctl -u oaiy-server -f"
