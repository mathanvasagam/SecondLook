#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIST="$ROOT/desktop/dist"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Optional build-time CONTROL_URL. When omitted, the installed launcher prompts on first run
# and saves the URL to ~/.config/secondlook/control_url.
URL="${CONTROL_URL:-${1:-}}"
if [ -n "$URL" ]; then
  case "$URL" in
    https://*) ;;
    *)
      echo "error: CONTROL_URL must start with https://" >&2
      exit 1
      ;;
  esac
fi

ICON_SRC="$ROOT/src/secondlook/control/static/icons/icon-512.png"

mkdir -p "$DIST" "$STAGE/deb/DEBIAN" "$STAGE/deb/usr/bin" "$STAGE/deb/usr/share/applications" "$STAGE/deb/usr/share/icons/hicolor/512x512/apps"

cat > "$STAGE/deb/usr/bin/secondlook" <<EOF
#!/usr/bin/env bash
set -euo pipefail
BUILT_URL="$URL"
CONF_DIR="\${XDG_CONFIG_HOME:-\$HOME/.config}/secondlook"
CONF_FILE="\$CONF_DIR/control_url"

FORCE_CONFIG=0
if [ "\${1:-}" = "--configure" ]; then
  FORCE_CONFIG=1
fi

URL="\${LV_CONTROL_URL:-}"
if [ "\$FORCE_CONFIG" -eq 0 ] && [ -z "\$URL" ] && [ -f "\$CONF_FILE" ]; then
  URL="\$(head -n 1 "\$CONF_FILE" | tr -d '\r\n')"
fi
if [ "\$FORCE_CONFIG" -eq 0 ] && [ -z "\$URL" ]; then
  URL="\$BUILT_URL"
fi

if [ "\$FORCE_CONFIG" -eq 1 ] || [ -z "\$URL" ]; then
  DEFAULT_VAL="\$URL"
  PROMPT="Enter your SecondLook control server URL (https://...):"
  if command -v zenity >/dev/null 2>&1; then
    URL="\$(zenity --entry --title="SecondLook Server URL" --text="\$PROMPT" --entry-text="\$DEFAULT_VAL" 2>/dev/null || true)"
  elif command -v kdialog >/dev/null 2>&1; then
    URL="\$(kdialog --title "SecondLook Server URL" --inputbox "\$PROMPT" "\$DEFAULT_VAL" 2>/dev/null || true)"
  else
    printf '%s ' "\$PROMPT"
    read -r URL || true
  fi
  URL="\$(printf '%s' "\$URL" | tr -d '\r\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*\$//')"
  case "\$URL" in
    https://*)
      mkdir -p "\$CONF_DIR"
      umask 077
      printf '%s\n' "\$URL" > "\$CONF_FILE"
      ;;
    *)
      if command -v zenity >/dev/null 2>&1; then
        zenity --error --title="SecondLook" --text="Server URL must start with https://" 2>/dev/null || true
      else
        echo "error: server URL must start with https://" >&2
      fi
      exit 1
      ;;
  esac
fi

for b in google-chrome chromium chromium-browser microsoft-edge brave-browser; do
  if command -v "\$b" >/dev/null 2>&1; then
    exec "\$b" --app="\$URL" >/dev/null 2>&1 &
    exit 0
  fi
done
exec xdg-open "\$URL" >/dev/null 2>&1 &
EOF
chmod 0755 "$STAGE/deb/usr/bin/secondlook"

cat > "$STAGE/deb/usr/share/applications/secondlook.desktop" <<'EOF'
[Desktop Entry]
Version=1.1
Type=Application
Name=SecondLook
Comment=Live camera monitoring and memory Q&A launcher
Exec=/usr/bin/secondlook
Icon=secondlook
Terminal=false
Categories=Utility;Video;
EOF

cp "$ICON_SRC" "$STAGE/deb/usr/share/icons/hicolor/512x512/apps/secondlook.png"

cat > "$STAGE/deb/DEBIAN/control" <<'EOF'
Package: secondlook
Version: 1.1.0
Section: utils
Priority: optional
Architecture: all
Maintainer: SecondLook
Description: SecondLook desktop launcher
 Standalone desktop launcher for the SecondLook web console and dashboard.
EOF

dpkg-deb --build "$STAGE/deb" "$DIST/secondlook_1.1.0_all.deb"

# Generic Linux tarball for non-Debian distributions
TARDIR="$STAGE/tar"
mkdir -p "$TARDIR"
cp "$STAGE/deb/usr/bin/secondlook" "$TARDIR/secondlook"
cp "$STAGE/deb/usr/share/icons/hicolor/512x512/apps/secondlook.png" "$TARDIR/secondlook.png"

cat > "$TARDIR/secondlook.desktop" <<EOF
[Desktop Entry]
Version=1.1
Type=Application
Name=SecondLook
Comment=Live camera monitoring and memory Q&A launcher
Exec=$HOME/.local/bin/secondlook
Icon=$HOME/.local/share/icons/hicolor/512x512/apps/secondlook.png
Terminal=false
Categories=Utility;Video;
EOF

cat > "$TARDIR/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p "$HOME/.local/bin" "$HOME/.local/share/applications" "$HOME/.local/share/icons/hicolor/512x512/apps"
install -m 0755 secondlook "$HOME/.local/bin/secondlook"
install -m 0644 secondlook.png "$HOME/.local/share/icons/hicolor/512x512/apps/secondlook.png"
sed -e "s|^Exec=.*|Exec=$HOME/.local/bin/secondlook|" \
    -e "s|^Icon=.*|Icon=$HOME/.local/share/icons/hicolor/512x512/apps/secondlook.png|" \
    secondlook.desktop > "$HOME/.local/share/applications/secondlook.desktop"
echo "Installed SecondLook launcher to $HOME/.local/bin/secondlook"
EOF
chmod 0755 "$TARDIR/install.sh"

tar -C "$TARDIR" -czf "$DIST/SecondLook-linux.tar.gz" secondlook secondlook.desktop secondlook.png install.sh
echo "Built:"
ls -lh "$DIST/secondlook_1.1.0_all.deb" "$DIST/SecondLook-linux.tar.gz"
