#!/usr/bin/env bash
# Builds SecondLook.apk without Android Studio (T226). Needs a JDK and, on Ubuntu/Debian: aapt dalvik-exchange zipalign apksigner,
# plus an API 34 android.jar ($ANDROID_JAR, else ./sdk/android.jar).
#
# The control address is read at build time from app.conf (KEY=VALUE lines, git-ignored); app.conf.example shows the one key.
# Signing: the keystore is ~/.config/secondlook/lvapp.keystore; when absent it is generated with a random password stored in
# ~/.config/secondlook/lvapp.keystore.pass (mode 600). The password is passed to the tools by file, never on a command line.
# Keep the keystore: an update must be signed with the same key.
set -euo pipefail
cd "$(dirname "$0")"

CONF="${LVAPP_CONF:-app.conf}"
if [ ! -f "$CONF" ]; then
  echo "warning: $CONF not found; using app.conf.example (a placeholder address: the app will say it is not configured)" >&2
  CONF=app.conf.example
fi
URL="$(sed -n 's/^CONTROL_URL=//p' "$CONF" | head -1 | tr -d '\r')"
case "$URL" in https://*) ;; *) echo "error: CONTROL_URL in $CONF must start with https://" >&2; exit 1 ;; esac
case "$URL" in *[\"\'\<\>\&\ ]*) echo "error: CONTROL_URL contains a character that is not allowed" >&2; exit 1 ;; esac

JAR="${ANDROID_JAR:-}"
for c in sdk/android.jar; do [ -n "$JAR" ] || { [ -f "$c" ] && JAR="$c"; }; done
[ -f "$JAR" ] || { echo "error: android.jar (API 34) not found; set ANDROID_JAR" >&2; exit 1; }

OUT=build; rm -rf "$OUT"; mkdir -p "$OUT/gen" "$OUT/classes" "$OUT/genres/values" release
printf '<?xml version="1.0" encoding="utf-8"?>\n<resources><string name="control_url">%s</string></resources>\n' "$URL" > "$OUT/genres/values/lv_config.xml"

aapt package -f -m --auto-add-overlay -J "$OUT/gen" -M AndroidManifest.xml -S res -S "$OUT/genres" -I "$JAR" -F "$OUT/app.unaligned.apk"
javac -nowarn -Xlint:-options -source 8 -target 8 -encoding UTF-8 -bootclasspath "$JAR" -d "$OUT/classes" \
      $(find src "$OUT/gen" -name '*.java')
dalvik-exchange --dex --min-sdk-version=26 --output="$OUT/classes.dex" "$OUT/classes"
(cd "$OUT" && aapt add app.unaligned.apk classes.dex >/dev/null)
zipalign -f -p 4 "$OUT/app.unaligned.apk" "$OUT/app.aligned.apk"

KDIR="$HOME/.config/secondlook"; KS="$KDIR/lvapp.keystore"; PASS="$KDIR/lvapp.keystore.pass"
mkdir -p "$KDIR"; chmod 700 "$KDIR"
if [ ! -f "$PASS" ]; then (umask 077; head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$PASS"); fi
chmod 600 "$PASS"
if [ ! -f "$KS" ]; then
  keytool -genkeypair -keystore "$KS" -storepass:file "$PASS" -keypass:file "$PASS" -alias lvapp -keyalg RSA -keysize 2048 \
          -validity 10000 -dname "CN=SecondLook" >/dev/null 2>&1
  chmod 600 "$KS"
fi
apksigner sign --ks "$KS" --ks-pass "file:$PASS" --ks-key-alias lvapp --out release/SecondLook.apk "$OUT/app.aligned.apk"
rm -f release/SecondLook.apk.idsig
apksigner verify --verbose release/SecondLook.apk | head -4
ls -la release/SecondLook.apk
