# Client Apps & Supported Platforms

SecondLook's client apps are lightweight shells around your deployed `lv-control` HTTPS URL. No Modal workspace URLs or signing keys are stored in this repository. All prebuilt installers prompt you for your `lv-control` HTTPS URL on first launch and save it locally on your device (pass `--configure` on desktop or tap **Set Server URL** on Android to change it later).

## Platform Support Matrix

| Platform | Supported Today | Distribution |
|---|---|---|
| **Web Browser (PWA)** | Yes | Open `https://<your-control-host>/app/` |
| **Android (APK)** | Yes | Build from `phone/lvapp/` |
| **Windows (`.exe`)** | Yes | Build from `desktop/win/secondlook.cs` or `.github/workflows/release-desktop.yml` |
| **Linux (`.deb` & `.tar.gz`)** | Yes | Build with `desktop/linux/build_deb.sh` |
| **iOS native app** | No | Use Safari → *Add to Home Screen* (PWA) |
| **macOS native app** | No | Use Chrome / Edge / Safari (PWA) |

---

## Android APK (`phone/lvapp`)

`phone/lvapp` is a minimal Android WebView shell of `lv-control` with same-workspace origin pinning and a foreground warm-keepalive service.

### Requirements
- JDK, `aapt`, `dalvik-exchange` (`d8`/`dx`), `zipalign`, `apksigner`, and an Android API 34 `android.jar` (`export ANDROID_JAR=/path/to/android.jar`).

### Build
```bash
cd phone/lvapp
cp app.conf.example app.conf
# Edit app.conf and set:
#   CONTROL_URL=https://<your-control-host>/app/
./build.sh
```

- `app.conf` is git-ignored and never committed.
- **Signing key:** `build.sh` reads `~/.config/secondlook/lvapp.keystore` (and password file `~/.config/secondlook/lvapp.keystore.pass`, mode `600`), generating them on first run if absent. Keep your keystore backed up outside the repo; Android updates must be signed with the same key.

---

## Linux `.deb` & Tarball (`desktop/linux`)

Builds a Debian/Ubuntu `.deb` package and a generic Linux `.tar.gz` launcher that opens your `lv-control` URL in Chrome/Chromium/Edge/Brave app mode (falling back to `xdg-open`).

```bash
CONTROL_URL="https://<your-control-host>/app/" ./desktop/linux/build_deb.sh
```

Outputs are written to `desktop/dist/secondlook_1.0.0_all.deb` and `desktop/dist/SecondLook-linux.tar.gz`.

---

## Windows Launcher (`desktop/win`)

`desktop/win/secondlook.cs` launches your `lv-control` URL in Edge/Chrome/Brave `--app` mode.

### Option A: GitHub Actions (`.github/workflows/release-desktop.yml`)
Run the **Release Desktop Launcher** workflow via `workflow_dispatch` with:
- `tag`: your release tag (e.g. `v1.0.0`)
- `control_url`: `https://<your-control-host>/app/`

### Option B: Local / Runtime Environment Variable
Compile `desktop/win/secondlook.cs` with `csc.exe` (`/target:winexe /r:System.Windows.Forms.dll`) and set `LV_CONTROL_URL=https://<your-control-host>/app/` in your Windows environment.
