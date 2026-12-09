package com.livevocab.app;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.DialogInterface;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.text.InputType;
import android.widget.EditText;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.ConsoleMessage;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.File;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

/** A WebView shell of the SecondLook control app. The address comes from the build (res string control_url, from app.conf).
 *  Nothing else: no file access, no file chooser, one small bridge (LVNative) that only the app's own origin may call. */
public class MainActivity extends Activity {
    private static final int REQ_MEDIA = 11, REQ_NOTIF = 12;
    private static final String READY_CHANNEL = "ready";
    private WebView web;
    private LinearLayout errorBox;
    private TextView errorText;
    private Origins origins;
    private String startUrl;
    private volatile String pageOrigin = "";
    private PermissionRequest pending;
    private String[] pendingGrant;

    // T251 (A.4): logs handed to the page's window.LVLog (lvlog.js), which keeps, redacts and uploads them. UI thread only.
    private static final int LOG_QUEUE_CAP = 200;
    private final ArrayDeque<String> logQueue = new ArrayDeque<String>();      // JS calls waiting for a page that has LVLog
    private boolean pageReady;                // the page showing is of an allowed origin and finished loading without an error
    private boolean pageFailed;               // the main frame of the current load failed (WebView error page or HTTP error page)
    private boolean flushPosted;
    private volatile Uri pageUri;
    private final List<CrashFile.Report> crashReports = new ArrayList<CrashFile.Report>();      // from the previous run
    private final List<CrashFile.Report> crashSending = new ArrayList<CrashFile.Report>();
    private static boolean crashHandlerSet;
    private Watchdog watchdog;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        installCrashHandler(getApplicationContext().getFilesDir());
        crashReports.addAll(CrashFile.read(getFilesDir()));
        watchdog = new Watchdog(getFilesDir());
        watchdog.start();
        SharedPreferences prefs = getSharedPreferences("secondlook", MODE_PRIVATE);
        String savedUrl = prefs.getString("control_url", "");
        startUrl = (savedUrl != null && !savedUrl.trim().isEmpty()) ? savedUrl.trim() : getString(R.string.control_url);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#0b0d10"));
        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#0b0d10"));
        web.setVisibility(View.INVISIBLE);      // the splash (the window background) shows until the first page is ready
        root.addView(web, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        errorBox = new LinearLayout(this);
        errorBox.setOrientation(LinearLayout.VERTICAL);
        errorBox.setGravity(Gravity.CENTER);
        errorBox.setPadding(48, 48, 48, 48);
        errorBox.setBackgroundColor(Color.parseColor("#0b0d10"));
        errorText = new TextView(this);
        errorText.setTextColor(Color.parseColor("#e7eaee"));
        errorText.setTextSize(18);
        errorText.setGravity(Gravity.CENTER);
        Button retry = new Button(this);
        retry.setText("Try again");
        retry.setMinimumHeight(132);
        retry.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { load(); }
        });
        Button changeServer = new Button(this);
        changeServer.setText("Set Server URL");
        changeServer.setMinimumHeight(132);
        changeServer.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { showServerUrlDialog(); }
        });
        errorBox.addView(errorText);
        errorBox.addView(retry);
        errorBox.addView(changeServer);
        errorBox.setVisibility(View.GONE);
        root.addView(errorBox, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        setContentView(root);

        try {
            origins = new Origins(startUrl);
        } catch (IllegalArgumentException e) {
            origins = null;
        }
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setAllowFileAccessFromFileURLs(false);
        s.setAllowUniversalAccessFromFileURLs(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setSupportMultipleWindows(false);
        s.setGeolocationEnabled(false);
        s.setMediaPlaybackRequiresUserGesture(false);      // the alert voice and the ready sound play without another tap
        s.setSafeBrowsingEnabled(true);
        CookieManager cm = CookieManager.getInstance();
        cm.setAcceptCookie(true);
        cm.setAcceptThirdPartyCookies(web, false);
        web.addJavascriptInterface(new Bridge(), "LVNative");      // the only bridge; every call checks the page's origin
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                Uri u = r.getUrl();
                if (origins.allowed(u)) return false;
                if ("https".equals(u.getScheme())) {      // anything else opens in the phone's browser, never inside the app
                    try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (RuntimeException e) { /* no browser */ }
                }
                return true;
            }
            @Override public void onPageStarted(WebView v, String url, android.graphics.Bitmap icon) {
                pageUri = Uri.parse(url);
                pageOrigin = Origins.originOf(pageUri);
                pageReady = false;
                pageFailed = false;
                errorBox.setVisibility(View.GONE);
            }
            @Override public void onPageFinished(WebView v, String url) {
                if (errorBox.getVisibility() != View.VISIBLE) web.setVisibility(View.VISIBLE);
                Uri u = Uri.parse(url);
                // The queue waits for a real page of an allowed origin (it has lvlog.js); a failed load shows no such page.
                if (pageFailed || !origins.allowed(u)) return;
                pageReady = true;
                flushLogs();
                if (origins.isApp(u)) sendCrashReports();
            }
            @Override public void onReceivedError(WebView v, WebResourceRequest r, WebResourceError e) {
                if (!r.isForMainFrame()) return;
                pageFailed = true;
                queuePageError(r.getUrl(), e == null ? 0 : e.getErrorCode(), e == null || e.getDescription() == null ? "" : e.getDescription().toString());
                showError("Cannot reach SecondLook. Check the internet connection.");
            }
            // T247 (C-57): a page of the live system that answers an HTTP error (it does not exist while the system is off: a bookmark,
            // yesterday's link) goes back to the control app, the one address that always exists. An error of the control app itself
            // shows the "Try again" box instead (no reload loop).
            @Override public void onReceivedHttpError(WebView v, WebResourceRequest r, WebResourceResponse resp) {
                if (!r.isForMainFrame() || resp == null || resp.getStatusCode() < 400) return;
                pageFailed = true;
                queuePageError(r.getUrl(), resp.getStatusCode(), resp.getReasonPhrase() == null ? "" : resp.getReasonPhrase());
                if (Origins.originOf(r.getUrl()).equals(Origins.originOf(Uri.parse(startUrl)))) {
                    int code = resp.getStatusCode();
                    if (code >= 500) showError("SecondLook had a problem. Try again in a moment.");
                    // the control app is not on this address any more (e.g. the Modal account was switched): offer Set Server URL
                    else if (code == 404 || code == 410) showError("SecondLook is not at this address any more. Set the server address of your account.");
                    return;
                }
                v.stopLoading();
                v.loadUrl(startUrl);
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(final PermissionRequest req) {
                if (!origins.allowed(req.getOrigin())) { req.deny(); return; }      // camera and microphone: the app's own pages only
                List<String> grant = new ArrayList<String>();
                for (String r : req.getResources()) {
                    if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(r) || PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(r)) grant.add(r);
                }
                if (grant.isEmpty()) { req.deny(); return; }
                pending = req;
                pendingGrant = grant.toArray(new String[0]);
                List<String> need = new ArrayList<String>();
                if (grant.contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE) && checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) need.add(Manifest.permission.CAMERA);
                if (grant.contains(PermissionRequest.RESOURCE_AUDIO_CAPTURE) && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) need.add(Manifest.permission.RECORD_AUDIO);
                if (need.isEmpty()) finishPending(true);
                else requestPermissions(need.toArray(new String[0]), REQ_MEDIA);
            }
            // T251 (A.4): a console message of an allowed page goes to the page's LVLog. Returns false: WebView still writes its own
            // logcat line (readable only over adb, the same as without this handler), which keeps adb debugging as it was.
            @Override public boolean onConsoleMessage(ConsoleMessage m) {
                if (m == null) return false;
                Uri u = pageUri;
                if (u == null || !origins.allowed(u)) return false;
                String level = m.messageLevel() == null ? "LOG" : m.messageLevel().name();
                final String js = "window.LVLog&&LVLog.native(" + JSONObject.quote(level) + "," + JSONObject.quote(logText(m.message()))
                        + "," + JSONObject.quote(CrashFile.clip(CrashFile.stripUrl(m.sourceId()), 300)) + "," + m.lineNumber() + ")";
                runOnUiThread(new Runnable() {
                    @Override public void run() { queueLog(js); }
                });
                return false;
            }
            @Override public void onPermissionRequestCanceled(PermissionRequest req) { if (pending == req) pending = null; }
            @Override public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams p) {
                if (cb != null) cb.onReceiveValue(null);      // no file chooser
                return true;
            }
        });
        if (origins == null || !origins.isConfigured()) {
            showError("Enter your SecondLook control server URL to get started.");
            showServerUrlDialog();
        } else {
            load();
        }
    }

    private void showServerUrlDialog() {
        final EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setHint("Your control app address (starts with https)");
        if (startUrl != null && !startUrl.contains("example.invalid")) {
            input.setText(startUrl);
        }
        new AlertDialog.Builder(this)
            .setTitle("SecondLook Server URL")
            .setMessage("Enter your lv-control HTTPS URL:")
            .setView(input)
            .setPositiveButton("Save & Open", new DialogInterface.OnClickListener() {
                @Override public void onClick(DialogInterface d, int w) {
                    String candidate = input.getText() == null ? "" : input.getText().toString().trim();
                    if (!useServer(candidate)) showError("Please enter a valid server address that starts with https.");
                }
            })
            .setNegativeButton("Cancel", null)
            .show();
    }

    /** Saves `candidate` (an https control address) as this phone's server and opens it; false when it is not a valid address.
     *  The saved address wins over the one built into the app, so a new Modal account is one change away. */
    private boolean useServer(String candidate) {
        Origins next;
        try {
            next = new Origins(candidate);
        } catch (IllegalArgumentException e) {
            next = null;
        }
        if (next == null || !next.isConfigured()) return false;
        getSharedPreferences("secondlook", MODE_PRIVATE).edit().putString("control_url", candidate).apply();
        startUrl = candidate;
        origins = next;
        load();
        return true;
    }

    private void load() {
        if (origins == null || !origins.isConfigured()) {
            showError("Enter your SecondLook control server URL to get started.");
            showServerUrlDialog();
            return;
        }
        errorBox.setVisibility(View.GONE);
        web.loadUrl(startUrl);
    }

    private void showError(String text) {
        errorText.setText(text);
        errorBox.setVisibility(View.VISIBLE);
        web.setVisibility(View.INVISIBLE);
    }

    private void finishPending(boolean ok) {
        if (pending == null) return;
        PermissionRequest r = pending;
        pending = null;
        if (ok) r.grant(pendingGrant); else r.deny();
    }

    @Override public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        if (code == REQ_MEDIA) {
            boolean ok = results.length > 0;
            for (int r : results) ok &= r == PackageManager.PERMISSION_GRANTED;
            finishPending(ok);
        }
    }

    @Override public void onBackPressed() {
        if (web != null && web.canGoBack()) web.goBack(); else finish();
    }

    @Override protected void onNewIntent(Intent i) {
        super.onNewIntent(i);      // a tap on a notification brings the app back as it was
    }

    @Override protected void onDestroy() {
        if (watchdog != null) watchdog.interrupt();
        if (web != null) { web.removeJavascriptInterface("LVNative"); web.destroy(); }
        super.onDestroy();
    }

    // ---- T251 (A.4): logs for the page's LVLog. Only levels, the message text, script addresses without query or fragment, line
    // numbers, page-load error codes and crash stacks; never cookies, page content or a URL query. lvlog.js redacts once more.

    /** A message as handed over: queries removed, at most 300 characters. */
    private static String logText(String s) { return CrashFile.clip(CrashFile.stripQueries(s), 300); }

    /** UI thread. Keeps at most 200 calls (the oldest dropped) and delivers them once a page with LVLog is showing. */
    private void queueLog(String js) {
        while (logQueue.size() >= LOG_QUEUE_CAP) logQueue.pollFirst();
        logQueue.addLast(js);
        if (pageReady && !flushPosted) {
            flushPosted = true;
            web.post(new Runnable() {      // one evaluateJavascript for all the messages of this turn of the UI loop
                @Override public void run() { flushPosted = false; flushLogs(); }
            });
        }
    }

    /** UI thread. */
    private void flushLogs() {
        if (!pageReady || logQueue.isEmpty() || web == null) return;
        StringBuilder js = new StringBuilder();
        while (!logQueue.isEmpty()) js.append(logQueue.pollFirst()).append(';');
        web.evaluateJavascript(js.toString(), null);
    }

    /** UI thread (WebViewClient callbacks). Delivered after the next page of an allowed origin has finished. */
    private void queuePageError(Uri url, int code, String description) {
        String u = url == null ? "" : CrashFile.clip(CrashFile.stripUrl(url.toString()), 300);
        queueLog("window.LVLog&&LVLog.pageError(" + JSONObject.quote(u) + "," + code + "," + JSONObject.quote(logText(description)) + ")");
    }

    /** UI thread, after a page of the control app finished. Rule: a report's file is deleted only when the page answers "true"
     *  (LVLog was there and took it); any other answer keeps the file, tried again at the next page of the control app and at the
     *  next start. A newer report of the same kind written meanwhile is never deleted (deleteIfSame). */
    private void sendCrashReports() {
        for (final CrashFile.Report r : new ArrayList<CrashFile.Report>(crashReports)) {
            if (crashSending.contains(r)) continue;
            crashSending.add(r);
            String js = "window.LVLog?(LVLog.crash(" + JSONObject.quote(r.kind) + "," + JSONObject.quote(r.text) + "),true):false";
            web.evaluateJavascript(js, new ValueCallback<String>() {
                @Override public void onReceiveValue(String value) {
                    crashSending.remove(r);
                    if (!"true".equals(value)) return;
                    crashReports.remove(r);
                    CrashFile.deleteIfSame(getFilesDir(), r.kind, r.text);
                }
            });
        }
    }

    /** Writes an uncaught exception to the crash file, then hands it on to the handler that was there before (the system's,
     *  which ends the process). Set once per process, so a recreated activity does not chain to itself. */
    private static synchronized void installCrashHandler(final File dir) {
        if (crashHandlerSet) return;
        crashHandlerSet = true;
        final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler(new Thread.UncaughtExceptionHandler() {
            @Override public void uncaughtException(Thread t, Throwable e) {
                try {
                    CrashFile.write(dir, "crash", e, System.currentTimeMillis());
                } catch (Throwable ignored) {
                    // the report is lost; the previous handler still runs
                } finally {
                    if (prev != null) prev.uncaughtException(t, e);
                }
            }
        });
    }

    /** ANR watchdog: posts a no-op to the main thread every 5 s; when it has not run 5 s later the main thread is stuck, and its
     *  stack goes to the anr file, once per hang (again only after the main thread has run in between). */
    private static final class Watchdog extends Thread {
        private static final long PERIOD_MS = 5000;
        private final File dir;
        private final Handler main = new Handler(Looper.getMainLooper());
        private volatile boolean ticked = true;
        private final Runnable tick = new Runnable() {
            @Override public void run() { ticked = true; }
        };

        Watchdog(File dir) {
            super("lv-anr-watchdog");
            this.dir = dir;
            setDaemon(true);
        }

        @Override public void run() {
            boolean reported = false;
            while (!isInterrupted()) {
                if (ticked) {
                    ticked = false;
                    main.post(tick);
                }
                try { Thread.sleep(PERIOD_MS); } catch (InterruptedException e) { return; }
                if (ticked) { reported = false; continue; }
                if (reported) continue;
                reported = true;
                Thread ui = Looper.getMainLooper().getThread();
                CrashFile.write(dir, "anr", CrashFile.stackText("main thread blocked for 5 s or more", ui.getStackTrace()), System.currentTimeMillis());
            }
        }
    }

    /** True when the page that is showing is the control app itself (not the live system, not anything else). */
    private boolean fromApp() { return origins != null && pageOrigin.equals(Origins.originOf(Uri.parse(startUrl))); }

    private static String clip(String s, int n) { return s == null ? "" : s.length() > n ? s.substring(0, n) : s; }

    private void askNotifications() {
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, REQ_NOTIF);
        }
    }

    private void notifyReady(String title, String text) {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        NotificationChannel ch = new NotificationChannel(READY_CHANNEL, "Ready", NotificationManager.IMPORTANCE_HIGH);
        ch.enableVibration(true);
        ch.setVibrationPattern(new long[] {0, 200, 100, 200});
        nm.createNotificationChannel(ch);
        Intent open = new Intent(this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent pi = PendingIntent.getActivity(this, 1, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification n = new Notification.Builder(this, READY_CHANNEL).setSmallIcon(R.mipmap.ic_launcher).setContentTitle(title).setContentText(text)
                .setContentIntent(pi).setAutoCancel(true).build();
        nm.notify(3, n);
    }

    private void setWarming(boolean on) {
        Intent svc = new Intent(this, WarmService.class);
        if (!on) { stopService(svc); return; }
        askNotifications();
        try { startForegroundService(svc); } catch (RuntimeException e) { /* the app is not in front: the page keeps polling */ }
    }

    /** What the control page may ask of the phone. Called from a WebView thread; each call checks the page's origin first. */
    private final class Bridge {
        @JavascriptInterface public void notify(final String title, final String text) {
            if (!fromApp()) return;
            runOnUiThread(new Runnable() {
                @Override public void run() { notifyReady(clip(title, 80), clip(text, 200)); }
            });
        }

        @JavascriptInterface public void warming(final boolean on) {
            if (!fromApp()) return;
            runOnUiThread(new Runnable() {
                @Override public void run() { setWarming(on); }
            });
        }

        /** The server address this phone opens (the web app shows it in Settings). */
        @JavascriptInterface public String server() { return fromApp() ? startUrl : ""; }

        /** The web app's "Use it on this phone" after a Setup on another Modal account: an https control address only. */
        @JavascriptInterface public void setServer(final String url) {
            if (!fromApp() || url == null) return;
            final String u = url.trim();
            runOnUiThread(new Runnable() {
                @Override public void run() { if (!useServer(u)) showError("That server address is not valid."); }
            });
        }
    }
}
