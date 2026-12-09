package com.livevocab.app;

import android.net.Uri;

/** Which addresses the app trusts: the control service itself (the app's own origin), and the live system of the same
 *  Modal workspace that it hands over to (host `<workspace>--...modal.run`). HTTPS only. Everything else is not trusted. */
final class Origins {
    private final String host;
    private final int port;
    private final String workspacePrefix;      // "<workspace>--" for a Modal address, else null (then only the exact host)

    Origins(String url) {
        Uri u = Uri.parse(url);
        if (!"https".equals(u.getScheme()) || u.getHost() == null) throw new IllegalArgumentException("the control URL must be https");
        host = u.getHost().toLowerCase();
        port = norm(u);
        int i = host.indexOf("--");
        workspacePrefix = host.endsWith(".modal.run") && i > 0 ? host.substring(0, i + 2) : null;
    }

    private static int norm(Uri u) { return u.getPort() == -1 ? 443 : u.getPort(); }

    boolean isConfigured() { return !host.endsWith(".invalid"); }

    /** The app's own origin: scheme, host and port equal to the control URL. */
    boolean isApp(Uri u) {
        return u != null && "https".equals(u.getScheme()) && u.getHost() != null && host.equals(u.getHost().toLowerCase()) && port == norm(u);
    }

    /** The app's origin or the live system of the same workspace. */
    boolean allowed(Uri u) {
        if (isApp(u)) return true;
        if (u == null || workspacePrefix == null || !"https".equals(u.getScheme()) || u.getHost() == null || norm(u) != 443) return false;
        String h = u.getHost().toLowerCase();
        return h.startsWith(workspacePrefix) && h.endsWith(".modal.run");
    }

    static String originOf(Uri u) {
        return u == null || u.getHost() == null ? "" : u.getScheme() + "://" + u.getHost().toLowerCase() + ":" + norm(u);
    }
}
