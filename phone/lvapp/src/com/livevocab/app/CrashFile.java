package com.livevocab.app;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

/** T251 (A.4): the crash and ANR report of a run, kept in a file until the next start uploads it. Plain Java (no android.*), so the
 *  unit test compiles and runs it with a desktop JDK. A report holds only the exception class names, their messages (cut to 200
 *  characters, URL queries and fragments removed) and the stack frames `at class.method(File:line)`; never page content or cookies.
 *  One file per kind (`<dir>/lvlog/crash.txt`, `<dir>/lvlog/anr.txt`), overwritten by a newer report, at most 8 KB. */
final class CrashFile {
    static final int MAX_BYTES = 8 * 1024;
    static final int MAX_MESSAGE = 200;
    static final int MAX_LINE = 300;
    static final int MAX_CAUSES = 5;
    static final String[] KINDS = {"crash", "anr"};

    /** A URL with a scheme: keep the scheme, host and path, drop `?...` and `#...`. */
    private static final Pattern URL_QUERY = Pattern.compile("(?i)\\b([a-z][a-z0-9+.\\-]*://[^\\s?#]*)[?#]\\S*");
    /** A bare query (`/path?token=abc&x=1`, `?code=123`). */
    private static final Pattern BARE_QUERY = Pattern.compile("\\?[^\\s?#]*=\\S*");

    private CrashFile() {}

    /** One pending report. */
    static final class Report {
        final String kind;
        final String text;
        Report(String kind, String text) { this.kind = kind; this.text = text; }
    }

    static boolean validKind(String kind) {
        for (String k : KINDS) if (k.equals(kind)) return true;
        return false;
    }

    static File dirOf(File base) { return new File(base, "lvlog"); }

    static File fileOf(File base, String kind) { return new File(dirOf(base), kind + ".txt"); }

    /** A URL without its query and fragment (cut at the first `?` or `#`). */
    static String stripUrl(String url) {
        if (url == null) return "";
        int q = url.indexOf('?'), h = url.indexOf('#');
        int cut = q < 0 ? h : h < 0 ? q : Math.min(q, h);
        return cut < 0 ? url : url.substring(0, cut);
    }

    /** Free text with anything that looks like a URL query or fragment removed. */
    static String stripQueries(String s) {
        if (s == null) return "";
        return BARE_QUERY.matcher(URL_QUERY.matcher(s).replaceAll("$1")).replaceAll("");
    }

    static String clip(String s, int n) { return s == null ? "" : s.length() > n ? s.substring(0, n) : s; }

    /** An exception message as stored: queries removed, one line, at most 200 characters. */
    static String cleanMessage(String m) {
        if (m == null) return "";
        return clip(stripQueries(m).replace('\r', ' ').replace('\n', ' ').trim(), MAX_MESSAGE);
    }

    static String frame(StackTraceElement e) {
        String file = e.getFileName() == null ? "Unknown Source" : e.getFileName();
        String where = e.getLineNumber() >= 0 ? file + ":" + e.getLineNumber() : file;
        return "\tat " + e.getClassName() + "." + e.getMethodName() + "(" + where + ")";
    }

    /** The text of a thread's stack (the ANR report: the main thread's frames under a headline). */
    static String stackText(String headline, StackTraceElement[] stack) {
        StringBuilder sb = new StringBuilder(cleanMessage(headline)).append('\n');
        if (stack != null) for (StackTraceElement e : stack) sb.append(frame(e)).append('\n');
        return sb.toString();
    }

    /** The text of an exception and its causes (at most 5). */
    static String throwableText(Throwable t) {
        StringBuilder sb = new StringBuilder();
        Throwable c = t;
        for (int depth = 0; c != null && depth < MAX_CAUSES; depth++) {
            if (depth > 0) sb.append("Caused by: ");
            sb.append(c.getClass().getName());
            String m;
            try { m = cleanMessage(c.getMessage()); } catch (RuntimeException e) { m = ""; }
            if (!m.isEmpty()) sb.append(": ").append(m);
            sb.append('\n');
            for (StackTraceElement e : c.getStackTrace()) sb.append(frame(e)).append('\n');
            if (c.getCause() == c) break;
            c = c.getCause();
        }
        return sb.toString();
    }

    /** Writes the report of an exception. Never throws; false when it could not be written. */
    static boolean write(File base, String kind, Throwable t, long now) {
        String text;
        try { text = throwableText(t); } catch (RuntimeException e) { text = t == null ? "" : t.getClass().getName() + "\n"; }
        return store(base, kind, text, now);
    }

    /** Writes a report given as text (for example `stackText(...)`): queries removed and each line cut to 300 characters. */
    static boolean write(File base, String kind, String trace, long now) {
        StringBuilder sb = new StringBuilder();
        for (String line : stripQueries(trace).split("\n", -1)) {
            if (sb.length() > MAX_BYTES) break;
            sb.append(clip(line.replace("\r", ""), MAX_LINE)).append('\n');
        }
        return store(base, kind, sb.toString(), now);
    }

    private static boolean store(File base, String kind, String body, long now) {
        if (base == null || !validKind(kind)) return false;
        File dir = dirOf(base);
        if (!dir.isDirectory() && !dir.mkdirs()) return false;
        byte[] data = cutUtf8("kind: " + kind + "\ntime: " + now + "\n" + body, MAX_BYTES).getBytes(StandardCharsets.UTF_8);
        File tmp = new File(dir, kind + ".tmp");
        File dst = fileOf(base, kind);
        try (OutputStream o = new FileOutputStream(tmp)) {
            o.write(data);
            o.flush();
        } catch (IOException e) {
            tmp.delete();
            return false;
        }
        if (tmp.renameTo(dst)) return true;
        dst.delete();
        return tmp.renameTo(dst);
    }

    /** The longest prefix of s that is at most maxBytes in UTF-8 (never splits a character). */
    static String cutUtf8(String s, int maxBytes) {
        int bytes = 0;
        for (int i = 0; i < s.length(); ) {
            int cp = s.codePointAt(i);
            int n = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
            if (bytes + n > maxBytes) return s.substring(0, i);
            bytes += n;
            i += Character.charCount(cp);
        }
        return s;
    }

    /** The pending reports (crash first, then anr), files left in place. */
    static List<Report> read(File base) {
        List<Report> out = new ArrayList<Report>();
        if (base == null) return out;
        for (String k : KINDS) {
            File f = fileOf(base, k);
            if (!f.isFile()) continue;
            String text = readText(f);
            if (text != null && !text.isEmpty()) out.add(new Report(k, text));
            else f.delete();      // empty or unreadable: nothing to send
        }
        return out;
    }

    /** Deletes the report of a kind only when it still holds the text that was sent (a newer report of this run is kept). */
    static boolean deleteIfSame(File base, String kind, String text) {
        if (base == null || !validKind(kind)) return false;
        File f = fileOf(base, kind);
        if (!f.isFile()) return true;
        String now = readText(f);
        return now != null && now.equals(text) && f.delete();
    }

    /** The pending reports, each file deleted once read. */
    static List<Report> readAndDelete(File base) {
        List<Report> out = read(base);
        for (Report r : out) fileOf(base, r.kind).delete();
        return out;
    }

    private static String readText(File f) {
        try (InputStream in = new FileInputStream(f)) {
            ByteArrayOutputStream buf = new ByteArrayOutputStream();
            byte[] b = new byte[2048];
            int n;
            while ((n = in.read(b)) > 0 && buf.size() < MAX_BYTES) buf.write(b, 0, n);
            return cutUtf8(new String(buf.toByteArray(), StandardCharsets.UTF_8), MAX_BYTES);
        } catch (IOException e) {
            return null;
        }
    }
}
