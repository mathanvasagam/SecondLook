/* SecondLook spoken output (T208, T210): LVVoice.speak(text) plays the server's voice (GET /api/tts -> WAV) through the page's
   unlocked AudioContext (an <audio> element when there is none); when the fetch fails or takes longer than 2 s the sentence is
   spoken by the browser (speechSynthesis) with the most natural local voice. One sentence plays at a time, at most one waits (a
   newer one replaces it), and a chime may come before each. The voice choice is kept in localStorage.
   T210: the default voice is Thoma (Indic Parler-TTS). With a running AudioContext and a browser that streams fetch bodies, a Thoma
   sentence is read from GET /api/tts_stream (16-bit mono PCM chunks, the rate in X-Sample-Rate) and each chunk is scheduled as it
   arrives, so sound starts after the first chunk; when the stream fails before any sound, the WAV path above takes over. The server
   speaks the sentence with Psi when Thoma is not ready or would take longer than 1.5 s.
   T237: what a page says is decided by its LVSpeech.Announcer (alerts and voice answers only); chime(text) gets the sentence, so the
   announcer chimes before an alert only. The access key is never in a URL: the routes are authenticated by the session cookie. */
(function (root) {
  "use strict";
  // T244 (C-38): TIMEOUT_MS is one deadline over the stream and the WAV attempt together (it was 2 s for each, and a second chime):
  // the server falls back to Psi after 1.5 s (tts.FIRST_AUDIO_S), so 2.5 s leaves the network its share.
  const TIMEOUT_MS = 2500, WATCHDOG_MS = 20000, STORE = "lv-tts-voice", MIN_WAV_MS = 300;
  const PARLER = ["in_thoma"];      // the voices of the streaming route (= tts.PARLER_VOICES)
  const VOICES = [["in_thoma", "Thoma (Indian, man)"], ["hm_psi", "Psi (Indian, man)"], ["hf_alpha", "Alpha (Indian, woman)"], ["af_heart", "Heart (US, woman)"], ["am_michael", "Michael (US, man)"], ["bf_emma", "Emma (UK, woman)"], ["bm_george", "George (UK, man)"]];
  const NATURAL = [/natural/i, /neural/i, /google/i, /enhanced/i, /premium/i, /siri/i];      // the order is the preference

  /* The most natural local voice: English first, then the first of NATURAL that matches the name; en-US, then the browser's default, break ties. */
  function pickLocalVoice(voices) {
    const all = Array.prototype.slice.call(voices || []);
    const en = all.filter((v) => /^en([-_]|$)/i.test(v.lang || ""));
    const pool = en.length ? en : all;
    let best = null, bestKey = null;
    for (const v of pool) {
      let rank = NATURAL.findIndex((re) => re.test(v.name || ""));
      rank = rank < 0 ? NATURAL.length : rank;
      const key = [rank, /^en[-_]us$/i.test(v.lang || "") ? 0 : 1, v.default ? 0 : 1];
      if (bestKey === null || key[0] < bestKey[0] || (key[0] === bestKey[0] && (key[1] < bestKey[1] || (key[1] === bestKey[1] && key[2] < bestKey[2])))) { best = v; bestKey = key; }
    }
    return best;
  }

  function ttsUrl() { return "/api/tts"; }

  function streamUrl() { return "/api/tts_stream"; }

  class Voice {
    /* opts: audioContext() -> the page's AudioContext or null; chime(text) -> ms to wait after a chime (0 = none);
       timeoutMs; fetch / storage / speechSynthesis / SpeechSynthesisUtterance / Audio / URL (the browser's, replaceable in tests). */
    constructor(opts) {
      const o = opts || {};
      this.enabled = !!o.enabled;
      this.audioContext = o.audioContext || (() => null);
      this.chime = o.chime || (() => 0);
      this.timeoutMs = o.timeoutMs || TIMEOUT_MS;
      this.fetch = o.fetch || (root.fetch ? root.fetch.bind(root) : null);
      this.storage = o.storage !== undefined ? o.storage : (() => { try { return root.localStorage; } catch (e) { return null; } })();
      this.synthApi = o.speechSynthesis !== undefined ? o.speechSynthesis : (root.speechSynthesis || null);
      this.Utterance = o.SpeechSynthesisUtterance || root.SpeechSynthesisUtterance || null;
      this.Audio = o.Audio || root.Audio || null;
      this.URL = o.URL || root.URL || null;
      this.stream = o.stream !== undefined ? !!o.stream : !!(root.ReadableStream && root.fetch);      // T210: chunks as they arrive
      this.now = o.now || (() => Date.now());
      // T244 (C-39): a page nobody tapped cannot play sound: speak() says no (the announcer chimes, which is silent too) instead of asking
      // the server for audio nobody hears. gesture() -> true once the page had a user gesture; unlock() (inside a tap) also marks it.
      this.gesture = o.gesture || (() => { const ua = root.navigator && root.navigator.userActivation; return ua ? !!ua.hasBeenActive : true; });
      this.unlocked = false;
      // T251 (T244 left it, C-32): onLock(locked) is told when the page's sound becomes locked (no gesture yet, or play() refused) and
      // when it plays again; the page sends {"type":"sound","locked":...} on its socket, so the server lets another page speak meanwhile.
      this.onLock = o.onLock || null; this.locked = null;
      this.speaking = false; this.pending = null; this.dropped = 0; this.stopCurrent = null; this.epoch = 0;
      this.held = false; this.current = null;      // T235: held = push-to-talk is recording (silent); current = the sentence being spoken
      this.stats = { server: 0, local: 0 };
      let v = null; try { v = this.storage && this.storage.getItem(STORE); } catch (e) { /* none */ }
      this.voice = VOICES.some((x) => x[0] === v) ? v : VOICES[0][0];
    }
    available() { return true; }      // the server voice, else the browser's; a page with neither stays silent after the failed fetch
    setVoice(v) {
      if (!VOICES.some((x) => x[0] === v)) return false;
      this.voice = v;
      try { if (this.storage) this.storage.setItem(STORE, v); } catch (e) { /* private mode */ }
      return true;
    }
    /* Inside a tap (iOS): resume the context and play one silent sample; unlock the browser's speech for the fallback. */
    _setLocked(on) {
      on = !!on;
      if (on === this.locked) return;
      this.locked = on;
      if (this.onLock) { try { this.onLock(on); } catch (e) { /* the page's socket is closed */ } }
    }
    /* Called when the page's socket opens: a page that wants sound but had no gesture yet says so at once (not at its first alert). */
    checkLock() {
      if (this.enabled && !this.canPlay()) this._setLocked(true);
      return this.locked === true;
    }
    unlock() {
      this.unlocked = true;
      if (this.gesture()) this._setLocked(false);      // inside a real tap: sound can play from now on
      try {
        const c = this.audioContext();
        if (c) { if (c.state === "suspended") c.resume(); const s = c.createBufferSource(); s.buffer = c.createBuffer(1, 1, 22050); s.connect(c.destination); s.start(0); }
      } catch (e) { /* none */ }
      try { if (this.synthApi && this.Utterance) this.synthApi.speak(new this.Utterance("")); } catch (e) { /* needs a gesture */ }
    }
    setEnabled(on) {
      this.enabled = !!on;
      if (on) { this.unlock(); return; }
      this.epoch += 1; this.pending = null; this.speaking = false;
      if (this.stopCurrent) { try { this.stopCurrent(); } catch (e) { /* gone */ } this.stopCurrent = null; }
      try { if (this.synthApi) this.synthApi.cancel(); } catch (e) { /* none */ }
    }
    /* T235: while push-to-talk records, the page makes no sound: the page's own voice in the microphone makes the browser's echo canceller
       cut and garble the recording. hold(true) stops the sentence being spoken; it (or a newer one, the queue's rule) is spoken after
       hold(false). */
    hold(on) {
      on = !!on;
      if (on === this.held) return;
      this.held = on;
      if (on) {
        const cur = this.speaking ? this.current : null;
        if (!this.speaking) return;
        this.epoch += 1; this.speaking = false; this.current = null;
        if (this.stopCurrent) { try { this.stopCurrent(); } catch (e) { /* gone */ } this.stopCurrent = null; }
        try { if (this.synthApi) this.synthApi.cancel(); } catch (e) { /* none */ }
        if (cur !== null && this.pending === null) this.pending = cur;
        return;
      }
      if (this.enabled && !this.speaking && this.pending !== null) {
        const n = this.pending;
        this.pending = null; this.speaking = true; this._run(n, this.epoch);
      }
    }
    canPlay() { return this.unlocked || this.gesture(); }
    /* force: the answer to a question this page asked is spoken whatever the sound switch says (C-33); never without a gesture (C-39) */
    speak(text, force) {
      const log = root.LVLog;      // T251: played or blocked, with the sentence's length and hash only
      if ((!this.enabled && !force) || !text || !this.canPlay()) {
        if (log && text && (this.enabled || force)) log.add("speech", { ev: "blocked", text: String(text) });
        if (text && (this.enabled || force) && !this.canPlay()) this._setLocked(true);      // T251: no gesture yet
        return false;
      }
      if (log) log.add("speech", { ev: "play", text: String(text), forced: !!force });
      if (this.held) { if (this.pending !== null) this.dropped += 1; this.pending = String(text); return true; }
      if (!this.speaking) { this.speaking = true; this._run(String(text), this.epoch); return true; }
      if (this.pending !== null) this.dropped += 1;
      this.pending = String(text);
      return true;
    }
    say(text, force) { return this.speak(text, force); }      // the name of the old Speaker (speech.js): the pages' call sites keep working
    async _run(text, epoch) {
      this.current = text;
      try { await this._one(text, epoch); } catch (e) { /* a failed sentence must not stop the queue */ }
      if (epoch !== this.epoch) return;
      this.current = null;
      const n = this.pending;
      this.pending = null;
      if (n !== null) this._run(n, epoch); else this.speaking = false;
    }
    /* T244 (C-38): one chime and one deadline (timeoutMs) for the sentence. The stream first; a stream that timed out goes straight to the
       browser voice; a stream that failed early (an error answer) tries the WAV route in the time that is left. */
    async _one(text, epoch) {
      const end = this.now() + this.timeoutMs;
      if (this._canStream()) {
        const opened = this._openStream(text, this.timeoutMs);      // starts now: the chime plays while the server makes the first chunk
        opened.catch(() => {});
        await this._chimeOnce(text);
        if (epoch !== this.epoch) { opened.then((s) => s.reader.cancel()).catch(() => {}); return; }
        let s = null, timedOut = false;
        try { s = await opened; } catch (e) { s = null; timedOut = !!(e && e.timeout); }
        if (s && epoch === this.epoch) {
          try { await this._playStream(s, epoch); this.stats.server += 1; return; } catch (e) { if (s.played) { this.stats.server += 1; return; } }
        }
        if (epoch !== this.epoch) return;
        const left = end - this.now();
        if (timedOut || left < MIN_WAV_MS) { this.stats.local += 1; await this._local(text); return; }
        await this._wavThenLocal(text, epoch, this._fetchWav(text, left), true);      // no second chime
        return;
      }
      await this._wavThenLocal(text, epoch, this._fetchWav(text, this.timeoutMs));
    }
    async _chimeOnce(text) {
      let gap = 0;
      try { gap = this.chime(text) || 0; } catch (e) { gap = 0; }
      if (gap > 0) await new Promise((r) => setTimeout(r, gap));
    }
    _init(ctl, text) {      // the fetch options: POST JSON body, cookie
      const h = { "Content-Type": "application/json" };
      const o = { method: "POST", credentials: "same-origin", headers: h, body: JSON.stringify({ text: text, voice: this.voice }) };
      if (ctl) o.signal = ctl.signal;
      return o;
    }
    _canStream() {
      const c = this.audioContext();
      return !!(this.stream && this.fetch && PARLER.indexOf(this.voice) >= 0 && c && c.state === "running");
    }
    /* Opens POST /api/tts_stream: resolves with {reader, rate} when the server answered (after the first chunk was made), rejects after timeoutMs. */
    _openStream(text, ms) {
      const ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
      let timer = null;
      const limit = new Promise((_, rej) => { timer = setTimeout(() => { if (ctl) ctl.abort(); const e = new Error("tts timeout"); e.timeout = true; rej(e); }, ms || this.timeoutMs); });
      const get = this.fetch(streamUrl(), this._init(ctl, text))
        .then((r) => {
          const rate = Number(r.headers && r.headers.get ? r.headers.get("X-Sample-Rate") : 0);
          if (!r.ok || !r.body || !r.body.getReader || !(rate > 0)) throw new Error("tts stream " + r.status);
          return { reader: r.body.getReader(), rate, played: false };
        });
      return Promise.race([get, limit]).finally(() => clearTimeout(timer));
    }
    /* Reads the PCM chunks and schedules each one right after the previous; resolves when the last has ended. */
    _playStream(s, epoch) {
      const c = this.audioContext();
      return new Promise((resolve, reject) => {
        let carry = new Uint8Array(0), next = 0, last = null, done = false;
        const sources = [];
        const finish = () => { if (!done) { done = true; clearTimeout(wd); this.stopCurrent = null; resolve(); } };
        const wd = setTimeout(finish, WATCHDOG_MS);
        this.stopCurrent = () => { try { s.reader.cancel(); } catch (e) { /* gone */ } for (const x of sources) { try { x.stop(); } catch (e) { /* ended */ } } finish(); };
        const pump = () => s.reader.read().then(({ done: end, value }) => {
          if (done) return;
          if (epoch !== this.epoch) { try { s.reader.cancel(); } catch (e) { /* gone */ } finish(); return; }
          if (end) { if (last) last.onended = finish; else finish(); return; }
          const b = new Uint8Array(carry.length + value.length); b.set(carry, 0); b.set(value, carry.length);
          const n = b.length - (b.length % 2);
          carry = b.slice(n);
          if (n) {
            const f = new Float32Array(n / 2), dv = new DataView(b.buffer, b.byteOffset, n);
            for (let i = 0; i < f.length; i++) f[i] = dv.getInt16(2 * i, true) / 32768;
            const buf = c.createBuffer(1, f.length, s.rate);
            if (buf.copyToChannel) buf.copyToChannel(f, 0); else buf.getChannelData(0).set(f);
            const src = c.createBufferSource();
            src.buffer = buf; src.connect(c.destination);
            const at = Math.max(c.currentTime + 0.05, next);
            src.start(at); next = at + f.length / s.rate;
            if (!s.played) this._setLocked(false);      // T251: sound plays
            s.played = true; sources.push(src); last = src;
          }
          pump();
        }).catch((e) => { if (s.played) finish(); else { done = true; clearTimeout(wd); this.stopCurrent = null; reject(e); } });
        pump();
      });
    }
    async _wavThenLocal(text, epoch, pre, chimed) {
      const wav = pre || this._fetchWav(text);      // starts now: the chime plays while the server speaks
      wav.catch(() => {});
      if (!chimed) await this._chimeOnce(text);
      if (epoch !== this.epoch) return;
      let data = null;
      try { data = await wav; } catch (e) { data = null; }
      if (epoch !== this.epoch) return;
      if (data) {
        try { await this._play(data, epoch); this.stats.server += 1; return; } catch (e) { /* undecodable or blocked: the browser's voice */ }
      }
      if (epoch !== this.epoch) return;
      this.stats.local += 1;
      await this._local(text);
    }
    /* The WAV bytes (ArrayBuffer), or a rejection after timeoutMs / a failed answer. */
    _fetchWav(text, ms) {
      if (!this.fetch) return Promise.reject(new Error("no fetch"));
      const ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
      let timer = null;
      const limit = new Promise((_, rej) => { timer = setTimeout(() => { if (ctl) ctl.abort(); rej(new Error("tts timeout")); }, ms || this.timeoutMs); });
      const get = this.fetch(ttsUrl(), this._init(ctl, text))
        .then((r) => { if (!r.ok) throw new Error("tts " + r.status); return r.arrayBuffer(); });
      return Promise.race([get, limit]).finally(() => clearTimeout(timer));
    }
    _play(data, epoch) {
      const c = this.audioContext();
      if (c && c.state === "running") return this._playContext(c, data, epoch);
      return this._playElement(data);
    }
    _playContext(c, data, epoch) {
      return new Promise((resolve, reject) => {
        const dec = (b) => {
          if (epoch !== this.epoch) { resolve(); return; }
          const src = c.createBufferSource();
          src.buffer = b; src.connect(c.destination);
          const wd = setTimeout(() => resolve(), WATCHDOG_MS);
          const end = () => { clearTimeout(wd); this.stopCurrent = null; resolve(); };
          src.onended = end;
          this.stopCurrent = () => { try { src.stop(); } catch (e) { /* ended */ } end(); };
          src.start(0);
          this._setLocked(false);      // T251: a running context plays
        };
        try { const p = c.decodeAudioData(data.slice(0), dec, reject); if (p && p.catch) p.catch(reject); } catch (e) { reject(e); }
      });
    }
    _playElement(data) {
      if (!this.Audio || !this.URL) return Promise.reject(new Error("no audio"));
      return new Promise((resolve, reject) => {
        const url = this.URL.createObjectURL(new Blob([data], { type: "audio/wav" }));
        const a = new this.Audio(url);
        let gone = false;
        const free = () => { if (gone) return; gone = true; clearTimeout(wd); this.stopCurrent = null; try { this.URL.revokeObjectURL(url); } catch (e) { /* none */ } };
        const wd = setTimeout(() => end(), WATCHDOG_MS);
        const end = () => { free(); resolve(); };
        const fail = (e) => { free(); reject(e); };      // T244 (C-39): the blob is released on every way out (it leaked on an error and a refused play())
        a.onended = end;
        a.onerror = () => fail(new Error("audio error"));
        this.stopCurrent = () => { try { a.pause(); } catch (e) { /* none */ } end(); };
        let p = null;
        try { p = a.play(); } catch (e) { fail(e); return; }
        // T251: a refused play() (NotAllowedError: no gesture) locks the page's sound; a play that starts unlocks it
        if (p && p.then) p.then(() => this._setLocked(false), (e) => { if (e && e.name === "NotAllowedError") this._setLocked(true); fail(e); });
        else this._setLocked(false);
      });
    }
    /* The browser's voice (fallback): the most natural local voice. Resolves when the sentence ended (or after WATCHDOG_MS). */
    _local(text) {
      if (!this.synthApi || !this.Utterance) return Promise.resolve();
      return new Promise((resolve) => {
        let done = false;
        const end = () => { if (!done) { done = true; clearTimeout(wd); this.stopCurrent = null; resolve(); } };
        const wd = setTimeout(end, WATCHDOG_MS);
        try {
          const u = new this.Utterance(text);
          const v = pickLocalVoice(this.synthApi.getVoices ? this.synthApi.getVoices() : []);
          if (v) { u.voice = v; u.lang = v.lang; } else u.lang = "en-US";
          u.onend = u.onerror = end;
          this.stopCurrent = end;
          this.synthApi.speak(u);
        } catch (e) { end(); }
      });
    }
  }

  /* A <select> of the voices: the choice is kept; after a change the new voice says its name through sample(text) (T237: the page's
     announcer, kind "sample"; without it nothing is said). */
  function bindPicker(select, voice, sample) {
    for (const [id, label] of VOICES) { const o = root.document.createElement("option"); o.value = id; o.textContent = label; select.appendChild(o); }
    select.value = voice.voice;
    select.onchange = () => { if (voice.setVoice(select.value) && sample) sample("This is " + select.options[select.selectedIndex].textContent.split(" ")[0] + "."); };
    return select;
  }

  /* The page's instance: configure() builds it (once); speak() / say() / setEnabled() work on it. */
  let inst = null;
  function configure(opts) { inst = new Voice(opts); return inst; }
  root.LVVoice = {
    VOICES, TIMEOUT_MS, Voice, pickLocalVoice, ttsUrl, bindPicker, configure,
    get instance() { return inst; },
    speak(text, force) { return inst ? inst.speak(text, force) : false; },
  };
})(typeof window !== "undefined" ? window : globalThis);
