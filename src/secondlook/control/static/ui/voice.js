// Speaking a rule or a question: the voice sheet records one utterance (MediaRecorder), sends it on the events socket as a "speech"
// message, and shows the server's transcript; "Use these words" hands the text back. Offered only when the live state says speech
// recognition is on (state.stt).
import { voiceSheet } from "./components/composer.js";

let seq = 1;
const MIMES = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg", "audio/mp4"];

export const voiceAvailable = (ctx) => !!(ctx.store.get().state?.stt && navigator.mediaDevices && window.MediaRecorder);

export async function speak(ctx, onText) {
  let rec = null, stream = null, t0 = 0, chunks = [], unsub = null, sheet = null, text = "", closed = false;
  const show = (state) => {
    const next = voiceSheet({
      state, transcript: text,
      onStop: () => { if (rec && rec.state === "recording") rec.stop(); },
      onUse: () => { sheet.close(); onText(text); },
      onRetry: () => { sheet.close(); speak(ctx, onText); },
    });
    if (sheet) sheet.replaceWith(next);
    next.present();
    next.addEventListener("close", () => { if (next === sheet) cleanup(); }, { once: true });
    sheet = next;
  };
  const cleanup = () => {
    closed = true;
    if (unsub) unsub();
    if (rec && rec.state === "recording") rec.stop();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (sheet) sheet.remove();
  };
  show("listening");
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) { show("blocked"); return; }
  if (closed) { cleanup(); return; }
  const mime = MIMES.find((m) => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(m)) || "";
  rec = new MediaRecorder(stream, mime ? { mimeType: mime } : {});
  rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  rec.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    if (closed) return;
    const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
    const mySeq = seq++;
    text = "Working out the words…";
    show("hearing");
    unsub = ctx.store.subscribe((st) => {
      const m = st.transcript;
      if (!m || m.seq !== mySeq) return;
      unsub(); unsub = null;
      text = m.text || m.error || "Nothing was heard. Try again.";
      show(m.text ? "done" : "error");
    }, ["transcript"]);
    const ev = ctx.events();
    if (!ev || !ev.sendSpeech(mySeq, rec.mimeType || "audio/webm", Date.now() - t0, blob)) { text = "Not connected. Typing works too."; show("error"); }
  };
  t0 = Date.now();
  rec.start();
  setTimeout(() => { if (rec.state === "recording") rec.stop(); }, 15000);
}
