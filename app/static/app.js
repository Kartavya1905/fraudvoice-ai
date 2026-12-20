// FraudVoice upload page: converts the chosen audio to 16 kHz mono WAV in the
// browser, uploads it, and shows the result card the server renders.
"use strict";
const $ = (id) => document.getElementById(id);
const MAX_SECONDS = 120;
let status = { live: false };

function showError(msg) { const e = $("error"); e.textContent = msg; e.style.display = msg ? "block" : "none"; }

function setStep(k) {
  let seen = false;
  document.querySelectorAll("#progress li").forEach((li) => {
    if (li.dataset.k === k) { li.className = "on"; seen = true; }
    else li.className = seen ? "" : "done";
  });
}

function encodeWav(samples, rate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function toWav16k(file) {
  const bytes = await file.arrayBuffer();
  const ctx = new AudioContext();
  let decoded;
  try { decoded = await ctx.decodeAudioData(bytes.slice(0)); }
  catch (e) { throw new Error("This file could not be read as audio. Try a WAV or MP3 file."); }
  finally { ctx.close(); }
  if (decoded.duration > MAX_SECONDS) throw new Error("The recording is longer than 2 minutes. Please upload a shorter clip.");
  if (decoded.duration < 0.5) throw new Error("The recording is too short to analyse.");
  const off = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
  const src = off.createBufferSource();
  src.buffer = decoded; src.connect(off.destination); src.start();
  const out = await off.startRendering();
  return encodeWav(out.getChannelData(0), 16000);
}

function begin() {
  showError("");
  $("start").style.display = "none";
  $("result").innerHTML = "";
  $("again").classList.add("hidden");
  $("progress").style.display = "block";
}

function finish(html) {
  $("progress").style.display = "none";
  $("result").innerHTML = html;
  $("again").classList.remove("hidden");
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
  refreshStatus();
}

function reset(msg) {
  $("progress").style.display = "none";
  $("start").style.display = "block";
  $("again").classList.add("hidden");
  showError(msg || "");
}

async function analyzeFile(file) {
  begin();
  setStep("read");
  let wav;
  try { wav = await toWav16k(file); } catch (e) { return reset(e.message); }
  setStep("voice");
  const stt = status.live && $("stt").checked;
  const tts = stt && $("tts").checked;
  const timer = setTimeout(() => setStep(stt ? "words" : "advice"), 900);
  const timer2 = setTimeout(() => setStep("advice"), stt ? 3500 : 1500);
  try {
    const r = await fetch(`/api/analyze?stt=${stt ? 1 : 0}&tts=${tts ? 1 : 0}`, { method: "POST", body: wav });
    const j = await r.json();
    if (!r.ok) return reset(j.error || "Analysis failed.");
    finish(j.html);
  } catch (e) { reset("Could not reach the FraudVoice app. Is it still running?"); }
  finally { clearTimeout(timer); clearTimeout(timer2); }
}

async function analyzeSample(id) {
  begin();
  setStep("voice");
  const t = setTimeout(() => setStep("words"), 600);
  try {
    const r = await fetch(`/api/sample/${encodeURIComponent(id)}`);
    const j = await r.json();
    if (!r.ok) return reset(j.error || "Analysis failed.");
    finish(j.html);
  } catch (e) { reset("Could not reach the FraudVoice app. Is it still running?"); }
  finally { clearTimeout(t); }
}

async function refreshStatus() {
  try { status = await (await fetch("/api/status")).json(); } catch (e) { return; }
  const m = $("mode");
  if (status.live) {
    m.textContent = `Gradium connected · ${status.credits_used} of ${status.credits_budget} credits used`;
    m.className = "mode live";
    $("offNote").textContent = "";
  } else {
    m.textContent = "Offline: nothing leaves this computer";
    m.className = "mode";
    $("stt").disabled = true; $("tts").disabled = true;
    $("sttRow").style.opacity = .55; $("ttsRow").style.opacity = .55;
    $("offNote").textContent = "Gradium transcription is off, so only the voice and the recording quality are checked. " +
      (status.note || "");
  }
  if (status.detector !== "AVAILABLE") showError("The AI-voice detector is not available: " + (status.detector_reason || ""));
}

function initSamples() {
  const box = $("samples");
  (status.samples || []).forEach((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = s.title.replace(/^\d+\s·\s/, "");
    b.addEventListener("click", () => analyzeSample(s.id));
    box.appendChild(b);
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  await refreshStatus();
  initSamples();
  const drop = $("drop"), input = $("file");
  const pick = () => input.click();
  $("choose").addEventListener("click", (e) => { e.stopPropagation(); pick(); });
  drop.addEventListener("click", pick);
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  input.addEventListener("change", () => { if (input.files[0]) analyzeFile(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) analyzeFile(f); });
  $("stt").addEventListener("change", () => { if (!$("stt").checked) $("tts").checked = false; });
  $("tts").addEventListener("change", () => { if ($("tts").checked) $("stt").checked = true; });
  $("againBtn").addEventListener("click", () => { reset(""); $("result").innerHTML = ""; window.scrollTo({ top: 0, behavior: "smooth" }); });
});
