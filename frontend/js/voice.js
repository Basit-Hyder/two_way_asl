/* =========================================================================
   voice.js - browser speech input (Web Speech API) and speech output.

   Feature A uses  speech-to-text  so the user can SPEAK an English sentence.
   Feature B uses  text-to-speech  so the recognized sign is SPOKEN aloud.

   Both features degrade gracefully: if the browser does not support them the
   UI shows a clear message and everything else still works (typing instead of
   speaking, reading the text instead of hearing it).
   ========================================================================= */

window.Voice = (function () {
  "use strict";

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const speechSupported = Boolean(SpeechRecognition);
  const ttsSupported = "speechSynthesis" in window;

  let recognizer = null;
  let listening = false;
  let chosenVoice = null;
  let activeOpts = null;   // handlers of the session that owns `recognizer`
  let session = 0;         // bumped to invalidate handlers of dead sessions

  /* ---------------------------------------------------------------- utils */
  function friendlyError(code) {
    const map = {
      "not-allowed": "Microphone permission was denied. Allow the microphone and try again.",
      "service-not-allowed": "Speech recognition service is blocked. You can type instead.",
      "network": "The speech recognition service could not be reached. " +
                 "Chrome only allows it on localhost or HTTPS - open the app at " +
                 "http://localhost:8000 if you are using a plain http:// address.",
      "no-speech": "I did not hear any speech. Click the microphone and speak again.",
      "audio-capture": "No microphone was found. Check your input device.",
      "aborted": "Speech recognition stopped.",
    };
    return map[code] || ("Speech recognition failed (" + code + "). You can type instead.");
  }

  /** Chrome/Edge expose the Web Speech API only in secure contexts. */
  function insecureMessage() {
    return "Speech recognition needs a secure page. Open the app at " +
           "http://localhost:8000 (or over HTTPS) and click the microphone again. " +
           "You can type the sentence instead.";
  }

  /* ------------------------------------------------- pick a natural voice */
  function pickVoice() {
    if (!ttsSupported) return null;
    const voices = window.speechSynthesis.getVoices();
    if (!voices.length) return null;
    // Prefer an English voice, ideally US/GB, preferably a natural "Google" or "Microsoft" one.
    const english = voices.filter(v => /^en(-|_)?/i.test(v.lang));
    const preferred =
      english.find(v => /natural|neural/i.test(v.name)) ||
      english.find(v => /google|zira|aria|jenny|david/i.test(v.name)) ||
      english[0] ||
      voices[0];
    chosenVoice = preferred;
    return preferred;
  }

  // Voices load asynchronously in Chrome.
  if (ttsSupported) {
    window.speechSynthesis.onvoiceschanged = pickVoice;
    pickVoice();
  }

  /* ================================================================ SPEECH -> TEXT */
  /**
   * Start listening once.
   *  opts.onInterim(text)  - live partial transcript (optional)
   *  opts.onFinal(text)    - final transcript for this utterance
   *  opts.onEnd()          - listening session finished
   *  opts.onError(msg)     - human readable problem
   */
  function startListening(opts) {
    opts = opts || {};
    if (!speechSupported) {
      opts.onError && opts.onError(
        "Speech recognition is not available in this browser. " +
        "Use Google Chrome or Microsoft Edge, or type the sentence instead.");
      return false;
    }
    if (!window.isSecureContext) {
      opts.onError && opts.onError(insecureMessage());
      return false;
    }
    // Re-entry: a session is still marked active (its onEnd never fired, or a
    // second caller wants different handlers). Drop the old session FIRST so
    // its late onEnd/onerror cannot clobber the new caller's UI, then start
    // fresh with the new handlers instead of silently ignoring them.
    if (listening) {
      session++;
      listening = false;
      if (recognizer) { try { recognizer.stop(); } catch (e) { /* dead */ } }
    }
    const mySession = ++session;
    activeOpts = opts;

    try {
      recognizer = new SpeechRecognition();
    } catch (err) {
      opts.onError && opts.onError("Could not start speech recognition: " + err.message);
      return false;
    }

    recognizer.lang = "en-US";
    recognizer.continuous = false;      // one utterance at a time
    recognizer.interimResults = true;
    recognizer.maxAlternatives = 1;

    recognizer.onresult = function (event) {
      if (mySession !== session) return;    // stale session
      let interim = "";
      let finalText = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const r = event.results[i];
        if (r.isFinal) finalText += r[0].transcript;
        else interim += r[0].transcript;
      }
      if (interim && activeOpts.onInterim) activeOpts.onInterim(interim);
      if (finalText && activeOpts.onFinal) activeOpts.onFinal(finalText.trim());
    };

    recognizer.onerror = function (event) {
      if (mySession !== session) return;    // stale session
      listening = false;
      if (activeOpts.onError) activeOpts.onError(friendlyError(event.error));
    };

    recognizer.onend = function () {
      if (mySession !== session) return;    // stale session
      listening = false;
      if (activeOpts.onEnd) activeOpts.onEnd();
    };

    try {
      recognizer.start();
      listening = true;
      return true;
    } catch (err) {
      opts.onError && opts.onError("Could not start speech recognition: " + err.message);
      return false;
    }
  }

  function stopListening() {
    if (recognizer && listening) {
      try { recognizer.stop(); } catch (e) { /* already stopped */ }
    }
    listening = false;
  }

  function isListening() { return listening; }

  /* ================================================================ TEXT -> SPEECH */
  /* ---------------------------------------------------------- TTS chunks */
  let speakToken = 0;   // invalidates an in-flight chunk queue on cancel()

  /**
   * Split text into <=max character pieces so Chrome never hits its
   * ~15 second utterance cutoff (long sentences otherwise stop mid-word).
   * Cuts prefer sentence ends, then any punctuation, then word boundaries.
   */
  function splitForTTS(text, max) {
    max = max || 140;
    const out = [];
    let rest = String(text).trim();
    while (rest.length > max) {
      let cut = -1;
      for (const sep of [". ", "! ", "? ", "; ", ", ", " "]) {
        const i = rest.lastIndexOf(sep, max);
        if (i > max * 0.4) { cut = i + sep.length; break; }
      }
      if (cut < 0) cut = max;              // no good boundary - hard cut
      out.push(rest.slice(0, cut).trim());
      rest = rest.slice(cut).trim();
    }
    if (rest) out.push(rest);
    return out;
  }

  /**
   * Speak `text` through the computer speakers (queued in short chunks so
   * Chrome's ~15 s utterance limit never truncates a long sentence).
   *  opts.rate   - speed multiplier (default 1)
   *  opts.onEnd  - called when speech finishes (after the LAST chunk)
   *  opts.onError- called if TTS is unavailable or playback fails
   * Returns true if speech started.
   */
  function speak(text, opts) {
    opts = opts || {};
    if (!ttsSupported) {
      opts.onError && opts.onError("Text-to-speech is not supported in this browser.");
      return false;
    }
    if (!text) return false;

    try {
      window.speechSynthesis.cancel();          // stop anything still speaking
      const myToken = ++speakToken;
      const chunks = splitForTTS(text);
      let idx = 0;

      const speakNext = function () {
        if (myToken !== speakToken) return;         // cancelled / superseded
        if (idx >= chunks.length) { opts.onEnd && opts.onEnd(); return; }
        const piece = chunks[idx++];
        const utter = new SpeechSynthesisUtterance(piece);
        if (!chosenVoice) pickVoice();
        if (chosenVoice) utter.voice = chosenVoice;
        utter.lang = (chosenVoice && chosenVoice.lang) || "en-US";
        utter.rate = opts.rate || 1;
        utter.pitch = 1;

        // Watchdog: Chrome can silently drop an utterance (neither onend nor
        // onerror ever fires). Without this the chunk chain dies and the UI
        // stays "Speaking..." forever; with it we nudge and move on.
        let settled = false;
        let watch = 0;
        const settle = function (fn) {
          if (settled) return;
          settled = true;
          clearTimeout(watch);
          fn();
        };
        watch = setTimeout(function () {
          if (myToken !== speakToken || settled) return;
          try { window.speechSynthesis.resume(); } catch (e) { /* ignore */ }
          settle(function () { speakNext(); });
        }, 8000 + piece.length * 90);   // generous even at slow rates

        utter.onend = function () {
          if (myToken !== speakToken) return;
          settle(function () {
            // Chrome occasionally stalls between queued chunks - nudge it.
            if (idx < chunks.length) {
              try { window.speechSynthesis.resume(); } catch (e) { /* ignore */ }
            }
            speakNext();
          });
        };
        utter.onerror = function (e) {
          if (myToken !== speakToken) {           // our own cancel / supersession
            settled = true;
            clearTimeout(watch);
            return;
          }
          if (e.error === "interrupted" || e.error === "canceled") {
            // Externally stopped (not our cancel): unstick the status line.
            settle(function () {
              opts.onError && opts.onError("Speech playback was interrupted.");
            });
            return;
          }
          settle(function () {
            opts.onError && opts.onError("Speech playback failed (" + e.error + ").");
          });
        };
        try {
          window.speechSynthesis.speak(utter);
        } catch (e) {
          settle(function () {
            opts.onError && opts.onError("Speech playback failed.");
          });
        }
      };

      // Chrome's cancel()+immediate speak() race can drop the first
      // utterance entirely - start on the next tick so cancel settles.
      setTimeout(speakNext, 60);
      return true;
    } catch (err) {
      opts.onError && opts.onError("Speech playback failed: " + err.message);
      return false;
    }
  }

  function stopSpeaking() {
    if (ttsSupported) window.speechSynthesis.cancel();
    speakToken++;                            // kill any queued chunk chain
  }

  /** Turn a gloss like "thank-you" / "school" into a speakable sentence. */
  function glossToSpeech(gloss) {
    if (!gloss) return "";
    const words = String(gloss).replace(/[-_]+/g, " ").trim();
    return words.charAt(0).toUpperCase() + words.slice(1).toLowerCase() + ".";
  }

  return {
    speechSupported,
    ttsSupported,
    startListening,
    stopListening,
    isListening,
    speak,
    stopSpeaking,
    splitForTTS,
    glossToSpeech,
    get voiceName() { return chosenVoice ? chosenVoice.name : null; },
  };
})();
