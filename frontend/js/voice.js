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

  /* ---------------------------------------------------------------- utils */
  function friendlyError(code) {
    const map = {
      "not-allowed": "Microphone permission was denied. Allow the microphone and try again.",
      "service-not-allowed": "Speech recognition service is blocked. You can type instead.",
      "network": "The speech recognition service could not be reached (network error).",
      "no-speech": "I did not hear any speech. Click the microphone and speak again.",
      "audio-capture": "No microphone was found. Check your input device.",
      "aborted": "Speech recognition stopped.",
    };
    return map[code] || ("Speech recognition failed (" + code + "). You can type instead.");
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
    if (!speechSupported) {
      opts.onError && opts.onError(
        "Speech recognition is not available in this browser. " +
        "Use Google Chrome or Microsoft Edge, or type the sentence instead.");
      return false;
    }
    if (listening) return true;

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
      let interim = "";
      let finalText = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const r = event.results[i];
        if (r.isFinal) finalText += r[0].transcript;
        else interim += r[0].transcript;
      }
      if (interim && opts.onInterim) opts.onInterim(interim);
      if (finalText && opts.onFinal) opts.onFinal(finalText.trim());
    };

    recognizer.onerror = function (event) {
      listening = false;
      if (opts.onError) opts.onError(friendlyError(event.error));
    };

    recognizer.onend = function () {
      listening = false;
      if (opts.onEnd) opts.onEnd();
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
  /**
   * Speak `text` through the computer speakers.
   *  opts.rate   - speed multiplier (default 1)
   *  opts.onEnd  - called when speech finishes
   *  opts.onError- called when TTS is unavailable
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
      const utter = new SpeechSynthesisUtterance(text);
      if (!chosenVoice) pickVoice();
      if (chosenVoice) utter.voice = chosenVoice;
      utter.lang = (chosenVoice && chosenVoice.lang) || "en-US";
      utter.rate = opts.rate || 1;
      utter.pitch = 1;
      utter.onend = function () { opts.onEnd && opts.onEnd(); };
      utter.onerror = function (e) {
        if (e.error !== "interrupted" && e.error !== "canceled") {
          opts.onError && opts.onError("Speech playback failed (" + e.error + ").");
        }
      };
      window.speechSynthesis.speak(utter);
      return true;
    } catch (err) {
      opts.onError && opts.onError("Speech playback failed: " + err.message);
      return false;
    }
  }

  function stopSpeaking() {
    if (ttsSupported) window.speechSynthesis.cancel();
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
    glossToSpeech,
    get voiceName() { return chosenVoice ? chosenVoice.name : null; },
  };
})();
