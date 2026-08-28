const statusEl =
  document.getElementById("status");

const startButton =
  document.getElementById("startButton");

const stopButton =
  document.getElementById("stopButton");

const transcriptEl =
  document.getElementById("transcript");

const intentEl =
  document.getElementById("intent");

const keywordsEl =
  document.getElementById("keywords");

const primarySlideEl =
  document.getElementById("primarySlide");

const secondarySlidesEl =
  document.getElementById("secondarySlides");

const latencyEl =
  document.getElementById("latency");


let ws = null;

let mediaStream = null;
let audioContext = null;
let sourceNode = null;
let workletNode = null;

let recording = false;
let stopping = false;

let pcmQueue = [];

// VAD/manualで質問終了を判断した
// ブラウザ側の時刻
let turnEndAtMs = null;


// ============================================================
// VAD SETTINGS
// ============================================================

const VAD_RMS_THRESHOLD = 0.010;

// この時間以上voiceが続いたら
// 「本当に発話開始した」とみなす
const VAD_MIN_VOICE_MS = 200;

// 発話開始後、この時間以上silenceが続いたら
// 質問終了
const VAD_SILENCE_MS = 700;

// 録音開始直後の誤終了防止
const VAD_MIN_LISTEN_MS = 800;

// PCM chunkは100ms
const VAD_FRAME_MS = 100;


// ============================================================
// VAD STATE
// ============================================================

let vadSpeechStarted = false;

let vadVoiceMs = 0;
let vadSilenceMs = 0;

let vadStartedAt = null;


// ============================================================
// RESAMPLER
// ============================================================

class StreamingResampler {
  constructor(
    sourceRate,
    targetRate = 16000
  ) {
    this.sourceRate = sourceRate;
    this.targetRate = targetRate;

    this.ratio =
      sourceRate / targetRate;

    this.buffer =
      new Float32Array(0);

    this.position = 0;
  }

  process(input) {
    const merged =
      new Float32Array(
        this.buffer.length +
        input.length
      );

    merged.set(
      this.buffer,
      0
    );

    merged.set(
      input,
      this.buffer.length
    );

    this.buffer = merged;

    const output = [];

    while (
      this.position + 1 <
      this.buffer.length
    ) {
      const index =
        Math.floor(this.position);

      const frac =
        this.position - index;

      const s0 =
        this.buffer[index];

      const s1 =
        this.buffer[index + 1];

      const sample =
        s0 + (s1 - s0) * frac;

      output.push(sample);

      this.position +=
        this.ratio;
    }

    const consumed =
      Math.floor(this.position);

    if (consumed > 0) {
      this.buffer =
        this.buffer.slice(
          consumed
        );

      this.position -=
        consumed;
    }

    return output;
  }
}


let resampler = null;


// ============================================================
// PCM HELPERS
// ============================================================

function floatToInt16(sample) {
  const clipped =
    Math.max(
      -1,
      Math.min(1, sample)
    );

  return clipped < 0
    ? clipped * 0x8000
    : clipped * 0x7fff;
}


function calculateRMS(samples) {
  if (!samples.length) {
    return 0;
  }

  let sum = 0;

  for (const sample of samples) {
    sum += sample * sample;
  }

  return Math.sqrt(
    sum / samples.length
  );
}


// ============================================================
// VAD
// ============================================================

function resetVAD() {
  vadSpeechStarted = false;

  vadVoiceMs = 0;
  vadSilenceMs = 0;

  vadStartedAt =
    performance.now();
}


function processVAD(floatSamples) {
  if (
    !recording ||
    stopping
  ) {
    return;
  }

  const rms =
    calculateRMS(floatSamples);

  const isVoice =
    rms >= VAD_RMS_THRESHOLD;

  const listenedMs =
    vadStartedAt == null
      ? 0
      : performance.now()
        - vadStartedAt;


  //
  // ----------------------------------------------------------
  // Before confirmed speech start
  // ----------------------------------------------------------
  //

  if (!vadSpeechStarted) {

    if (isVoice) {
      vadVoiceMs +=
        VAD_FRAME_MS;

      if (
        vadVoiceMs >=
        VAD_MIN_VOICE_MS
      ) {
        vadSpeechStarted = true;
        vadSilenceMs = 0;

        setStatus(
          "Speech detected — listening..."
        );

        console.log(
          "[VAD] speech_start",
          {
            rms,
            voice_ms:
              vadVoiceMs
          }
        );
      }
    }

    else {
      //
      // voiceが連続していなければ
      // 発話開始候補をリセット
      //
      vadVoiceMs = 0;
    }

    return;
  }


  //
  // ----------------------------------------------------------
  // After confirmed speech start
  // ----------------------------------------------------------
  //

  if (isVoice) {

    vadSilenceMs = 0;

    return;
  }


  vadSilenceMs +=
    VAD_FRAME_MS;


  //
  // minimum listen timeを超えていて、
  // かつsilenceが規定時間続いたら自動終了
  //
  if (
    listenedMs >=
      VAD_MIN_LISTEN_MS
    &&
    vadSilenceMs >=
      VAD_SILENCE_MS
  ) {
    console.log(
      "[VAD] speech_end",
      {
        rms,
        silence_ms:
          vadSilenceMs,
        listened_ms:
          listenedMs
      }
    );

    stopRecording("vad");
  }
}


// ============================================================
// PCM QUEUE
// ============================================================

function queuePCM(floatSamples) {
  for (
    const sample
    of floatSamples
  ) {
    pcmQueue.push(sample);
  }

  //
  // 100ms @ 16kHz
  // = 1600 samples
  //
  while (
    pcmQueue.length >= 1600
  ) {
    const floatChunk =
      pcmQueue.splice(
        0,
        1600
      );

    //
    // VADはFloat PCMに対して実施
    //
    processVAD(
      floatChunk
    );

    //
    // GeminiへはPCM16として送る
    //
    sendPCMChunk(
      floatChunk
    );
  }
}


function sendPCMChunk(floatSamples) {
  if (
    !ws ||
    ws.readyState !==
      WebSocket.OPEN
  ) {
    return;
  }

  const pcm =
    new Int16Array(
      floatSamples.length
    );

  for (
    let i = 0;
    i < floatSamples.length;
    i++
  ) {
    pcm[i] =
      floatToInt16(
        floatSamples[i]
      );
  }

  ws.send(
    pcm.buffer
  );
}


function flushPCM() {
  if (
    pcmQueue.length === 0
  ) {
    return;
  }

  const remaining =
    pcmQueue;

  pcmQueue = [];

  sendPCMChunk(
    remaining
  );
}


// ============================================================
// UI
// ============================================================

function setStatus(message) {
  statusEl.textContent =
    message;
}


function resetResult() {
  transcriptEl.textContent =
    "-";

  intentEl.textContent =
    "-";

  keywordsEl.textContent =
    "-";

  primarySlideEl.textContent =
    "-";

  secondarySlidesEl.textContent =
    "-";

  latencyEl.textContent =
    "-";
}


function renderAnalysis(data) {
  const result =
    data.result;

  intentEl.textContent =
    result.intent ?? "-";

  keywordsEl.innerHTML =
    "";

  for (
    const keyword
    of result.keywords || []
  ) {
    const span =
      document.createElement(
        "span"
      );

    span.textContent =
      keyword;

    keywordsEl.appendChild(
      span
    );
  }

  primarySlideEl.textContent =
    result.primary_slide
      ?? "NONE";

  const secondary =
    result.secondary_slides
    || [];

  secondarySlidesEl.textContent =
    secondary.length
      ? secondary.join(", ")
      : "-";

  let clientLatencyS = null;

  if (turnEndAtMs != null) {
    clientLatencyS =
      (
        performance.now()
        - turnEndAtMs
      ) / 1000;
  }

  //
  // UIではブラウザ実測を優先。
  //
  // server latencyはdiagnostic用のfallback。
  // 自動VAD時にserver側 audio_end_at=Noneでも
  // client側なら確実に測定できる。
  //
  const latencyS =
    clientLatencyS != null
      ? clientLatencyS
      : data.latency_s;

  latencyEl.textContent =
    latencyS != null
      ? `${latencyS.toFixed(3)} s`
      : "-";

  console.log(
    "[PERF][analysis_received]",
    {
      client_latency_s:
        clientLatencyS,
      server_latency_s:
        data.latency_s
    }
  );
}


// ============================================================
// AUDIO PIPELINE
// ============================================================

async function createAudioPipeline() {
  mediaStream =
    await navigator.mediaDevices
      .getUserMedia({
        audio: {
          channelCount: 1,

          echoCancellation:
            true,

          noiseSuppression:
            true,

          autoGainControl:
            true,
        },
      });


  audioContext =
    new AudioContext();


  resampler =
    new StreamingResampler(
      audioContext.sampleRate,
      16000
    );


  const workletCode = `
    class MirrorHackProcessor
      extends AudioWorkletProcessor {

      process(inputs) {

        const input =
          inputs[0];

        if (
          input &&
          input[0]
        ) {
          const copy =
            new Float32Array(
              input[0]
            );

          this.port.postMessage(
            copy,
            [copy.buffer]
          );
        }

        return true;
      }
    }

    registerProcessor(
      "mirror-hack-processor",
      MirrorHackProcessor
    );
  `;


  const blob =
    new Blob(
      [workletCode],
      {
        type:
          "application/javascript"
      }
    );


  const url =
    URL.createObjectURL(
      blob
    );


  await audioContext
    .audioWorklet
    .addModule(url);


  URL.revokeObjectURL(
    url
  );


  sourceNode =
    audioContext
      .createMediaStreamSource(
        mediaStream
      );


  workletNode =
    new AudioWorkletNode(
      audioContext,
      "mirror-hack-processor"
    );


  workletNode.port.onmessage =
    (event) => {

      if (
        !recording ||
        stopping
      ) {
        return;
      }

      const input =
        event.data;

      const samples =
        resampler.process(
          input
        );

      queuePCM(
        samples
      );
    };


  sourceNode.connect(
    workletNode
  );


  //
  // Workletを動作させるが
  // マイク音はスピーカーへ出さない
  //
  const muteGain =
    audioContext.createGain();


  muteGain.gain.value =
    0;


  workletNode.connect(
    muteGain
  );


  muteGain.connect(
    audioContext.destination
  );
}


// ============================================================
// TURN START
// ============================================================

async function startRecording() {

  if (
    recording ||
    stopping
  ) {
    return;
  }


  resetResult();

  pcmQueue = [];

  // 前ターンの計測値を破棄
  turnEndAtMs = null;

  resetVAD();


  if (!audioContext) {
    await createAudioPipeline();
  }


  if (
    audioContext.state ===
    "suspended"
  ) {
    await audioContext.resume();
  }


  recording = true;
  stopping = false;


  ws.send(
    JSON.stringify({
      type: "turn_start"
    })
  );


  startButton.disabled =
    true;

  stopButton.disabled =
    false;


  setStatus(
    "Listening — waiting for speech..."
  );


  console.log(
    "[VAD] turn_start",
    {
      threshold:
        VAD_RMS_THRESHOLD,

      min_voice_ms:
        VAD_MIN_VOICE_MS,

      silence_ms:
        VAD_SILENCE_MS,

      min_listen_ms:
        VAD_MIN_LISTEN_MS
    }
  );
}


// ============================================================
// TURN END
// ============================================================

async function stopRecording(
  reason = "manual"
) {

  //
  // 自動VADと手動ボタンが
  // 同時にaudio_endを送らないためのguard
  //
  if (
    !recording ||
    stopping
  ) {
    return;
  }


  //
  // 最重要：
  // VAD終了判定または手動終了ボタンを
  // 押した「その瞬間」を記録する。
  //
  turnEndAtMs = performance.now();

  stopping = true;
  recording = false;


  console.log(
    "[PERF][turn_end]",
    {
      reason,
      turn_end_at_ms: turnEndAtMs
    }
  );


  if (reason === "vad") {
    setStatus(
      "Silence detected — analyzing..."
    );
  }

  else {
    setStatus(
      "Manual end — analyzing..."
    );
  }


  //
  // Workletから既に送出済みの
  // messageを少し待つ
  //
  await new Promise(
    resolve =>
      setTimeout(
        resolve,
        100
      )
  );


  flushPCM();


  if (
    ws &&
    ws.readyState ===
      WebSocket.OPEN
  ) {
    ws.send(
      JSON.stringify({
        type: "audio_end",
        reason
      })
    );
  }


  stopButton.disabled =
    true;


  //
  // result到着まで再スタートさせない
  //
}


// ============================================================
// WEBSOCKET
// ============================================================

function connectWebSocket() {

  const protocol =
    location.protocol ===
      "https:"
      ? "wss"
      : "ws";


  ws =
    new WebSocket(
      `${protocol}://${location.host}/ws`
    );


  ws.binaryType =
    "arraybuffer";


  ws.onopen = () => {

    setStatus(
      "Connected. Loading pitch deck..."
    );
  };


  ws.onmessage =
    (event) => {

      const data =
        JSON.parse(
          event.data
        );


      if (
        data.type ===
        "status"
      ) {
        setStatus(
          data.message
        );
      }


      else if (
        data.type ===
        "preload"
      ) {
        setStatus(
          `Loading slides: ` +
          `${data.slide}/` +
          `${data.total}`
        );
      }


      else if (
        data.type ===
        "ready"
      ) {
        setStatus(
          `Ready — ` +
          `${data.slide_count} ` +
          `slides loaded ` +
          `(${data.preload_s}s)`
        );

        startButton.disabled =
          false;
      }


      else if (
        data.type ===
        "transcript"
      ) {
        transcriptEl.textContent +=
          data.text;

        transcriptEl.textContent =
          transcriptEl
            .textContent
            .replace(
              /^-/,
              ""
            );
      }


      else if (
        data.type ===
        "analysis"
      ) {

        renderAnalysis(
          data
        );

        setStatus(
          "Result ready."
        );

        stopping = false;

        startButton.disabled =
          false;

        stopButton.disabled =
          true;
      }


      else if (
        data.type ===
        "turn_complete"
      ) {

        stopping = false;

        startButton.disabled =
          false;
      }


      else if (
        data.type ===
        "error"
      ) {

        setStatus(
          `ERROR: ${data.message}`
        );

        console.error(
          data.message
        );

        stopping = false;

        recording = false;

        startButton.disabled =
          false;

        stopButton.disabled =
          true;
      }
    };


  ws.onclose = () => {

    setStatus(
      "WebSocket disconnected."
    );

    recording = false;
    stopping = false;

    startButton.disabled =
      true;

    stopButton.disabled =
      true;
  };


  ws.onerror =
    (event) => {

      console.error(
        "WebSocket error",
        event
      );
    };
}


// ============================================================
// BUTTONS
// ============================================================

startButton.addEventListener(
  "click",

  async () => {

    try {

      await startRecording();

    }

    catch (error) {

      console.error(
        error
      );

      setStatus(
        `Microphone error: ` +
        `${error.message}`
      );
    }
  }
);


stopButton.addEventListener(
  "click",

  async () => {

    await stopRecording(
      "manual"
    );
  }
);


// ============================================================
// START
// ============================================================

connectWebSocket();