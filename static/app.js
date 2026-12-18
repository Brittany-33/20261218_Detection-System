import { FilesetResolver, HandLandmarker, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { extractExpressionFeatures, classifyExpressionFeatures } from "/static/expression.mjs";

const video = document.querySelector("#camera-video");
const canvas = document.querySelector("#landmark-canvas");
const ctx = canvas.getContext("2d");
const cameraFrame = document.querySelector("#camera-frame");
const cameraPlaceholder = document.querySelector("#camera-placeholder");
const cameraToggle = document.querySelector("#camera-toggle");
const cameraStatus = document.querySelector("#camera-status");
const gestureMessage = document.querySelector("#gesture-message");
const imageElement = document.querySelector("#gallery-image");
const titleElement = document.querySelector("#photo-title");
const positionElement = document.querySelector("#photo-position");
const countElement = document.querySelector("#image-count");
const thumbStrip = document.querySelector("#thumb-strip");
const photoStage = document.querySelector("#photo-stage");
const expressionStatus = document.querySelector("#expression-status");
const expressionResult = document.querySelector("#expression-result");
const expressionButtons = [...document.querySelectorAll(".expression-tab")];
const debugToggle = document.querySelector("#debug-toggle");
const debugPanel = document.querySelector("#expression-debug");
const debugCurrent = document.querySelector("#debug-current");
const debugEvidence = document.querySelector("#debug-evidence");
const calibrationButton = document.querySelector("#neutral-calibrate");
const calibrationStatus = document.querySelector("#calibration-status");

const photos = [
  { title: "圖片 1", src: "/static/images/1.png" },
  { title: "圖片 2", src: "/static/images/2.png" },
  { title: "圖片 3", src: "/static/images/3.png" },
  { title: "圖片 4", src: "/static/images/4.png" },
  { title: "圖片 5", src: "/static/images/5.png" },
];
let currentIndex = 0;
let handLandmarker;
let faceLandmarker;
let visionFileset;
let cameraStream;
let animationFrame;
let lastVideoTime = -1;
let lastFaceDetectionAt = 0;
let selectedExpression = "happy";
let currentAnalysis = null;
let faceDetected = false;
let latestFaceLandmarks = null;
let debugMode = false;
let stableExpression = null;
let candidateExpression = null;
let candidateExpressionFrames = 0;
let faceMissCount = 0;
let neutralBaseline = null;
let calibrationSamples = [];
let calibrationActive = false;
let brightnessCanvas;
let brightnessContext;
let activeGesture = "";
let candidateGesture = "";
let candidateGestureSince = 0;
let lastGestureAt = 0;
let lastMessage = "";
const GESTURE_HOLD_MS = 220;
const GESTURE_COOLDOWN_MS = 500;
const FACE_SMOOTHING_ALPHA = 0.35;
const EXPRESSION_STABLE_FRAMES = 3;
const NEUTRAL_STABLE_FRAMES = 5;
const NEUTRAL_CALIBRATION_SAMPLES = 18;
const EXPRESSION_NAMES = { happy: "開心", sad: "難過", angry: "生氣" };

function showMessage(message) {
  if (message === lastMessage) return;
  lastMessage = message;
  gestureMessage.textContent = message;
}

function renderExpressionResult() {
  if (!cameraStream) {
    expressionStatus.textContent = "尚未啟動";
    expressionStatus.classList.remove("detected");
    expressionResult.textContent = "開啟攝影機後開始偵測";
    renderDebugReadout();
    return;
  }
  if (!faceDetected || !currentAnalysis) {
    expressionStatus.textContent = "偵測中";
    expressionStatus.classList.remove("detected");
    expressionResult.textContent = "尚未偵測到臉部，請面向鏡頭";
    renderDebugReadout();
    return;
  }
  const detected = stableExpression === selectedExpression;
  expressionStatus.textContent = detected ? "已偵測" : "偵測中";
  expressionStatus.classList.toggle("detected", detected);
  const score = Math.round(currentAnalysis.scores[selectedExpression] * 100);
  expressionResult.textContent = detected
    ? `偵測到${EXPRESSION_NAMES[selectedExpression]} · 特徵分數 ${score}/100`
    : stableExpression === null && candidateExpression === null && candidateExpressionFrames >= NEUTRAL_STABLE_FRAMES
      ? `目前自然表情 · ${EXPRESSION_NAMES[selectedExpression]} ${score}/100`
      : `觀察${EXPRESSION_NAMES[selectedExpression]} · ${score}/100`;
  renderDebugReadout();
}

function renderDebugReadout() {
  if (!debugPanel) return;
  for (const emotion of Object.keys(EXPRESSION_NAMES)) {
    const score = currentAnalysis?.scores[emotion] ?? 0;
    document.querySelector(`#score-${emotion}`).value = score;
    document.querySelector(`#score-${emotion}-value`).textContent = `${Math.round(score * 100)}%`;
  }
  const currentName = stableExpression ? EXPRESSION_NAMES[stableExpression] :
    candidateExpression === null && candidateExpressionFrames >= NEUTRAL_STABLE_FRAMES ? "自然表情" : "觀察中";
  debugCurrent.textContent = `目前結果：${faceDetected ? currentName : "尚未偵測到臉部"}`;
  if (currentAnalysis) {
    const quality = currentAnalysis.qualityIssues.length ? `影像提示：${currentAnalysis.qualityIssues.join("、")}。` : "影像品質：可辨識。";
    debugEvidence.textContent = `${currentAnalysis.evidence[selectedExpression]}。${quality}`;
  } else {
    debugEvidence.textContent = "等待臉部與表情特徵點。";
  }
}

expressionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    selectedExpression = button.dataset.expression;
    expressionButtons.forEach((item) => {
      const selected = item === button;
      item.classList.toggle("active", selected);
      item.setAttribute("aria-pressed", String(selected));
    });
    renderExpressionResult();
  });
});

debugToggle.addEventListener("click", () => {
  debugMode = !debugMode;
  debugPanel.hidden = !debugMode;
  debugToggle.textContent = debugMode ? "關閉除錯模式" : "開啟除錯模式";
  debugToggle.setAttribute("aria-expanded", String(debugMode));
  renderDebugReadout();
});

calibrationButton.addEventListener("click", () => {
  if (calibrationActive) {
    calibrationActive = false;
    calibrationSamples = [];
    calibrationButton.disabled = false;
    calibrationButton.textContent = "校正自然表情";
    calibrationStatus.textContent = "校正已取消";
    return;
  }
  if (!cameraStream) {
    calibrationStatus.textContent = "請先啟動攝影機";
    return;
  }
  calibrationSamples = [];
  calibrationActive = true;
  calibrationButton.textContent = "取消校正";
  calibrationStatus.textContent = "請自然放鬆並看向鏡頭（0/18）";
});

function estimateBrightness() {
  if (!brightnessCanvas) {
    brightnessCanvas = document.createElement("canvas");
    brightnessCanvas.width = 24;
    brightnessCanvas.height = 18;
    brightnessContext = brightnessCanvas.getContext("2d", { willReadFrequently: true });
  }
  brightnessContext.drawImage(video, 0, 0, 24, 18);
  const pixels = brightnessContext.getImageData(0, 0, 24, 18).data;
  let total = 0;
  for (let index = 0; index < pixels.length; index += 4) {
    total += (pixels[index] * 0.2126 + pixels[index + 1] * 0.7152 + pixels[index + 2] * 0.0722) / 255;
  }
  return total / (pixels.length / 4);
}

function getImageQuality(features) {
  const issues = [];
  if (features.faceWidth < 0.16) issues.push("臉部太遠");
  else if (features.faceWidth > 0.72) issues.push("臉部太近");
  if (features.yaw > 0.42) issues.push("請正面看鏡頭");
  if (features.roll > 0.32) issues.push("請保持頭部平正");
  const brightness = estimateBrightness();
  if (brightness < 0.16) issues.push("光線不足");
  else if (brightness > 0.9) issues.push("光線過亮");
  const severe = features.faceWidth < 0.1 || features.yaw > 0.8 || brightness < 0.08 || brightness > 0.97;
  const scale = severe ? 0.45 : issues.length ? 0.82 : 1;
  return { issues, scale };
}

function finishNeutralCalibration() {
  const featureNames = Object.keys(calibrationSamples[0] ?? {});
  neutralBaseline = Object.fromEntries(featureNames.map((name) => [
    name,
    calibrationSamples.reduce((sum, sample) => sum + sample[name], 0) / calibrationSamples.length,
  ]));
  calibrationActive = false;
  calibrationButton.disabled = false;
  calibrationButton.textContent = "校正自然表情";
  calibrationStatus.textContent = `已校正 ${calibrationSamples.length} 影格`;
}

function handleFaceResult(faceLandmarks, blendshapeOutput) {
  latestFaceLandmarks = faceLandmarks;
  const features = extractExpressionFeatures(faceLandmarks, blendshapeOutput.categories ?? []);
  const quality = getImageQuality(features);
  if (calibrationActive) {
    if (quality.issues.length) {
      calibrationStatus.textContent = `校正暫停：${quality.issues.join("、")}`;
    } else {
      calibrationSamples.push(features);
      calibrationStatus.textContent = `請保持自然表情（${calibrationSamples.length}/${NEUTRAL_CALIBRATION_SAMPLES}）`;
      if (calibrationSamples.length >= NEUTRAL_CALIBRATION_SAMPLES) finishNeutralCalibration();
    }
  }

  const analysis = classifyExpressionFeatures(features, neutralBaseline ?? {}, quality.scale);
  const alpha = currentAnalysis ? FACE_SMOOTHING_ALPHA : 1;
  const smoothedScores = Object.fromEntries(Object.keys(EXPRESSION_NAMES).map((emotion) => [
    emotion,
    alpha * analysis.scores[emotion] + (1 - alpha) * (currentAnalysis?.scores[emotion] ?? 0),
  ]));
  const emotion = analysis.emotion;
  if (emotion === candidateExpression) candidateExpressionFrames += 1;
  else {
    candidateExpression = emotion;
    candidateExpressionFrames = 1;
  }
  if (emotion && candidateExpressionFrames >= EXPRESSION_STABLE_FRAMES) stableExpression = emotion;
  if (!emotion && candidateExpressionFrames >= NEUTRAL_STABLE_FRAMES) stableExpression = null;

  currentAnalysis = { ...analysis, scores: smoothedScores, qualityIssues: quality.issues };
  faceDetected = true;
  faceMissCount = 0;
  renderExpressionResult();
}

function renderGallery() {
  const photo = photos[currentIndex];
  imageElement.src = photo.src;
  imageElement.alt = photo.title;
  titleElement.textContent = photo.title;
  positionElement.textContent = `${String(currentIndex + 1).padStart(2, "0")} / ${String(photos.length).padStart(2, "0")}`;
  countElement.textContent = `${photos.length} 張照片`;
  thumbStrip.replaceChildren(...photos.map((item, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `thumbnail${index === currentIndex ? " active" : ""}`;
    button.setAttribute("aria-label", `第 ${index + 1} 張：${item.title}`);
    button.title = item.title;
    const img = document.createElement("img");
    img.src = item.src;
    img.alt = "";
    button.append(img);
    button.addEventListener("click", () => goTo(index));
    return button;
  }));
}

function goTo(index) {
  if (!photos.length) return;
  currentIndex = Math.max(0, Math.min(index, photos.length - 1));
  renderGallery();
}

function previousPhoto() { goTo((currentIndex - 1 + photos.length) % photos.length); }
function nextPhoto() { goTo((currentIndex + 1) % photos.length); }

document.querySelector("#previous-button").addEventListener("click", previousPhoto);
document.querySelector("#next-button").addEventListener("click", nextPhoto);
document.querySelector("#stage-prev").addEventListener("click", previousPhoto);
document.querySelector("#stage-next").addEventListener("click", nextPhoto);
document.querySelector("#first-button").addEventListener("click", () => goTo(0));
document.querySelector("#last-button").addEventListener("click", () => goTo(photos.length - 1));

document.addEventListener("keydown", (event) => {
  if (event.target instanceof HTMLInputElement) return;
  if (event.key === "ArrowLeft") previousPhoto();
  if (event.key === "ArrowRight") nextPhoto();
});

document.querySelector("#image-upload").addEventListener("change", (event) => {
  const files = [...event.target.files].filter((file) => file.type.startsWith("image/"));
  if (!files.length) return;
  const added = files.map((file) => ({ title: file.name.replace(/\.[^.]+$/, ""), src: URL.createObjectURL(file) }));
  photos.push(...added);
  goTo(photos.length - added.length);
  event.target.value = "";
});

function isFingerExtended(landmarks, tip, pip) {
  return landmarks[tip].y < landmarks[pip].y - 0.025;
}

function distance(first, second) {
  return Math.hypot(first.x - second.x, first.y - second.y);
}

function handleGesture(landmarks) {
  const now = performance.now();
  const index = isFingerExtended(landmarks, 8, 6);
  const middle = isFingerExtended(landmarks, 12, 10);
  const ring = isFingerExtended(landmarks, 16, 14);
  const pinky = isFingerExtended(landmarks, 20, 18);
  const palmScale = distance(landmarks[0], landmarks[9]);
  const thumbScreenDelta = (1 - landmarks[4].x) - (1 - landmarks[2].x);
  const thumbPointsLeft = thumbScreenDelta < -palmScale * 0.22 && !index && !middle && !ring && !pinky;
  const thumbPointsRight = thumbScreenDelta > palmScale * 0.22 && !index && !middle && !ring && !pinky;
  const thumbSpread = distance(landmarks[4], landmarks[5]) > palmScale * 0.45;
  const isFist = !thumbSpread && !thumbPointsLeft && !thumbPointsRight && !index && !middle && !ring && !pinky;
  photoStage.classList.toggle("fist-mode", isFist);
  const okSign = distance(landmarks[4], landmarks[8]) < distance(landmarks[0], landmarks[9]) * 0.45 && middle && ring && pinky;
  const gesture = okSign ? "flip" :
    thumbPointsLeft ? "previous" :
    thumbPointsRight ? "next" :
    index && !middle && !ring && !pinky ? "first" :
    pinky && !index && !middle && !ring ? "last" : "";

  if (gesture !== candidateGesture) {
    candidateGesture = gesture;
    candidateGestureSince = now;
  }
  const gestureIsStable = now - candidateGestureSince >= GESTURE_HOLD_MS;
  if (!gesture && gestureIsStable) activeGesture = "";
  if (gesture && gestureIsStable && gesture !== activeGesture && now - lastGestureAt > GESTURE_COOLDOWN_MS) {
    if (gesture === "flip") {
      const flipped = !photoStage.classList.contains("flipped");
      photoStage.classList.toggle("flipped", flipped);
      showMessage(flipped ? "OK 手勢：圖片已上下翻轉，再做一次恢復" : "OK 手勢：圖片已恢復正向");
    } else if (gesture === "previous") {
      previousPhoto();
      showMessage("大拇指朝左：上一張");
    } else if (gesture === "next") {
      nextPhoto();
      showMessage("大拇指朝右：下一張");
    } else if (gesture === "first") {
      goTo(0);
      showMessage("食指手勢：回到第一張");
    } else if (gesture === "last") {
      goTo(photos.length - 1);
      showMessage("小指手勢：前往最後一張");
    }
    activeGesture = gesture;
    lastGestureAt = now;
  } else if (!gesture) {
    showMessage(isFist ? "握拳：圖片展示區變白；張開手即可恢復" : "大拇指朝左上一張，朝右下一張");
  }
}

function drawLandmarks(landmarks, faceLandmarks = null) {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.clearRect(0, 0, width, height);
  // The canvas is CSS-mirrored with the video, so draw landmarks in source coordinates.
  for (const point of landmarks) {
    ctx.beginPath();
    ctx.arc(point.x * width, point.y * height, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#c6f09a";
    ctx.fill();
  }
  const chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];
  ctx.strokeStyle = "rgba(198, 240, 154, .82)";
  ctx.lineWidth = 2;
  for (const chain of chains) {
    ctx.beginPath();
    chain.forEach((pointIndex, index) => {
      const point = landmarks[pointIndex];
      const x = point.x * width;
      const y = point.y * height;
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  if (debugMode && faceLandmarks) {
    const facePoints = [10, 13, 14, 17, 33, 61, 63, 70, 105, 107, 133, 145, 152, 159, 263, 291, 296, 300, 334, 336, 362, 374, 386];
    ctx.fillStyle = "#79e6ee";
    for (const pointIndex of facePoints) {
      const point = faceLandmarks[pointIndex];
      if (!point) continue;
      ctx.beginPath();
      ctx.arc(point.x * width, point.y * height, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function detectFrame() {
  if (!handLandmarker || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    animationFrame = requestAnimationFrame(detectFrame);
    return;
  }
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const result = handLandmarker.detectForVideo(video, now);
    if (result.landmarks.length) {
      handleGesture(result.landmarks[0]);
    } else {
      activeGesture = "";
      candidateGesture = "";
      candidateGestureSince = performance.now();
      photoStage.classList.remove("fist-mode");
      showMessage("提示：讓手出現在鏡頭中央，保持手勢約半秒");
    }
    if (faceLandmarker && now - lastFaceDetectionAt >= 120) {
      lastFaceDetectionAt = now;
      const faceResult = faceLandmarker.detectForVideo(video, now);
      if (faceResult.faceLandmarks.length && faceResult.faceBlendshapes.length) {
        handleFaceResult(faceResult.faceLandmarks[0], faceResult.faceBlendshapes[0]);
      } else {
        faceMissCount += 1;
        if (faceMissCount >= 3) {
          latestFaceLandmarks = null;
          faceDetected = false;
          currentAnalysis = null;
          stableExpression = null;
          candidateExpression = null;
          candidateExpressionFrames = 0;
          renderExpressionResult();
        }
      }
    }
    drawLandmarks(result.landmarks[0] ?? [], latestFaceLandmarks);
  }
  animationFrame = requestAnimationFrame(detectFrame);
}

async function startCamera() {
  cameraToggle.disabled = true;
  cameraToggle.textContent = "正在啟動…";
  showMessage("正在載入手勢與表情辨識模型…");
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("請使用 HTTPS 網址或 localhost 開啟，瀏覽器才能啟用攝影機。");
    }
    if (!visionFileset) {
      visionFileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    }
    if (!handLandmarker) {
      const options = {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
        runningMode: "VIDEO",
        numHands: 1,
      };
      try {
        handLandmarker = await HandLandmarker.createFromOptions(visionFileset, { ...options, baseOptions: { ...options.baseOptions, delegate: "GPU" } });
      } catch {
        handLandmarker = await HandLandmarker.createFromOptions(visionFileset, options);
      }
    }
    if (!faceLandmarker) {
      const options = {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
      };
      try {
        faceLandmarker = await FaceLandmarker.createFromOptions(visionFileset, { ...options, baseOptions: { ...options.baseOptions, delegate: "GPU" } });
      } catch {
        faceLandmarker = await FaceLandmarker.createFromOptions(visionFileset, options);
      }
    }
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = cameraStream;
    await video.play();
    video.classList.add("visible");
    canvas.classList.add("visible");
    cameraPlaceholder.hidden = true;
    cameraFrame.classList.add("running");
    cameraStatus.classList.add("active");
    cameraStatus.innerHTML = "<span></span> 偵測中";
    cameraToggle.innerHTML = '<span aria-hidden="true">■</span> 關閉攝影機';
    faceDetected = false;
    currentAnalysis = null;
    latestFaceLandmarks = null;
    stableExpression = null;
    candidateExpression = null;
    candidateExpressionFrames = 0;
    faceMissCount = 0;
    lastFaceDetectionAt = 0;
    renderExpressionResult();
    showMessage("提示：讓手出現在鏡頭中央，保持手勢約半秒");
    detectFrame();
  } catch (error) {
    stopCamera(true);
    showMessage(error.message || "攝影機啟動失敗，請確認權限後重試。");
    cameraStatus.innerHTML = "<span></span> 無法啟動";
  } finally {
    cameraToggle.disabled = false;
  }
}

function stopCamera(resetButton = true) {
  cancelAnimationFrame(animationFrame);
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  video.srcObject = null;
  video.classList.remove("visible");
  canvas.classList.remove("visible");
  cameraPlaceholder.hidden = false;
  cameraFrame.classList.remove("running");
  cameraStatus.classList.remove("active");
  cameraStatus.innerHTML = "<span></span> 尚未啟動";
  photoStage.classList.remove("fist-mode");
  faceDetected = false;
  currentAnalysis = null;
  latestFaceLandmarks = null;
  stableExpression = null;
  candidateExpression = null;
  candidateExpressionFrames = 0;
  faceMissCount = 0;
  if (calibrationActive) {
    calibrationActive = false;
    calibrationSamples = [];
    calibrationButton.disabled = false;
    calibrationButton.textContent = "校正自然表情";
    calibrationStatus.textContent = "攝影機已關閉";
  }
  renderExpressionResult();
  if (resetButton) cameraToggle.innerHTML = '<span aria-hidden="true">◉</span> 啟動攝影機';
  showMessage("提示：讓手出現在鏡頭中央，保持手勢約半秒");
}

cameraToggle.addEventListener("click", () => cameraStream ? stopCamera() : startCamera());
window.addEventListener("pagehide", () => stopCamera(false));

renderGallery();
