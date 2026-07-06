const choices = ["ア", "イ", "ウ", "エ", "オ", "カ", "キ"];

const pageSize = { width: 2339, height: 1654 };
const table = {
  xLines: [775, 966, 1157, 1348, 1540, 1731, 1922, 2113],
  yLines: [431, 509, 586, 664, 742, 820, 898, 976, 1053, 1131, 1209],
};

const state = {
  stream: null,
  running: false,
  lastResults: [],
  lastSummary: null,
  imageMode: false,
};

const video = document.querySelector("#camera");
const canvas = document.querySelector("#overlay");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const startCameraButton = document.querySelector("#startCamera");
const stopCameraButton = document.querySelector("#stopCamera");
const scoreText = document.querySelector("#scoreText");
const percentText = document.querySelector("#percentText");
const statusText = document.querySelector("#statusText");
const questionList = document.querySelector("#questionList");
const answerKeyInput = document.querySelector("#answerKey");
const fillThreshold = document.querySelector("#fillThreshold");
const thresholdValue = document.querySelector("#thresholdValue");
const imageFile = document.querySelector("#imageFile");
const studentId = document.querySelector("#studentId");
const downloadCsv = document.querySelector("#downloadCsv");

const workCanvas = document.createElement("canvas");
const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });
const selectionMargin = 0.04;

function parseAnswerKey() {
  const key = new Map();
  const lines = answerKeyInput.value.split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const [question, answer] = trimmed.split(/[,\t]/).map((part) => part.trim());
    if (question && answer) key.set(question, answer);
  }
  return key;
}

function getGuideRect() {
  const width = canvas.width;
  const height = canvas.height;
  const dpr = window.devicePixelRatio || 1;
  const guideWidth = Math.min(width * 0.86, 980 * dpr);
  const guideHeight = guideWidth / 1.414;
  return {
    x: (width - guideWidth) / 2,
    y: (height - guideHeight) / 2,
    width: guideWidth,
    height: guideHeight,
  };
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
}

function bubbleLayout() {
  const xCenters = table.xLines.slice(0, -1).map((x, index) => (x + table.xLines[index + 1]) / 2);
  const yCenters = table.yLines.slice(0, -1).map((y, index) => (y + table.yLines[index + 1]) / 2);
  const bubbles = [];
  yCenters.forEach((y, qIndex) => {
    xCenters.forEach((x, cIndex) => {
      bubbles.push({
        question: String(qIndex + 1),
        choice: choices[cIndex],
        x: x / pageSize.width,
        y: y / pageSize.height,
        r: 24 / pageSize.width,
      });
    });
  });
  return bubbles;
}

const bubbles = bubbleLayout();

function drawSourceToCanvas(source) {
  resizeCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const sourceWidth = source.videoWidth || source.naturalWidth || source.width;
  const sourceHeight = source.videoHeight || source.naturalHeight || source.height;
  if (!sourceWidth || !sourceHeight) return null;

  const scale = Math.min(canvas.width / sourceWidth, canvas.height / sourceHeight);
  const drawWidth = sourceWidth * scale;
  const drawHeight = sourceHeight * scale;
  const x = (canvas.width - drawWidth) / 2;
  const y = (canvas.height - drawHeight) / 2;

  ctx.drawImage(source, x, y, drawWidth, drawHeight);
  return { x, y, width: drawWidth, height: drawHeight };
}

function sampleFillRatio(imageData, cx, cy, radius) {
  const { data, width, height } = imageData;
  const sampleRadius = radius * 0.62;
  const r2 = sampleRadius * sampleRadius;
  let dark = 0;
  let total = 0;

  const x0 = Math.max(0, Math.floor(cx - sampleRadius));
  const x1 = Math.min(width - 1, Math.ceil(cx + sampleRadius));
  const y0 = Math.max(0, Math.floor(cy - sampleRadius));
  const y1 = Math.min(height - 1, Math.ceil(cy + sampleRadius));

  for (let y = y0; y <= y1; y += 1) {
    for (let x = x0; x <= x1; x += 1) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy > r2) continue;
      const index = (y * width + x) * 4;
      const luminance = data[index] * 0.299 + data[index + 1] * 0.587 + data[index + 2] * 0.114;
      if (luminance < 120) dark += 1;
      total += 1;
    }
  }

  return total ? dark / total : 0;
}

function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2) return sorted[middle];
  return (sorted[middle - 1] + sorted[middle]) / 2;
}

function classifyQuestion(scores, minBaselineLift) {
  if (!scores.length) return { selected: [], status: "blank", answer: "", baseline: 0 };

  const ranked = [...scores].sort((a, b) => b.fillRatio - a.fillRatio);
  const best = ranked[0];
  const second = ranked[1] || { fillRatio: 0 };
  const baselineSampleSize = Math.max(1, Math.min(5, ranked.length - 2));
  const baselineCandidates = ranked
    .slice(-baselineSampleSize)
    .map((score) => score.fillRatio);
  const baseline = median(baselineCandidates);
  const lift = best.fillRatio - baseline;
  const lead = best.fillRatio - second.fillRatio;

  if (lift < minBaselineLift) {
    return { selected: [], status: "blank", answer: "", baseline, best, second, lift, lead };
  }

  if (lead < selectionMargin) {
    const selected = ranked.filter(
      (score) => score.fillRatio - baseline >= minBaselineLift && best.fillRatio - score.fillRatio <= selectionMargin
    );
    return { selected, status: "multiple", answer: "x", baseline, best, second, lift, lead };
  }

  return { selected: [best], status: "selected", answer: best.choice, baseline, best, second, lift, lead };
}

function gradeFrame() {
  const guide = getGuideRect();
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const minBaselineLift = Number(fillThreshold.value);
  const answerKey = parseAnswerKey();
  const scoresByQuestion = new Map();

  for (const bubble of bubbles) {
    const cx = guide.x + bubble.x * guide.width;
    const cy = guide.y + bubble.y * guide.height;
    const radius = Math.max(8, bubble.r * guide.width);
    const fillRatio = sampleFillRatio(imageData, cx, cy, radius);
    const score = {
      ...bubble,
      cx,
      cy,
      radius,
      fillRatio,
      filled: false,
    };
    if (!scoresByQuestion.has(bubble.question)) scoresByQuestion.set(bubble.question, []);
    scoresByQuestion.get(bubble.question).push(score);
  }

  const results = [];
  for (let question = 1; question <= 10; question += 1) {
    const questionKey = String(question);
    const scores = scoresByQuestion.get(questionKey) || [];
    const decision = classifyQuestion(scores, minBaselineLift);
    const filled = decision.selected;
    for (const score of scores) score.filled = filled.includes(score);
    const expected = answerKey.get(questionKey) || "";
    const answer = decision.answer;
    let status = decision.status;
    if (status === "selected") status = answer === expected ? "correct" : "wrong";
    results.push({
      question: questionKey,
      answer,
      expected,
      status,
      correct: status === "correct",
      scores,
      selectedMarks: filled.map((score) => score.choice).join(";"),
      baseline: decision.baseline,
      bestLift: decision.lift,
      bestLead: decision.lead,
    });
  }

  const correctCount = results.filter((result) => result.correct).length;
  const summary = {
    studentId: studentId.value.trim(),
    correctCount,
    questionCount: results.length,
    scorePercent: Math.round((correctCount / results.length) * 100),
  };
  state.lastResults = results;
  state.lastSummary = summary;
  return { results, summary };
}

function drawResults(results, summary) {
  const guide = getGuideRect();
  ctx.save();
  ctx.lineWidth = 4;
  ctx.strokeStyle = "rgba(41, 211, 139, 0.86)";
  ctx.strokeRect(guide.x, guide.y, guide.width, guide.height);

  for (const result of results) {
    for (const score of result.scores) {
      const isFilled = score.filled;
      const isCorrect = isFilled && result.status === "correct" && score.choice === result.expected;
      let color = "rgba(44, 153, 255, 0.82)";
      if (isCorrect) color = "rgba(41, 211, 139, 0.95)";
      if (isFilled && !isCorrect) color = "rgba(255, 90, 95, 0.95)";

      ctx.beginPath();
      ctx.arc(score.cx, score.cy, score.radius, 0, Math.PI * 2);
      ctx.strokeStyle = color;
      ctx.lineWidth = isFilled ? 5 : 3;
      ctx.stroke();

      if (isFilled) {
        ctx.fillStyle = color;
        ctx.font = `${Math.max(18, score.radius * 1.25)}px Segoe UI, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(isCorrect ? "○" : "×", score.cx, score.cy);
      }
    }
  }

  ctx.fillStyle = "rgba(6, 8, 10, 0.72)";
  ctx.fillRect(guide.x + 18, guide.y + 18, 230, 86);
  ctx.fillStyle = "#f5f5f0";
  ctx.font = "22px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`Score ${summary.correctCount} / ${summary.questionCount}`, guide.x + 34, guide.y + 52);
  ctx.fillStyle = "#29d38b";
  ctx.font = "32px Segoe UI, sans-serif";
  ctx.fillText(`${summary.scorePercent}%`, guide.x + 34, guide.y + 90);
  ctx.restore();
}

function renderSidePanel(results, summary) {
  scoreText.textContent = `${summary.correctCount} / ${summary.questionCount}`;
  percentText.textContent = `${summary.scorePercent}%`;
  statusText.textContent = state.imageMode ? "画像採点中" : state.running ? "カメラ採点中" : "停止中";

  questionList.replaceChildren();
  for (const result of results) {
    const li = document.createElement("li");
    li.className = result.status;
    const q = document.createElement("span");
    q.textContent = `Q${result.question}`;
    const answer = document.createElement("strong");
    answer.textContent = result.answer || "-";
    const expected = document.createElement("span");
    expected.textContent = result.expected ? `正 ${result.expected}` : "正 -";
    li.append(q, answer, expected);
    questionList.append(li);
  }
}

function processSource(source) {
  const drawRect = drawSourceToCanvas(source);
  if (!drawRect) return;
  const { results, summary } = gradeFrame();
  drawResults(results, summary);
  renderSidePanel(results, summary);
}

function frameLoop() {
  if (!state.running) return;
  processSource(video);
  requestAnimationFrame(frameLoop);
}

async function startCamera() {
  stopCamera();
  state.imageMode = false;
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } },
    audio: false,
  });
  video.srcObject = state.stream;
  await video.play();
  state.running = true;
  frameLoop();
}

function stopCamera() {
  state.running = false;
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
  }
  state.stream = null;
  video.srcObject = null;
}

function downloadResultsCsv() {
  const summary = state.lastSummary;
  if (!summary) return;
  const rows = [
    ["student_id", "correct_count", "question_count", "score_percent"],
    [summary.studentId, summary.correctCount, summary.questionCount, summary.scorePercent],
    [],
    ["question", "answer", "selected_marks", "expected", "status", "correct"],
  ];

  for (const result of state.lastResults) {
    rows.push([
      result.question,
      result.answer,
      result.selectedMarks,
      result.expected,
      result.status,
      result.correct ? "TRUE" : "FALSE",
    ]);
  }

  const csv = rows.map((row) => row.map((cell) => `"${String(cell).replaceAll('"', '""')}"`).join(",")).join("\r\n");
  const blob = new Blob([`\uFEFF${csv}`], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${summary.studentId || "mark-sheet"}-score.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

startCameraButton.addEventListener("click", () => {
  startCamera().catch((error) => {
    statusText.textContent = "カメラを開始できません";
    console.error(error);
  });
});

stopCameraButton.addEventListener("click", stopCamera);

fillThreshold.addEventListener("input", () => {
  thresholdValue.textContent = Number(fillThreshold.value).toFixed(2);
});

imageFile.addEventListener("change", () => {
  const [file] = imageFile.files;
  if (!file) return;
  stopCamera();
  state.imageMode = true;
  const image = new Image();
  image.onload = () => processSource(image);
  image.src = URL.createObjectURL(file);
});

answerKeyInput.addEventListener("input", () => {
  if (state.imageMode && imageFile.files[0]) imageFile.dispatchEvent(new Event("change"));
});

downloadCsv.addEventListener("click", downloadResultsCsv);

window.addEventListener("resize", () => {
  if (state.imageMode && imageFile.files[0]) imageFile.dispatchEvent(new Event("change"));
});
