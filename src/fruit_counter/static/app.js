"use strict";
const $ = (selector) => document.querySelector(selector);
const paths = {
  scan: "M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3m0 8v3a2 2 0 0 1-2 2h-3m-8 0H5a2 2 0 0 1-2-2v-3M3 12h18",
  history: "M3 11a9 9 0 1 1 2 7M3 4v7h6m3-4v5l3 2",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 0 1 6 0c0 3-3 2-3 5m0 3h.01",
  upload: "M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4M12 15V3M7 8l5-5 5 5",
  download: "M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4M12 3v12m5-5-5 5-5-5",
  down: "M6 9l6 6 6-6",
  film: "M4 3h16a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1M7 3v18M17 3v18M3 8h4m10 0h4M3 16h4m10 0h4M7 12h10",
  table: "M3 4h18v16H3zM3 9h18M3 14h18M10 9v11",
  file: "M5 3h9l5 5v13H5zM13 3v6h6m-10 4h6m-6 4h5",
  full: "M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5",
  play: "M6 4l13 8-13 8Z",
  pause: "M6 4h4v16H6zM14 4h4v16h-4z",
  direction: "M3 8h17l-4-4M21 16H4l4 4",
  line: "M4 5v14m16-14v14M12 2v3m0 3v2m0 4v2m0 3v3",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  list: "M9 6h12M9 12h12M9 18h12M3 6h1M3 12h1M3 18h1",
  close: "M5 5l14 14M19 5 5 19",
};
const icon = (key) =>
  '<svg viewBox="0 0 24 24" fill="' +
  (["play", "pause"].includes(key) ? "currentColor" : "none") +
  '" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  paths[key] +
  '"/></svg>';
document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
const names = {
  orange: "Cam",
  apple: "Táo",
  banana: "Chuối",
  pear: "Lê",
  strawberry: "Dâu tây",
  pineapple: "Dứa",
  watermelon: "Dưa hấu",
  mango: "Xoài",
  lemon: "Chanh",
  peach: "Đào",
};
const fruitPaths = {
  orange: ["#ff931b", "M12 5a9 9 0 1 0 .1 0"],
  apple: ["#ee4946", "M12 6C-1 1 2 22 9 22L12 21L15 22C22 22 25 1 12 6"],
  pear: ["#acc542", "M12 4C7 4 9 9 5 13Q0 23 12 23T19 13C15 9 17 4 12 4"],
  banana: ["#f4bd20", "M18 2Q18 17 2 18C13 29 25 13 20 2Z"],
  strawberry: ["#f34743", "M12 23Q-6 6 12 5T12 23"],
  pineapple: ["#eca811", "M12 6C2 6 2 23 12 23S22 6 12 6"],
  watermelon: ["#39a35a", "M12 4A10 9 0 1 0 12.1 4"],
  mango: ["#ffae18", "M15 4C5 4 9 12 3 17C-1 25 23 25 21 11Q20 5 15 4"],
  lemon: ["#f4ca1f", "M21 3L16 4Q4 3 3 17L2 21L7 20Q19 22 20 8Z"],
  peach: ["#ff9973", "M12 6C0 0-1 20 12 23C25 20 24 0 12 6"],
};
function fruit(key) {
  const [color, shape] = fruitPaths[key] || fruitPaths.orange;
  const el = node("span", "", "fruit");
  el.innerHTML =
    '<svg viewBox="0 0 24 24"><path fill="' +
    color +
    '" d="' +
    shape +
    '"/>' +
    '<path fill="#329652" d="M12 6Q12 1 19 1Q18 6 12 6"/>' +
    '<path stroke="#fff" opacity=".6" fill="none" stroke-width="1.6" stroke-linecap="round" d="M7 12Q7 10 9 9"/></svg>';
  return el;
}
const movie = $("#movie"),
  upload = $("#upload"),
  videoFile = $("#drop input");
const base = (id) => "/api/runs/" + id + "/";
const directions = { ltr: "Trái → Phải", rtl: "Phải → Trái", btt: "Dưới ↑ Trên", custom: "Theo mũi tên" };
let poll,
  current,
  busy,
  localURL,
  editing,
  revision = 0;
function node(tag, text, style) {
  const n = document.createElement(tag);
  n.textContent = text;
  if (style) n.className = style;
  return n;
}
function clock(sec) {
  const pad = (n) => String(Math.floor(n)).padStart(2, "0");
  return pad(sec / 60) + ":" + pad(sec % 60);
}
function alertUser(message) {
  $("#notice").textContent = message;
  $("#notice").hidden = !message;
}
async function request(url, options) {
  const response = await fetch(url, options);
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok)
    throw new Error(typeof data.detail === "string" ? data.detail : "Không thể xử lý yêu cầu.");
  return data;
}
function updateTime() {
  const duration = movie.duration || current.frames / current.fps;
  const position = movie.currentTime / duration || 0;
  $("#seek").value = 1000 * position;
  $("#seek").style.setProperty("--p", position * 100 + "%");
  $("#time").textContent = clock(movie.currentTime);
  $("#duration").textContent = clock(duration);
}
function togglePlay() {
  if (movie.paused)
    movie
      .play()
      .catch(() => alertUser("Trình duyệt không phát được video. Hãy tải bản MP4 từ Xuất kết quả."));
  else movie.pause();
}
movie.onplay = movie.onpause = () => {
  $("#play").innerHTML = icon(movie.paused ? "play" : "pause");
  $("#play").ariaLabel = movie.paused ? "Phát video" : "Tạm dừng";
};
movie.ontimeupdate = movie.onloadedmetadata = updateTime;
$("#play").onclick = movie.onclick = togglePlay;
$("#seek").oninput = (e) => {
  if (movie.duration) movie.currentTime = (movie.duration * e.target.value) / 1000;
  updateTime();
};
$("#speed").onclick = () => {
  const rates = [1, 1.5, 2, 0.5];
  movie.playbackRate = rates[(rates.indexOf(movie.playbackRate) + 1) % rates.length];
  $("#speed").textContent = movie.playbackRate + "×";
};
$("#full").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($("#screen").requestFullscreen) $("#screen").requestFullscreen();
  else movie.webkitEnterFullscreen?.();
};
function stampAt(seconds) {
  return clock(seconds) + "," + String(Math.floor(seconds * 100) % 100).padStart(2, "0");
}
function jumpTo(frame, fps, entry) {
  movie.pause();
  movie.currentTime = (frame + 0.5) / fps;
  $("#events .selected")?.classList.remove("selected");
  entry?.classList.add("selected");
  if (matchMedia("(max-width:930px)").matches) $("#screen").scrollIntoView({ block: "center" });
}
function drawCounts(data) {
  $(".hero").hidden = data.peak_visible == null;
  $("#peak").textContent = data.peak_visible;
  const jump = $("#jumpPeak");
  jump.hidden = data.status !== "done" || data.peak_frame == null;
  if (!jump.hidden) {
    jump.textContent = "Xem lúc " + stampAt(data.peak_frame / data.fps);
    jump.onclick = () => jumpTo(data.peak_frame, data.fps);
  }
  $("#total").textContent = data.total;
  const groups = $("#breakdown");
  groups.replaceChildren();
  for (const [key, n] of Object.entries(data.counts).sort((a, b) => b[1] - a[1])) {
    if (!n) continue;
    const category = node("div", "", "category");
    category.append(
      fruit(key),
      node("span", names[key]),
      node("strong", n),
      node("small", Math.round((n / data.total) * 100) + "%"),
    );
    groups.append(category);
  }
  if (!data.total) groups.append(node("p", "Chưa có quả qua vạch đúng hướng.", "hint"));
  $("#eventCount").textContent = data.total + " lượt";
  const entries = $("#events");
  entries.replaceChildren();
  if (!data.total) entries.append(node("p", "Các lượt đếm sẽ xuất hiện ở đây.", "hint"));
  for (const event of [...data.events].reverse()) {
    const entry = node("button", "", "entry");
    const stamp = stampAt(event.seconds);
    entry.append(
      fruit(event.label),
      node("span", names[event.label]),
      node("small", "#" + event.track_id),
      node("time", stamp),
      node("b", "+1"),
    );
    entry.disabled = data.status !== "done";
    entry.title = "Tua đến " + stamp;
    entry.onclick = () => jumpTo(event.frame, data.fps, entry);
    entries.append(entry);
  }
}
function showRun(data) {
  const running = data.status === "working";
  const changed = data.id !== current?.id || data.status !== current?.status;
  $("#analysis").hidden = false;
  $("#empty").hidden = true;
  $(".exports").hidden = running;
  $("#badge").textContent = running ? "Đang phân tích" : "Đã hoàn tất";
  $("#badge").classList.toggle("busy", running);
  $("#filename").textContent = data.input;
  $("#direction").textContent = directions[data.direction];
  $(".metadata").classList.toggle("upward", data.direction === "btt");
  $("#line").textContent = data.segment ? "Tự vẽ" : Math.round(data.line_ratio * 100) + "%";
  $("#fps").textContent = Math.round(data.fps * 100) / 100 + " FPS";
  $("#starting").hidden = !running || !!data.frames;
  $("#progress").hidden = !running;
  $("#live").hidden = !running || !data.frames;
  $("#controls").hidden = movie.hidden = running;
  $("#editLine").hidden = running;
  $("#editLine").disabled = !!busy;
  if (changed || current.total !== data.total || current.peak_visible !== data.peak_visible) drawCounts(data);
  current = data;
  if (running) {
    if (data.frames) {
      const src = base(data.id) + "preview.jpg?frame=" + data.frames;
      if ($("#live").getAttribute("src") !== src) $("#live").src = src;
    }
    const bar = $("progress");
    if (data.expected) bar.value = Math.min(99, (100 * data.frames) / data.expected);
    else bar.removeAttribute("value");
    $("#percent").textContent =
      (data.expected ? Math.floor(bar.value) + "% · " : "") + data.frames + " khung hình";
    poll = setTimeout(() => view(data.id, true), 700);
  } else if (changed) {
    movie.poster = base(data.id) + "preview.jpg";
    movie.src = base(data.id) + "annotated.mp4";
    $("#speed").textContent = "1×";
    updateTime();
    document.querySelectorAll("[data-file]").forEach((a) => (a.href = base(data.id) + a.dataset.file));
  }
}
function showHistory(runs) {
  const list = $("#history");
  list.replaceChildren();
  if (!runs.length) list.append(node("p", "Chưa có video nào.", "hint"));
  for (const data of runs) {
    const row = node("button", "", "row");
    row.innerHTML = icon("film");
    row.append(
      node("strong", data.input),
      node("span", new Date(data.date * 1000).toLocaleString("vi-VN")),
      node("span", directions[data.direction]),
      node("b", data.status === "working" ? "Đang đếm" : data.total + " lượt qua vạch"),
    );
    row.onclick = () => (location.hash = "analysis/" + data.id);
    list.append(row);
  }
}
function setBusy(value) {
  busy = value;
  $("#new").disabled = value;
  if (!value) $("#cancel").disabled = false;
}
async function view(id, refresh = false) {
  clearTimeout(poll);
  const version = ++revision;
  if (!refresh) {
    movie.pause();
    alertUser("");
  }
  try {
    const history = location.hash === "#history";
    const data = await request("/api/runs");
    if (version !== revision) return;
    setBusy(!!data.active);
    $("#system").textContent = busy ? "Đang xử lý" : data.ready ? "Hệ thống sẵn sàng" : "Thiếu checkpoint";
    $("#system").classList.toggle("off", !data.ready);
    $("#title").textContent = history ? "Lịch sử phân tích" : "Đếm trái cây";
    $("#analysisLink").classList.toggle("on", !history);
    $("#historyLink").classList.toggle("on", history);
    $("#history").hidden = !history;
    const key = id || data.active?.id || data.runs[0]?.id;
    if (history || !key) {
      $(".exports").hidden = $("#analysis").hidden = true;
      $("#empty").hidden = history;
      if (history) showHistory(data.active ? [data.active, ...data.runs] : data.runs);
    } else {
      const run = data.active?.id === key ? data.active : await request("/api/runs/" + key);
      if (version !== revision) return;
      if (run.status === "error") {
        window.history.replaceState(null, "", "#analysis");
        await view();
        alertUser(run.message);
        return;
      }
      showRun(run);
      if (run.status === "working") return;
    }
    if (busy) poll = setTimeout(() => view(id, true), 1200);
  } catch (error) {
    alertUser(error.message);
    if (refresh) poll = setTimeout(() => view(id, true), 2500);
  }
}
function route() {
  view(location.hash.split("/")[1]);
}
window.onhashchange = route;
$("#cancel").onclick = async () => {
  $("#cancel").disabled = true;
  try {
    await request("/api/runs/" + current.id, { method: "DELETE" });
  } catch (e) {
    alertUser(e.message);
    $("#cancel").disabled = false;
  }
};
$("#export").onclick = (e) => {
  e.stopPropagation();
  $("#files").hidden = !$("#files").hidden;
  $("#export").ariaExpanded = String(!$("#files").hidden);
};
function closeFiles() {
  $("#files").hidden = true;
  $("#export").ariaExpanded = "false";
}
document.addEventListener("click", closeFiles);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeFiles();
});
$("#help").onclick = () => $("#guide").showModal();
function setLine() {
  const value = $("#lineInput").value + "%";
  const upward = $("#directionInput").value === "btt";
  $("output").textContent = value;
  $("#lineLabel").textContent = upward ? "Vạch ngang từ mép trên" : "Vạch dọc từ mép trái";
  $("#sample").classList.toggle("upward", upward);
  $("#sample").style.setProperty("--position", value);
}
const sample = $("#sample");
const preview = $("#sample video");
const scrub = $("#scrub input");
const canvas = $("#sample canvas");
let drawing = false, points = [], drag = null;
const clamp = (n) => Math.max(0, Math.min(1, n));
const toPixels = ([x, y]) => [x * sample.clientWidth, y * sample.clientHeight];
function paintLine() {
  if (!drawing || sample.hidden) return;
  const width = sample.clientWidth, height = sample.clientHeight;
  if (!width || !height) return;
  canvas.width = width * devicePixelRatio;
  canvas.height = height * devicePixelRatio;
  const ctx = canvas.getContext("2d");
  ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.shadowColor = "#052619";
  ctx.shadowBlur = 4;
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#92ffce";
  const ends = points.map(toPixels);
  if (ends.length === 2) {
    const [[x, y], [u, v]] = ends;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.stroke();
    ctx.save();
    ctx.translate((x + u) / 2, (y + v) / 2);
    ctx.rotate(Math.atan2(v - y, u - x));
    ctx.beginPath();
    ctx.moveTo(0, 15);
    ctx.lineTo(0, -18);
    ctx.moveTo(-7, -9);
    ctx.lineTo(0, -18);
    ctx.lineTo(7, -9);
    ctx.stroke();
    ctx.restore();
  }
  for (const [x, y] of ends) {
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    ctx.fillStyle = "white";
    ctx.fill();
    ctx.strokeStyle = "#067450";
    ctx.stroke();
  }
}
new ResizeObserver(paintLine).observe(sample);
function updateDrawing() {
  $("#error").textContent = "";
  $("#reverseLine").disabled = points.length !== 2;
  $("#clearLine").disabled = !points.length;
  $("#lineHint").classList.remove("invalid");
  $("#lineHint").textContent = !drawing ? "Kéo vạch hoặc chạm để đặt vạch."
    : "Kéo hoặc chạm hai điểm để vẽ. Kéo từng đầu để chỉnh. Mũi tên chỉ chiều đếm.";
  paintLine();
}
function setMode(custom) {
  drawing = custom;
  sample.classList.toggle("drawing", custom);
  $("#drawMode").setAttribute("aria-pressed", String(custom));
  $("#presetMode").setAttribute("aria-pressed", String(!custom));
  $("#presetControls").hidden = custom;
  canvas.hidden = $("#drawActions").hidden = !custom;
  updateDrawing();
}
$("#drawMode").onclick = () => setMode(true);
$("#presetMode").onclick = () => setMode(false);
$("#clearLine").onclick = () => { points = []; updateDrawing(); };
$("#reverseLine").onclick = () => { points.reverse(); updateDrawing(); };
function relativePoint(event) {
  const r = drag?.rect ?? sample.getBoundingClientRect();
  return [clamp((event.clientX - r.left) / r.width), clamp((event.clientY - r.top) / r.height)];
}
function movePoint(event) {
  const p = relativePoint(event);
  if (drag.index === 1 && points.length === 1) {
    const [x, y] = toPixels(points[0]), [u, v] = toPixels(p);
    if (Math.hypot(x - u, y - v) < 5) return;
  }
  points[drag.index] = p;
  updateDrawing();
}
function placeLine(event) {
  const rect = sample.getBoundingClientRect();
  const ratio = $("#directionInput").value === "btt"
    ? (event.clientY - rect.top) / rect.height
    : (event.clientX - rect.left) / rect.width;
  $("#lineInput").value = Math.round(100 * ratio);
  setLine();
}
sample.onpointerdown = (event) => {
  if (!event.isPrimary || event.button !== 0 || drag) return;
  sample.setPointerCapture(event.pointerId);
  if (!drawing) return placeLine(event);
  const p = relativePoint(event);
  const [x, y] = toPixels(p);
  const previous = points.slice();
  const index = points.length === 2 ? points.map(toPixels).findIndex(
    ([u, v]) => Math.hypot(x - u, y - v) <= 17
  ) : -1;
  drag = { index: index < 0 ? 1 : index, previous, rect: sample.getBoundingClientRect() };
  if (index < 0 && points.length !== 1) points = [p];
  movePoint(event);
  updateDrawing();
};
sample.onpointermove = (event) => {
  if (!sample.hasPointerCapture(event.pointerId)) return;
  if (drag) movePoint(event);
  else if (!drawing) placeLine(event);
};
sample.onpointerup = (event) => {
  if (drag && event.isPrimary) {
    movePoint(event);
    drag = null;
  }
};
sample.onpointercancel = () => {
  if (drag) points = drag.previous;
  drag = null;
  updateDrawing();
};
scrub.oninput = () => {
  if (Number.isFinite(preview.duration)) preview.currentTime = preview.duration * scrub.value / 1000;
};
function showPreview(url, seconds = 0) {
  sample.hidden = $("#scrub").hidden = true;
  preview.onloadeddata = () => {
    sample.hidden = $("#scrub").hidden = false;
    if (Number.isFinite(preview.duration) && preview.duration > 0) {
      preview.currentTime = Math.min(seconds, preview.duration);
      scrub.value = 1000 * preview.currentTime / preview.duration;
    }
  };
  preview.src = url;
}
function pick() {
  const file = videoFile.files[0];
  $("#picked").textContent = file?.name || "Chọn hoặc kéo thả video";
  sample.hidden = $("#scrub").hidden = true;
  $("#error").textContent = "";
  URL.revokeObjectURL(localURL);
  if (!file) return;
  localURL = URL.createObjectURL(file);
  showPreview(localURL);
}
function openUpload(run = null) {
  if (busy) return;
  movie.pause();
  $("#settings").reset();
  editing = run?.editable ? run.id : null;
  $("#settingsTitle").textContent = run ? "Chỉnh vạch đếm" : "Phân tích video mới";
  $("#drop").hidden = $("#saveReplay").hidden = videoFile.disabled = !!editing;
  $("#submit").textContent = editing ? "Đếm lại với vạch mới" : "Bắt đầu phân tích";
  pick();
  points = run?.segment ? [run.segment.slice(0, 2), run.segment.slice(2)] : [];
  drag = null;
  if (run) {
    $("#directionInput").value = run.segment ? "ltr" : run.direction;
    $("#lineInput").value = Math.round((run.line_ratio ?? 0.5) * 100);
    if (editing) showPreview(base(editing) + "replay.mp4", movie.currentTime);
    else $("#picked").textContent = "Chọn lại video gốc để đổi vạch";
  }
  setLine();
  setMode(!!run);
  upload.showModal();
}
$("#new").onclick = $("#pick").onclick = () => openUpload();
$("#editLine").onclick = () => openUpload(current);
$("#lineInput").oninput = setLine;
$("#directionInput").onchange = setLine;
videoFile.onchange = pick;
$("#empty").ondragover = (e) => e.preventDefault();
$("#empty").ondrop = (e) => {
  e.preventDefault();
  openUpload();
  videoFile.files = e.dataTransfer.files;
  pick();
};
$("#closeUpload").onclick = () => upload.close();
upload.onclose = () => {
  URL.revokeObjectURL(localURL);
  preview.removeAttribute("src");
  preview.load();
};
$("#settings").onsubmit = async (e) => {
  e.preventDefault();
  const form = new FormData(e.target);
  if (!editing && form.get("video").size > 500 * 1024 * 1024) {
    $("#error").textContent = "Video vượt quá giới hạn 500 MB.";
    return;
  }
  form.set("line", Number(form.get("line")) / 100);
  if (drawing) {
    if (points.length !== 2 || Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) < 0.02) {
      $("#lineHint").textContent = "Hãy vẽ một đoạn có hai đầu cách nhau rõ ràng.";
      $("#lineHint").classList.add("invalid");
      if (sample.hidden) $("#error").textContent = "Hãy chọn video có thể xem trước để vẽ vạch.";
      return;
    }
    form.set("direction", "custom");
    form.set("segment", points.flat().join(","));
  }
  $("#submit").disabled = true;
  $("#submit").textContent = editing ? "Đang đếm lại…" : "Đang tải lên…";
  try {
    const job = await request(editing ? base(editing) + "recount" : "/api/runs", { method: "POST", body: form });
    upload.close();
    location.hash = "analysis/" + job.id;
  } catch (error) {
    $("#error").textContent = error.message;
  } finally {
    $("#submit").disabled = false;
    $("#submit").textContent = editing ? "Đếm lại với vạch mới" : "Bắt đầu phân tích";
  }
};
route();
