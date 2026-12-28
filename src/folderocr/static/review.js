"use strict";
const key = document.body.dataset.job,
  base = "/api/v1/documents/" + key,
  jobURL = "/api/jobs/" + key;
let doc,
  page = 1,
  zoom = 1,
  mode = "PDF",
  tab = "Checklist",
  area = null,
  observer,
  selection = false,
  writing = false,
  chatText = "",
  scope = "page",
  requesting = false,
  follow = false;
let rawMode = "source";
const deferredSheets = new Set();
let sheetLoad = 0;
function toggleRaw() {
  rawMode =
    rawMode === "source"
      ? "raw"
      : rawMode === "raw" && row().right
        ? "right"
        : "source";
  paint(anchor());
}
const scrolls = [$("srcPages"), $("outPages")],
  view = () => scrolls.find((v) => v.clientWidth);
const row = () => doc.pages[page - 1];
const mobile = () => innerWidth <= 780;
function panel() {
  document.body.classList.toggle("closed");
  sessionStorage.setItem(
    "closed",
    document.body.classList.contains("closed") ? "1" : "0",
  );
}
function width(w) {
  const clamped = Math.min(650, Math.max(280, w), innerWidth * 0.48);
  document.documentElement.style.setProperty("--side", clamped + "px");
  localStorage.setItem("sidebar", clamped);
}
$("grip").onpointerdown = (e) => {
  e.preventDefault();
  $("grip").setPointerCapture(e.pointerId);
  $("grip").onpointermove = (ev) => width(innerWidth - ev.clientX);
};
$("grip").onlostpointercapture = () => ($("grip").onpointermove = null);
$("grip").onkeydown = (e) => {
  if (["ArrowLeft", "ArrowRight"].includes(e.key))
    width(
      document.querySelector(".side").offsetWidth +
        (e.key === "ArrowLeft" ? 20 : -20),
    );
};
const formatCache = new Map();
let formatRevision, lastFormatKey;
function updateScanFormats() {
  if (formatRevision !== doc.rev) {
    formatCache.clear();
    formatRevision = doc.rev;
  }
  const sourceKind = rawMode === "right" && !row().right ? "raw" : rawMode;
  const requestKey = [doc.rev, page, sourceKind].join("/");
  if (requestKey === lastFormatKey) return;
  lastFormatKey = requestKey;
  for (const [id, kind] of [
    ["sourceFormat", sourceKind],
    ["outputFormat", "output"],
  ]) {
    const url =
      base + "/pages/" + page + "/" + kind + "?rev=" + doc.rev + "&info=true";
    const label = $(id);
    label.textContent = "Loading…";
    if (!formatCache.has(url)) {
      formatCache.set(
        url,
        api(url).catch(() => {
          formatCache.delete(url);
          return null;
        }),
      );
    }
    formatCache.get(url).then((info) => {
      if (requestKey !== lastFormatKey) return;
      if (!info) {
        label.textContent = "Scan format unavailable";
        return;
      }
      if (!info.dpi.length) {
        label.textContent = "No raster DPI";
        label.title = "This page has no embedded raster images";
        return;
      }
      const dpi = info.dpi.map(([x, y]) =>
        x === y ? String(x) : x + " × " + y,
      );
      const modes = info.modes.join(" / ") || "Unknown color mode";
      label.title = dpi.join(", ") + " dpi · " + modes;
      label.textContent =
        (dpi.length === 1 ? dpi[0] + " dpi" : "Mixed DPI") + " · " + modes;
    });
  }
}

function updateToolbar() {
  updateScanFormats();
  $("number").value = page;
  $("total").textContent = "/ " + doc.pages.length;
  $("zoom").textContent =
    zoom === 1 ? "Fit width" : Math.round(100 * zoom) + "%";
  $("undo").disabled = !doc.undo || writing;
  $("redo").disabled = !doc.redo || writing;
  $("revision").textContent =
    doc.published === doc.cursor ? "Published" : "Draft";
  $("revision").className =
    "badge " + (doc.published === doc.cursor ? "" : "amber");
  $("publish").disabled = doc.published === doc.cursor || writing;
  const r = row(),
    label = rawMode === "right" && r.right ? r.right : [r.source, r.number];
  $("sourceName").textContent = label[0] + " · p. " + label[1];
  $("raw").textContent =
    rawMode === "source"
      ? "Full scan"
      : rawMode === "raw" && r.right
        ? "Right half"
        : "Align";
  const f = r.info;
  $("detail").textContent =
    "Page " +
    page +
    " · " +
    (f.kind || "Edited scan") +
    " · " +
    (f.encoding || "Source") +
    (f.folio ? " · Printed " + f.folio : "") +
    " · " +
    doc.notes.filter((n) => n.page === page && !n.resolved).length +
    " open notes";
  if ($("scope")) $("scope").options[0].textContent = "Page " + page;
}
function jump(n, offset = 0) {
  page = Math.min(doc.pages.length, Math.max(1, Math.trunc(n) || 1));
  area = null;
  clearMarks();
  for (let v of scrolls) {
    let el = v.children[page - 1];
    v.scrollTop = el.offsetTop - 16 + offset * el.offsetHeight;
  }
  updateToolbar();
  sessionStorage.setItem("p" + key, page);
}
function sync(v) {
  if (!v.clientWidth) return;
  const other = scrolls[1 - scrolls.indexOf(v)];
  if (Math.abs(other.scrollTop - v.scrollTop) > 1)
    other.scrollTop = v.scrollTop;
  if (Math.abs(other.scrollLeft - v.scrollLeft) > 1)
    other.scrollLeft = v.scrollLeft;
  const limit = v.scrollTop + v.clientHeight * 0.36;
  let lo = 0,
    hi = v.children.length;
  while (lo + 1 < hi) {
    const i = (lo + hi) >> 1;
    if (v.children[i].offsetTop < limit) lo = i;
    else hi = i;
  }
  if (lo + 1 !== page) {
    page = lo + 1;
    area = null;
    clearMarks();
    updateToolbar();
    sessionStorage.setItem("p" + key, page);
  }
}
for (const v of scrolls) {
  v.onscroll = () => sync(v);
  v.onwheel = (e) => {
    if (e.ctrlKey) {
      e.preventDefault();
      const b = v.getBoundingClientRect();
      scale(e.deltaY < 0 ? 0.25 : -0.25, e.clientX - b.x, e.clientY - b.y);
    }
  };
}
function anchor(x, y) {
  const v = view();
  x = x ?? v.clientWidth / 2;
  y = y ?? v.clientHeight / 2;
  let el = v.children[page - 1];
  return {
    x,
    y,
    rx: (v.scrollLeft + x - el.offsetLeft) / el.offsetWidth,
    ry: (v.scrollTop + y - el.offsetTop) / el.offsetHeight,
  };
}
function moveTo(a) {
  for (let v of scrolls) {
    let el = v.children[page - 1];
    v.scrollLeft = el.offsetLeft + el.offsetWidth * a.rx - a.x;
    v.scrollTop = el.offsetTop + el.offsetHeight * a.ry - a.y;
  }
}
let zoomTimer;
function scale(d, x, y) {
  let a = anchor(x, y);
  zoom = d ? Math.min(5, Math.max(0.5, zoom + d)) : 1;
  for (const pane of scrolls) {
    pane.classList.toggle("zoomed", zoom > 1);
    for (const sheet of pane.children) sheet.style.width = zoom * 94 + "%";
  }
  moveTo(a);
  updateToolbar();
  clearTimeout(zoomTimer);
  zoomTimer = setTimeout(() => {
    for (const pane of scrolls)
      sharpen(pane.children[page - 1]?.querySelector("img"));
  }, 220);
}
function textSVG(data, w, h) {
  let svg =
    '<svg viewBox="0 0 ' + w + " " + h + '" preserveAspectRatio="none">';
  let idx = 0;
  for (let line of data) {
    let [a, b, , c] = line.quad,
      u = b[0] - a[0],
      v = b[1] - a[1],
      m = c[0] - a[0],
      n = c[1] - a[1],
      len = Math.hypot(u, v),
      ht = Math.hypot(m, n);
    const editable = line.origin !== "native";
    const lineIndex = editable ? idx++ : null;
    if (!len || !ht) continue;
    if (!editable && mode === "OCR only") continue;
    let color =
      mode === "Overlay" ? "#b52011" : editable ? "#1c2e3d" : "#25689b";
    svg +=
      '<text transform="matrix(' +
      [u / len, v / len, m / ht, n / ht, ...a].join(" ") +
      ')" y="' +
      ht * 0.84 +
      '" fill="' +
      color +
      '" font-size="' +
      ht * 0.9 +
      '" textLength="' +
      len +
      '" lengthAdjust="spacingAndGlyphs" ' +
      (editable
        ? 'data-line="' + lineIndex + '" data-height="' + ht + '"'
        : "") +
      ">" +
      esc(line.text) +
      "</text>";
  }
  return svg + "</svg>";
}
function imageUrl(n, kind, dpi, overlay = false) {
  return (
    base +
    "/pages/" +
    n +
    "/" +
    kind +
    "?rev=" +
    doc.rev +
    "&dpi=" +
    dpi +
    "&jpeg=true" +
    (overlay ? "&overlay=true" : "")
  );
}
function sharpen(image) {
  if (!image?.isConnected || !image.naturalWidth) return;
  const sheet = image.closest(".paper");
  const n = Number(sheet.dataset.n);
  if (n !== page) return;
  const requested =
    (72 * sheet.clientWidth * devicePixelRatio) / doc.pages[n - 1].size[0];
  const dpi = Math.min(320, Math.ceil(requested / 64) * 64);
  if (dpi <= Number(image.dataset.dpi)) return;
  image.dataset.dpi = dpi;
  const detail = new Image();
  detail.onload = () => {
    if (image.isConnected && Number(image.dataset.dpi) === dpi)
      image.src = detail.src;
  };
  detail.src = imageUrl(
    n,
    image.dataset.kind,
    dpi,
    image.dataset.overlay === "1",
  );
}
async function loadSheet(el) {
  if (!el.isConnected || el.dataset.loaded) return;
  const load = String(++sheetLoad);
  el.dataset.loaded = load;
  let n = +el.dataset.n,
    src = el.parentNode === scrolls[0],
    r = doc.pages[n - 1],
    m = mode;
  if (src || m !== "OCR only") {
    let im = new Image();
    im.alt = src ? "Source page " + n : "Output page " + n;
    im.dataset.kind = src
      ? rawMode === "right" && !r.right
        ? "raw"
        : rawMode
      : "output";
    im.dataset.dpi = 96;
    im.addEventListener("load", () => sharpen(im), { once: true });
    im.dataset.overlay = !src && m === "Overlay" ? "1" : "0";
    im.src = imageUrl(n, im.dataset.kind, 96, im.dataset.overlay === "1");
    if (src && (rawMode !== "source" || r.right)) {
      im.style.objectFit = "contain";
    } else if (src) {
      const [x, y, right, bottom] = r.region;
      Object.assign(im.style, {
        width: 100 / (right - x) + "%",
        height: 100 / (bottom - y) + "%",
        left: (-100 * x) / (right - x) + "%",
        top: (-100 * y) / (bottom - y) + "%",
      });
    }
    if (!src && m === "Overlay") im.style.opacity = 0.45;
    el.append(im);
  }
  if (!src && m !== "PDF") {
    const revision = doc.rev;
    const response = await fetch(base + "/pages/" + n + "/lines?rev=" + revision);
    const result = await response.json().catch(() => null);
    if (!el.isConnected || el.dataset.loaded !== load || mode !== m) return;
    if (doc.rev !== revision || (response.status === 409 && writing)) {
      // A draft edit can overtake a passive overlay read. Reload the sheet
      // after the edit settles and use the new revision for its geometry.
      if (writing) deferredSheets.add(el);
      else reloadSheet(el);
      return;
    }
    const lines = apiResult(response.status, result);
    el.insertAdjacentHTML("beforeend", textSVG(lines, ...r.size));
  }
  if (!src || rawMode === "source") marks(el);
}
function reloadSheet(el) {
  if (!el.isConnected || !el.dataset.loaded) return;
  el.replaceChildren();
  delete el.dataset.loaded;
  loadSheet(el);
}
function paint(a) {
  clearOCRSelection();
  $("mode").innerHTML = ["PDF", "OCR only", "Overlay"]
    .map((s) => btn(s, "setMode('" + s + "')", mode === s ? "on" : ""))
    .join("");
  observer?.disconnect();
  observer = new IntersectionObserver(
    (entries) => {
      for (let item of entries) {
        const el = item.target;
        if (item.isIntersecting) loadSheet(el);
        else if (!el.dataset.textDrag) {
          el.replaceChildren();
          delete el.dataset.loaded;
        }
      }
    },
    { rootMargin: "500px" },
  );
  for (let v of scrolls) {
    v.classList.toggle("zoomed", zoom > 1);
    v.innerHTML = doc.pages
      .map(
        (r, i) =>
          '<div class="paper" data-n="' +
          (i + 1) +
          '" style="overflow:hidden;width:' +
          zoom * 94 +
          "%;aspect-ratio:" +
          r.size[0] +
          "/" +
          r.size[1] +
          '"></div>',
      )
      .join("");
    for (const el of v.children) observer.observe(el);
  }
  if (a) moveTo(a);
  else jump(page);
  updateToolbar();
}
function setMode(m) {
  let a = anchor();
  mode = m;
  paint(a);
}
function clearMarks() {
  document.querySelectorAll(".drawing").forEach((el) => el.remove());
}
function box(el, r, cls = "") {
  const [x, y, a, b] = r;
  el.insertAdjacentHTML(
    "beforeend",
    '<div class="mark ' +
      cls +
      '" style="left:' +
      x * 100 +
      "%;top:" +
      y * 100 +
      "%;width:" +
      (a - x) * 100 +
      "%;height:" +
      (b - y) * 100 +
      '%"></div>',
  );
}
function marks(el) {
  for (let n of doc.notes)
    if (n.page == el.dataset.n && n.rect && !n.resolved) box(el, n.rect);
}
function selectArea() {
  clearOCRSelection();
  selection = !selection;
  document.body.classList.toggle("selecting", selection);
  $("region").classList.toggle("primary", selection);
  if (selection) {
    area = null;
    clearMarks();
    toast("Drag a rectangle on either page.");
  }
}
for (let v of scrolls) {
  v.addEventListener("pointerdown", (e) => {
    const el = e.target.closest(".paper");
    if (!el || !selection || e.detail >= 2) return;
    if (rawMode !== "source" && v === scrolls[0])
      return toast("Align the full scan before selecting a region.");
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    const b = el.getBoundingClientRect(),
      x = (e.clientX - b.x) / b.width,
      y = (e.clientY - b.y) / b.height;
    el.onpointermove = (ev) => {
      const a = Math.max(0, Math.min(1, (ev.clientX - b.x) / b.width)),
        c = Math.max(0, Math.min(1, (ev.clientY - b.y) / b.height));
      area = [Math.min(x, a), Math.min(y, c), Math.max(x, a), Math.max(y, c)];
      clearMarks();
      for (let p of scrolls) box(p.children[el.dataset.n - 1], area, "drawing");
    };
    el.onpointerup = () => {
      el.onpointermove = null;
      selectArea();
      page = +el.dataset.n;
      updateToolbar();
      if (!area || area[2] - area[0] < 0.01 || area[3] - area[1] < 0.01) {
        area = null;
        return;
      }
      show(
        "Selected area · page " + page,
        '<div class="row">' +
          btn("Add note", "note()") +
          btn("Crop to area", "edit({action:'crop',page,rect:area})") +
          btn("Add red annotation", "annotate()") +
          btn("Ask assistant", "askAbout('Review this selected area.')") +
          "</div>",
      );
    };
  });
  v.addEventListener("pointerdown", (event) => {
    if (
      placingText ||
      selection ||
      zoom <= 1 ||
      event.button !== 0 ||
      event.target.closest("[data-line], .ocr-handles") ||
      !event.target.closest(".paper")
    )
      return;
    const { clientX: x, clientY: y, pointerId } = event;
    const left = v.scrollLeft,
      top = v.scrollTop;
    function drag(move) {
      if (!v.hasPointerCapture(pointerId)) {
        if (Math.hypot(move.clientX - x, move.clientY - y) < 5) return;
        v.setPointerCapture(pointerId);
        v.classList.add("panning");
      }
      v.scrollLeft = left + x - move.clientX;
      v.scrollTop = top + y - move.clientY;
    }
    function stop() {
      v.classList.remove("panning");
      v.removeEventListener("pointermove", drag);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    }
    v.addEventListener("pointermove", drag);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
  });
  v.addEventListener("click", (event) => {
    if (!placingText) {
      if (selection || event.target.closest(".ocr-handles")) return;
      const line = event.target.closest("[data-line]");
      if (line && v === scrolls[1]) selectOCRLine(line);
      else clearOCRSelection();
      return;
    }
    const sheet = event.target.closest(".paper");
    if (!sheet || v !== scrolls[1]) return;
    stopPlacingText();
    addTextAt(sheet, event.clientX, event.clientY);
  });
  v.addEventListener("dblclick", (event) => {
    const sheet = event.target.closest(".paper");
    if (!sheet || placingText) return;
    if (v === scrolls[0] && rawMode !== "source") {
      toast("Double-click the Output page or switch the source to Align.");
      return;
    }
    if (selection) selectArea();
    const line = event.target.closest("[data-line]");
    if (line) {
      correctLine(
        Number(line.dataset.line),
        line.textContent,
        Number(sheet.dataset.n),
      );
      return;
    }
    addTextAt(sheet, event.clientX, event.clientY);
  });
}

let placingText = false;
function stopPlacingText() {
  placingText = false;
  document.body.classList.remove("placing-text");
}
function placeText() {
  if (selection) selectArea();
  placingText = true;
  document.body.classList.remove("sourceOnly");
  document.body.classList.add("placing-text");
  modal.close();
  toast(
    "Click the Output page where you want to add text. Press Escape to cancel.",
  );
}
let cancelTextDrag = null;
document.addEventListener("keydown", (event) => {
  if (
    !doc ||
    modal.open ||
    event.target.closest("input, textarea, select, [contenteditable]")
  )
    return;
  if (event.key === "Escape") {
    cancelTextDrag?.();
    stopPlacingText();
    clearOCRSelection();
    if (selection) selectArea();
  } else if (!writing && !cancelTextDrag) {
    const key = event.key.toLowerCase();
    if (
      (event.ctrlKey || event.metaKey) &&
      !event.altKey &&
      ["z", "y"].includes(key)
    ) {
      event.preventDefault();
      const action = key === "y" || event.shiftKey ? "redo" : "undo";
      if (doc[action]) edit({ action });
    } else if (key === "delete" || key === "backspace") {
      const line = scrolls[1].querySelector(".ocr-handles")?.ocrLine;
      if (line?.isConnected) {
        event.preventDefault();
        saveOCRTransform(line, "", null);
      }
    }
  }
});

function addTextAt(sheet, clientX, clientY) {
  const n = Number(sheet.dataset.n);
  const bounds = sheet.getBoundingClientRect();
  const x = Math.min(0.95, (clientX - bounds.left) / bounds.width);
  const y = Math.min(0.96, (clientY - bounds.top) / bounds.height);
  const rect = [x, y, Math.min(0.995, x + 0.6), Math.min(0.995, y + 0.03)];
  show(
    "Add text · page " + n,
    field("newText", "Text", "") +
      select(
        "textLayer",
        "Text layer",
        { ocr: "Hidden searchable text", visible: "Visible PDF text" },
        mode === "PDF" ? "visible" : "ocr",
      ) +
      btn(
        "Apply to draft",
        "edit({action:'add_text',page:" +
          n +
          ",rect:" +
          JSON.stringify(rect) +
          ",text:$('newText').value,visible:$('textLayer').value==='visible'})",
        "primary",
      ),
  );
  $("newText").focus();
}

function clearOCRSelection() {
  scrolls[1].querySelector(".ocr-handles")?.remove();
}

function saveOCRTransform(line, text, quad) {
  return edit({
    action: "correct",
    page: Number(line.closest(".paper").dataset.n),
    line: Number(line.dataset.line),
    before: line.textContent,
    text,
    ...(quad ? { quad } : {}),
  });
}

function overlapsSheet(points, { width, height }) {
  const [a, b, , d] = points;
  const axes = [
    [1, 0],
    [0, 1],
    [a.y - b.y, b.x - a.x],
    [a.y - d.y, d.x - a.x],
  ];
  return axes.every(([x, y]) => {
    const text = points.map((p) => x * p.x + y * p.y);
    const page = [0, x * width, y * height, x * width + y * height];
    return (
      Math.min(...text) < Math.max(...page) &&
      Math.max(...text) > Math.min(...page)
    );
  });
}

function fitTextToSheet(points, { width, height }) {
  const xs = points.map((p) => p.x),
    ys = points.map((p) => p.y);
  const dx =
    Math.max(0, 0.02 - Math.min(...xs)) -
    Math.max(0, Math.max(...xs) - width + 0.02);
  const dy =
    Math.max(0, 0.02 - Math.min(...ys)) -
    Math.max(0, Math.max(...ys) - height + 0.02);
  return points.map(({ x, y }) => [x + dx, y + dy]);
}

function selectOCRLine(line) {
  clearOCRSelection();
  const svg = line.ownerSVGElement;
  const sheet = svg.closest(".paper");
  const width = Number(line.getAttribute("textLength"));
  const height = Number(line.dataset.height);
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const transform = line.getAttribute("transform");
  const original = line.transform.baseVal.getItem(0).matrix;
  const matrix = new DOMMatrix([
    original.a,
    original.b,
    original.c,
    original.d,
    original.e,
    original.f,
  ]);
  const bounds = svg.viewBox.baseVal;
  const screen = svg.getScreenCTM();
  const grip = 6 / Math.hypot(screen.a, screen.b);
  const topHandle = -grip * 6;
  const top = new DOMPoint(width / 2, topHandle).matrixTransform(matrix);
  const rotationY =
    top.x >= 0 && top.y >= 0 && top.x < bounds.width && top.y < bounds.height
      ? topHandle
      : height + grip * 6;
  group.classList.add("ocr-handles");
  group.ocrLine = line;
  group.setAttribute("transform", transform);
  const sides = [
    ["left", 0, height / 2],
    ["right", width, height / 2],
    ["top", width / 2, 0],
    ["bottom", width / 2, height],
  ];
  group.innerHTML = `<rect data-grip="move" width="${width}" height="${height}"><title>Drag to move</title></rect>
    <line x1="${width / 2}" x2="${width / 2}" y1="${rotationY < 0 ? 0 : height}" y2="${rotationY}"/>
    <circle data-grip="rotate" cx="${width / 2}" cy="${rotationY}" r="${grip}"><title>Drag to rotate</title></circle>
    ${sides.map(([side, x, y]) => `<rect data-grip="${side}" x="${x - grip}" y="${y - grip}" width="${grip * 2}" height="${grip * 2}"><title>Drag to resize from the ${side}</title></rect>`).join("")}`;
  svg.append(group);
  group.ondblclick = (event) => {
    event.stopPropagation();
    if (event.target.dataset.grip === "move")
      correctLine(
        Number(line.dataset.line),
        line.textContent,
        Number(sheet.dataset.n),
      );
  };

  group.onpointerdown = (event) => {
    const target = event.target;
    const action = target.dataset.grip;
    if (!action || event.button !== 0 || writing) return;
    event.stopPropagation();
    const inverse = svg.getScreenCTM().inverse();
    const toPage = (e) =>
      new DOMPoint(e.clientX, e.clientY).matrixTransform(inverse);
    const start = toPage(event);
    const localInverse = matrix.inverse();
    const localStart = start.matrixTransform(localInverse);
    const center = new DOMPoint(width / 2, height / 2).matrixTransform(matrix);
    const angleAt = (p) => Math.atan2(p.y - center.y, p.x - center.x);
    let lastAngle = angleAt(start);
    let rotation = 0;
    const deadZone = Math.hypot(start.x - center.x, start.y - center.y) / 4;
    let quad = null;
    let offPage = false;
    let blip;
    let dragging = false;
    target.setPointerCapture(event.pointerId);
    cancelTextDrag = () => {
      quad = null;
      offPage = false;
      target.onlostpointercapture?.();
      if (target.hasPointerCapture(event.pointerId))
        target.releasePointerCapture(event.pointerId);
    };
    sheet.dataset.textDrag = "1";
    target.onpointermove = (move) => {
      if (
        !dragging &&
        Math.hypot(move.clientX - event.clientX, move.clientY - event.clientY) <
          3
      )
        return;
      dragging = true;
      const position = toPage(move);
      let next;
      if (action === "rotate") {
        if (
          Math.hypot(position.x - center.x, position.y - center.y) < deadZone
        ) {
          lastAngle = null;
          return;
        }
        const angle = angleAt(position);
        if (lastAngle !== null) {
          const delta = angle - lastAngle;
          rotation += Math.atan2(Math.sin(delta), Math.cos(delta));
        }
        lastAngle = angle;
        next = new DOMMatrix()
          .translate(center.x, center.y)
          .rotate((rotation * 180) / Math.PI)
          .translate(-center.x, -center.y)
          .multiply(matrix);
      } else if (action === "move") {
        next = new DOMMatrix()
          .translate(position.x - start.x, position.y - start.y)
          .multiply(matrix);
      } else {
        const local = position.matrixTransform(localInverse);
        const dx = local.x - localStart.x,
          dy = local.y - localStart.y;
        const left = action === "left" ? Math.min(width - 1, dx) : 0;
        const top = action === "top" ? Math.min(height - 1, dy) : 0;
        const right = action === "right" ? Math.max(1, width + dx) : width;
        const bottom = action === "bottom" ? Math.max(1, height + dy) : height;
        next = matrix
          .translate(left, top)
          .scale((right - left) / width, (bottom - top) / height);
      }
      const corners = [
        [0, 0],
        [width, 0],
        [width, height],
        [0, height],
      ];
      const points = corners.map(([x, y]) =>
        new DOMPoint(x, y).matrixTransform(next),
      );
      if (
        action !== "move" &&
        !points.every(
          (p) =>
            p.x >= 0 && p.y >= 0 && p.x < bounds.width && p.y < bounds.height,
        )
      )
        return;
      if (action === "move") {
        offPage = !overlapsSheet(points, bounds);
        quad = offPage ? null : fitTextToSheet(points, bounds);
        group.classList.toggle("ocr-off-page", offPage);
        line.classList.toggle("ocr-off-page", offPage);
        if (offPage && !blip) {
          blip = document.createElement("span");
          blip.className = "ocr-trash-blip";
          document.body.append(blip);
        }
        if (blip) {
          blip.style.left = move.clientX + "px";
          blip.style.top = move.clientY + "px";
          blip.classList.toggle("active", offPage);
        }
      } else {
        quad = points.map(({ x, y }) => [x, y]);
      }
      const preview =
        "matrix(" +
        [next.a, next.b, next.c, next.d, next.e, next.f].join(" ") +
        ")";
      group.setAttribute("transform", preview);
      line.setAttribute("transform", preview);
    };
    target.onpointercancel = () => {
      quad = null;
      offPage = false;
    };
    target.onlostpointercapture = () => {
      target.onpointermove = null;
      target.onpointercancel = null;
      target.onlostpointercapture = null;
      cancelTextDrag = null;
      delete sheet.dataset.textDrag;
      blip?.remove();
      const restorePreview = () => {
        group.classList.remove("ocr-off-page");
        line.classList.remove("ocr-off-page");
        line.setAttribute("transform", transform);
        group.setAttribute("transform", transform);
      };
      if (offPage || quad) {
        saveOCRTransform(line, offPage ? "" : line.textContent, quad).catch(
          (error) => {
            restorePreview();
            toast(error.message);
          },
        );
      } else restorePreview();
    };
  };
}

function correctLine(index, before, p) {
  show(
    "Correct OCR · page " + p,
    field("line", "Text", before) +
      btn(
        "Apply to draft",
        "edit({action:'correct',page:" +
          p +
          ",line:" +
          index +
          ",before:" +
          JSON.stringify(before) +
          ",text:$('line').value})",
        "primary",
      ),
  );
}
function note(id) {
  const item = doc.notes.find((n) => n.id === id);
  show(
    "Page note · " + (item?.page || page),
    '<label>Review note<textarea id="nt" rows="5">' +
      esc(item?.text) +
      "</textarea></label>" +
      btn(
        "Save note",
        "edit({action:'note',page,id:" +
          JSON.stringify(id) +
          ",rect:area,text:$('nt').value})",
        "primary",
      ),
  );
}
function annotate() {
  show(
    "Visible annotation",
    field("anno", "Red text", "") +
      btn(
        "Insert",
        "edit({action:'annotate',page,rect:area||undefined,text:$('anno').value})",
        "primary",
      ),
  );
}
async function edit(op, confirmed = false, fromChat = false) {
  if (writing) return;
  let risky =
    op.action === "remove" ||
    op.action === "stitch" ||
    (op.end && op.end !== op.page);
  if (
    risky &&
    !confirmed &&
    !confirm(
      "Preview this change to the draft\n" +
        JSON.stringify(op, null, 2) +
        "\nApply?",
    )
  )
    return;
  let position;
  if (["add_text", "correct"].includes(op.action)) {
    page = op.page;
    position = anchor();
  }
  const old = doc.pages[page - 1]?.id;
  const textSheet =
    ["add_text", "correct"].includes(op.action) && mode !== "PDF"
      ? scrolls[1].querySelector('.paper[data-n="' + op.page + '"]')
      : null;
  const textMode = mode;
  modal.close();
  writing = true;
  updateToolbar();
  toast("Working…", 0);
  try {
    doc = await api(base + "/edit", {
      rev: doc.rev,
      op,
      assistant: fromChat,
      confirmed: !!(risky || confirmed),
    });
    let i = doc.pages.findIndex((r) => r.id === old);
    page = i < 0 ? Math.min(page, doc.pages.length) : i + 1;
    if (
      textSheet?.isConnected &&
      textSheet.querySelector("svg") &&
      mode === textMode
    ) {
      const lines = await api(
        base + "/pages/" + op.page + "/lines?rev=" + doc.rev,
      );
      if (
        textSheet.isConnected &&
        textSheet.querySelector("svg") &&
        mode === textMode
      ) {
        // The background in Overlay excludes app-authored text. Only the text layer changes.
        textSheet.querySelector("svg").outerHTML = textSVG(
          lines,
          ...doc.pages[op.page - 1].size,
        );
        if (op.quad) {
          const editable = lines.filter((line) => line.origin !== "native");
          const requested = op.quad[0];
          const nearest = editable.reduce((best, line, index) => {
            if (line.text !== op.text) return best;
            const distance = Math.hypot(
              line.quad[0][0] - requested[0],
              line.quad[0][1] - requested[1],
            );
            return !best || distance < best.distance
              ? { index, distance }
              : best;
          }, null);
          const selected =
            nearest &&
            textSheet.querySelector('[data-line="' + nearest.index + '"]');
          if (selected) selectOCRLine(selected);
        }
      }
    } else {
      paint(position);
    }
    renderSide();
    toast(
      op.action === "publish"
        ? "Published and verified"
        : op.action === "discard"
          ? "Draft discarded"
          : "Saved",
    );
  } finally {
    writing = false;
    for (const sheet of deferredSheets) reloadSheet(sheet);
    deferredSheets.clear();
    updateToolbar();
  }
}
function publishDraft() {
  if (
    confirm(
      "Publish " +
        doc.pages.length +
        " pages and update the original archive if needed? Previous versions will remain available.",
    )
  )
    edit({ action: "publish" });
}
function versions() {
  show(
    "Versions",
    btn(
      "Discard draft",
      "if(confirm('Return to the published version?'))edit({action:'discard'})",
    ) +
      "<div>" +
      doc.versions
        .map(
          (v, i) =>
            '<div class="order row"><span class="flex">' +
            esc(v.label) +
            (i === doc.published ? " · Published" : "") +
            (i === doc.cursor ? " · Current" : "") +
            "<br><small>" +
            new Date(v.when * 1000).toLocaleString() +
            "</small></span>" +
            btn("Restore", 'edit({action:"restore",version:' + i + "})") +
            "</div>",
        )
        .reverse()
        .join("") +
      "</div>",
  );
}
async function attach() {
  const f = $("attachment").files[0];
  if (!f) return;
  const data = new FormData();
  data.append("file", f);
  data.append("at", $("at").value);
  data.append("replace", $("method").value === "replace");
  data.append("rev", doc.rev);
  modal.close();
  toast("Reading attachment and running OCR…", 0);
  doc = await api(base + "/attach", data);
  page = Number(data.get("at"));
  paint();
  renderSide();
  toast("Attachment saved to draft");
}
let rescanMatch;
async function matchRescan(file) {
  if (!file || writing) return;
  const data = new FormData();
  data.append("file", file);
  data.append("rev", doc.rev);
  writing = true;
  updateToolbar();
  toast("Looking for the matching page…", 0);
  try {
    rescanMatch = await api(base + "/rescan", data);
    toast("");
    rescanPreview(0);
  } finally {
    writing = false;
    updateToolbar();
  }
}
function rescanPreview(index) {
  const scan = rescanMatch.matches[index];
  const candidate = scan.candidates[0];
  const preferred = scan.ambiguous ? null : candidate;
  const opts = Object.fromEntries(scan.candidates.map(({page, evidence}) =>
    [page, "PDF page " + page + " · " + evidence]));
  const scans = Object.fromEntries(rescanMatch.matches.map((m, i) =>
    [i, "Rescan page " + m.scan]));
  show("Compare replacement scan",
    '<div class="row">' +
    (rescanMatch.matches.length > 1 ? select("scanChoice", "Rescan page", scans, index) : "") +
    (candidate ? select("matches", "Suggested page",
      scan.ambiguous ? {"":"Choose a match", ...opts} : opts,
      preferred?.page ?? "") :
      "<p>No confident match. Enter the PDF page you want to replace.</p>") +
    field("targetPage", "PDF page to replace", scan.ambiguous ? "" : preferred?.page ?? page, "number") +
    select("rescanTurn", "Rescan rotation", {0:"As scanned", 90:"90°", 180:"180°", 270:"270°"}, preferred?.turn ?? 0) +
    '</div><div class="rescan-pair"><div><b>Current PDF</b><a id="rescanOldLink" target="_blank" rel="noopener"><img id="rescanOld" alt="Open current page at full preview size"></a></div>' +
    '<div><b>Replacement scan</b><a id="rescanNewLink" target="_blank" rel="noopener"><img id="rescanNew" alt="Open replacement at full preview size"></a></div></div>' +
    '<div class="row">' + btn("Replace in draft", "applyRescan(" + index + ")", "primary") +
    btn("Cancel", "modal.close()") + "</div>");
  const refresh = () => {
    const n = Number($("targetPage").value);
    $("rescanOld").src = n >= 1 && n <= doc.pages.length
      ? base + "/pages/" + n + "/output?dpi=96&rev=" + rescanMatch.rev : "";
    $("rescanNew").src = base + "/rescan/" + rescanMatch.token + "/" + scan.scan +
      "?rev=" + rescanMatch.rev + "&turn=" + $("rescanTurn").value;
    $("rescanNewLink").href = $("rescanNew").src;
    if (n >= 1 && n <= doc.pages.length) $("rescanOldLink").href = $("rescanOld").src;
    else $("rescanOldLink").removeAttribute("href");
  };
  if ($("scanChoice")) $("scanChoice").onchange = e => rescanPreview(Number(e.target.value));
  if ($("matches")) $("matches").onchange = e => {
    $("targetPage").value = e.target.value;
    $("rescanTurn").value = scan.candidates.find(c => c.page === Number(e.target.value))?.turn ?? 0;
    refresh();
  };
  $("rescanTurn").onchange = $("targetPage").oninput = refresh;
  refresh();
}
async function applyRescan(index) {
  if (writing) return;
  const at = Number($("targetPage").value);
  if (!Number.isInteger(at) || at < 1 || at > doc.pages.length) {
    toast("Choose a PDF page within this document.");
    return;
  }
  const data = new FormData();
  data.append("at", at);
  data.append("scan_page", rescanMatch.matches[index].scan);
  data.append("turn", $("rescanTurn").value);
  data.append("rev", rescanMatch.rev);
  writing = true;
  updateToolbar();
  modal.close();
  toast("Running OCR on the replacement page…", 0);
  try {
    doc = await api(base + "/rescan/" + rescanMatch.token + "/apply", data);
    page = at;
    paint();
    renderSide();
    toast("Replaced in the draft. Publish when ready.");
  } finally {
    writing = false;
    updateToolbar();
  }
}
function rescan(at = page) {
  show(
    "Attach a rescan",
    '<label>Scan<input type="file" id="attachment" accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff"></label>' +
      btn("Find matching page", "matchRescan($('attachment').files[0])", "primary") +
      select(
        "method",
        "Operation",
        { insert: "Insert before", replace: "Replace one page" },
        "insert",
      ) +
      field(
        "at",
        "Page number · " + (doc.pages.length + 1) + " appends",
        at,
        "number",
      ) +
      btn("Apply at this page", "attach()"),
  );
}
function overview(first = 24 * Math.floor((page - 1) / 24) + 1) {
  const last = Math.min(first + 23, doc.pages.length);
  show(
    "Page overview · " + first + "–" + last,
    '<div class="row">' +
      (first > 1 ? btn("Previous 24", "overview(" + Math.max(1, first - 24) + ")") : "") +
      (last < doc.pages.length
        ? btn("Next 24", "overview(" + (first + 24) + ")")
        : "") +
      '</div><img id="contactSheet" class="contact-sheet" alt="Draft page thumbnails in PDF order" src="' +
      base +
      "/overview?first=" +
      first +
      "&amp;rev=" +
      doc.rev +
      '">',
  );
  $("contactSheet").onclick = (event) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const columns = 4,
      rows = Math.ceil((last - first + 1) / columns);
    const column = Math.min(
      columns - 1,
      Math.floor((columns * (event.clientX - bounds.x)) / bounds.width),
    );
    const row = Math.min(
      rows - 1,
      Math.floor((rows * (event.clientY - bounds.y)) / bounds.height),
    );
    const n = first + row * columns + column;
    if (n <= last) {
      modal.close();
      jump(n);
    }
  };
}

function swapReviewPair(index) {
  const finding = doc.findings[index];
  if (!finding?.suggested_swap) return;
  if (confirm(finding.message + "\n\nSwap these pages in the draft?")) {
    edit({action: "move", page: finding.page + 1, to: finding.page});
  }
}

function toolsMenu() {
  show(
    "Document tools",
    '<div class="row">' +
      btn("Page overview", "overview()") +
      btn("Bookmarks", "bookmarks()") +
      btn("Versions", "versions()") +
      btn("Attach scan", "rescan()") +
      btn("Metadata", "metadata()") +
      btn("Save report", "report()") +
      btn("Add text", "placeText()") +
      btn("Red annotation", "annotate()") +
      btn("Recheck", "edit({action:'recheck'})") +
      '</div><h3>Page range</h3><div class="row">' +
      field("from", "First page", page, "number") +
      field("last", "Last page", page, "number") +
      "</div>" +
      select(
        "tool",
        "Action",
        {
          rotate: "Rotate",
          move: "Move",
          duplicate: "Duplicate",
          remove: "Remove",
          crop: "Crop to selected region",
          split: "Split into left and right pages",
          stitch: "Stitch with next page",
          ocr: "Run OCR again",
          restore_color: "Restore scan colors",
          recompress: "Recompress from original",
        },
        "rotate",
      ) +
      '<div id="arg"></div>' +
      btn("Apply to draft", "applyTool()", "primary") +
      '<h3>Published files</h3><div class="row">' +
      download(activeJob, "pdf", "PDF") +
      download(activeJob, "original-archive", "Original .7z") +
      btn("Rename", "manage('rename')") +
      btn("Move", "manage('move_file')") +
      btn("Trash", "manage('trash')") +
      "</div>",
  );
  $("tool").onchange = () =>
    ($("arg").innerHTML =
      {
        rotate: select(
          "angle",
          "Clockwise degrees",
          { 90: "90°", 180: "180°", 270: "270°" },
          90,
        ),
        move: field("to", "Final position", page, "number"),
        recompress:
          field("dpi", "Maximum DPI", 600, "number") +
          field("quality", "JPEG quality", 92, "number") +
          select(
            "tone",
            "Color",
            { color: "Color", gray: "Grayscale" },
            "color",
          ),
        crop: "<p>Draw a region on the page before choosing Crop.</p>",
        stitch:
          "<p>Choose a left scan followed by a matching right scan. Inspect the seam before publishing.</p>",
      }[$("tool").value] || "");
  $("tool").onchange();
}
function applyTool() {
  const op = {
    action: $("tool").value,
    page: +$("from").value,
    end: +$("last").value,
  };
  for (let k of ["to", "dpi", "quality", "angle"])
    if ($(k)) op[k] = +$(k).value;
  if ($("tone")) op.color = $("tone").value;
  if (op.action === "crop") {
    if (!area) return toast("Select an area first");
    op.rect = area;
  }
  edit(op);
}
function report() {
  const report = {
    name: title(activeJob),
    published: doc.published,
    reviewing: doc.cursor,
    checklistNeedsRefresh: doc.stale,
    versions: doc.versions,
    bookmarks: doc.outline,
    findings: doc.findings.map(({ page, message, status, code }) => ({
      page,
      message,
      status,
      code,
    })),
    pages: doc.pages.map(
      ({ source, number, turn, region, right, info }, i) => ({
        page: i + 1,
        source,
        number,
        turn,
        region,
        right,
        kind: info.kind,
        printed: info.folio,
        encoding: info.encoding,
      }),
    ),
  };
  let a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  a.download = title(activeJob) + ".review.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}
function metadata() {
  show(
    "PDF metadata",
    ["title", "author", "subject", "keywords"]
      .map((k) => field("meta" + k, k, doc.metadata[k]))
      .join("") +
      btn(
        "Update",
        "edit({action:'metadata',...Object.fromEntries(['title','author','subject','keywords'].map(k=>[k,$('meta'+k).value]))})",
        "primary",
      ),
  );
}
function bookmarks() {
  show(
    "Bookmarks",
    field("bm", "Add bookmark at page " + page, "") +
      btn(
        "Add",
        "edit({action:'bookmark',text:$('bm').value,page})",
        "primary",
      ) +
      doc.outline
        .map(
          ([depth, t, n], i) =>
            '<div class="row order"><div class="flex" style="padding-left:' +
            depth * 6 +
            'px">' +
            esc(t) +
            "</div>" +
            btn("p. " + n, "modal.close();jump(" + n + ")") +
            btn("Edit", "changeBookmark(" + i + ")") +
            btn(
              "×",
              "if(confirm('Remove bookmark?'))edit({action:'bookmark',index:" +
                i +
                "})",
            ) +
            "</div>",
        )
        .join(""),
  );
}
function changeBookmark(index) {
  let [, t, n] = doc.outline[index];
  show(
    "Edit bookmark",
    field("bm", "Title", t) +
      field("dest", "Page", n, "number") +
      btn(
        "Update",
        "edit({action:'bookmark',index:" +
          index +
          ",page:+$('dest').value,text:$('bm').value})",
      ),
  );
}
function switchTab(t) {
  tab = t;
  document.body.classList.remove("closed");
  renderSide();
}
function askAbout(t) {
  modal.close();
  chatText = t;
  scope = t.includes("all unresolved") ? "document" : "page";
  switchTab("Chat");
  $("ask")?.focus();
}
function focusPage(n) {
  jump(n);
  if (mobile()) document.body.classList.add("closed");
}
function checklistAction(f) {
  if (f.status || f.level === "info") return "";
  if (f.code === "orientation_review") {
    const turn = f.suggested_rotation || Number(f.message.match(/(90|180|270)°/)?.[1]) || 90;
    return btn("Rotate " + turn + "°", "edit({action:'rotate',page:" + f.page + ",angle:" + turn + "})");
  }
  if (f.code === "plate_pair") return btn("Review pair", "overview(" + f.page + ")");
  if (f.code === "bookmark" || f.code === "toc") return btn("Bookmarks", "bookmarks()");
  if (["source_placeholder", "edge", "gap"].includes(f.code)) {
    return btn("Attach scan", "rescan(" + f.page + ")");
  }
  if (["ocr", "recognition"].includes(f.code)) {
    return btn("Rerun OCR", "edit({action:'ocr',page:" + f.page + "})");
  }
  if (["repeat", "order"].includes(f.code)) return btn("Check order", "overview(" + f.page + ")");
  return "";
}
function renderSide() {
  const findings = doc.findings.filter((f) => !f.status && f.level === "warning"),
    notes = doc.notes.filter((n) => !n.resolved);
  $("tabs").innerHTML = ["Chat", "Checklist", "Notes"]
    .map((t) =>
      btn(
        t +
          (t === "Checklist"
            ? " " + findings.length
            : t === "Notes"
              ? " " + notes.length
              : ""),
        "switchTab('" + t + "')",
        tab === t ? "on" : "",
      ),
    )
    .join("");
  $("compose").innerHTML = "";
  vis("compose", false);
  if (tab === "Checklist") {
    $("feed").innerHTML =
      '<div class="row">' +
      btn("Recheck", "edit({action:'recheck'})", "soft") +
      btn("Bookmarks", "bookmarks()") +
      "</div><p>" +
      (doc.stale
        ? "Pages changed. Recheck now or let Publish update the checklist."
        : "Checks cover the scanned pages. Unnumbered content can still be missing.") +
      "</p>" +
      (doc.findings.length
        ? doc.findings
            .map(
              (f, i) =>
                '<div class="card"><span class="badge ' +
                (!f.status && f.level !== "info" ? "amber" : "") +
                '">' +
                esc(f.status || f.code) +
                "</span> " +
                btn("Page " + f.page, "focusPage(" + f.page + ")", "quiet") +
                "<p>" +
                esc(f.message) +
                '</p><div class="row">' +
                btn(
                  "Inspect",
                  "focusPage(" + f.page + ");setMode(" +
                  JSON.stringify(["ocr", "recognition"].includes(f.code) ? "Overlay" : "PDF") + ")",
                ) +
                checklistAction(f) +
                (f.suggested_swap
                  ? btn("Swap in draft", "swapReviewPair(" + i + ")")
                  : "") +
                btn("Ask", "investigate(" + i + ")") +
                (f.status
                  ? btn("Reopen", "decision(" + i + ',"")')
                  : f.level === "warning"
                    ? btn("Confirm expected", "decision(" + i + ',"intentional")')
                    : "") +
                "</div></div>",
            )
            .join("")
        : '<div class="card">No issues flagged.</div>');
  } else if (tab === "Notes") {
    $("feed").innerHTML =
      btn("New note", "note()", "soft") +
      " " +
      btn(
        "Investigate all",
        "askAbout('Review all unresolved notes. Suggest fixes and identify needed rescans.')",
      ) +
      "<p>Notes stay with their pages when reordered.</p>" +
      doc.notes
        .map(
          (n, i) =>
            '<div class="card">' +
            (n.page
              ? btn("Page " + n.page, "focusPage(" + n.page + ")", "quiet")
              : "Removed page") +
            (n.resolved ? " · Resolved" : "") +
            "<p>" +
            esc(n.text) +
            '</p><div class="row">' +
            btn("Edit", "note(doc.notes[" + i + "].id)") +
            btn("Ask", "askNote(" + i + ")") +
            btn(
              n.resolved ? "Reopen" : "Resolve",
              'edit({action:"note",id:doc.notes[' + i + "].id})",
            ) +
            btn(
              "Delete",
              'edit({action:"note",delete:true,id:doc.notes[' + i + "].id})",
            ) +
            "</div></div>",
        )
        .join("");
  } else {
    let a = assistant.config;
    $("feed").innerHTML =
      "<b>Document assistant</b><p>" +
      esc(
        a.mode === "offline"
          ? "Offline. You can still review checks, leave notes and edit pages."
          : a.model + " · " + a.mode,
      ) +
      "</p>" +
      doc.messages
        .map(
          (m, i) =>
            '<div class="msg ' +
            (m.role === "user" ? "user" : "") +
            '">' +
            esc(m.content) +
            (m.operation
              ? '<div class="card"><b>Suggested action</b><pre>' +
                esc(JSON.stringify(m.operation, null, 2)) +
                "</pre>" +
                (i === doc.messages.length - 1 &&
                !m.applied &&
                m.revision === doc.rev
                  ? btn("Review change", "accept(" + i + ")")
                  : "") +
                "</div>"
              : "") +
            (m.usage
              ? "<small>" +
                m.usage.input +
                " in · " +
                m.usage.output +
                " out · ~$" +
                m.usage.cost.toFixed(5) +
                "</small>"
              : "") +
            "</div>",
        )
        .join("");
    vis("compose", true);
    if (a.mode === "offline")
      $("compose").innerHTML = btn(
        "Configure assistant",
        "settings(2)",
        "soft",
      );
    else
      $("compose").innerHTML =
        '<div class="row"><select id="scope" onchange="scope=this.value"><option value="page">Page ' +
        page +
        '</option><option value="document">Document</option></select>' +
        btn("Attach scan", "rescan()") +
        "</div>" +
        (a.images || a.mode === "local"
          ? check(
              "share",
              "Include image (document scope sends up to 12 nearby pages)",
              false,
            )
          : "") +
        '<textarea id="ask" placeholder="Ask about this page…" oninput="chatText=this.value">' +
        esc(chatText) +
        '</textarea><div class="row"><small class="flex">Edits stay in draft</small>' +
        btn(requesting ? "Working…" : "Send ↑", "send()", "primary") +
        "</div>";
    if ($("scope")) $("scope").value = scope;
    if ($("ask"))
      $("ask").onkeydown = (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          send();
        }
      };
    $("feed").scrollTop = $("feed").scrollHeight;
  }
}
function decision(i, status) {
  edit({ action: "finding", id: doc.findings[i].id, status });
}
function investigate(i) {
  let f = doc.findings[i];
  jump(f.page);
  askAbout("Investigate this finding: " + f.message);
}
function askNote(i) {
  let n = doc.notes[i];
  if (n.page) jump(n.page);
  area = n.rect;
  askAbout(n.text);
}
async function accept(i) {
  let m = doc.messages[i],
    op = m.operation;
  if (m.revision !== doc.rev)
    return toast("This suggestion has expired. Ask again.");
  if (["clear_logs", "clear_previews"].includes(op.action)) {
    return cleanup(op.action === "clear_logs" ? "logs" : "previews");
  }
  if (["rename", "move_file", "trash"].includes(op.action)) {
    if (confirm("Apply to both files? " + JSON.stringify(op))) {
      await api(base + "/manage", { ...op, confirmed: true });
      location.href = "/";
    }
  } else if (
    confirm("Apply this draft change?\n" + JSON.stringify(op, null, 2))
  ) {
    await edit(op, true, true);
  }
}
async function send() {
  let q = chatText.trim();
  if (requesting || !q) return;
  requesting = true;
  let body = {
    rev: doc.rev,
    message: q,
    scope,
    page,
    rect: area,
    image: !!$("share")?.checked,
  };
  chatText = "";
  renderSide();
  try {
    doc = await api(base + "/chat", body);
    let m = doc.messages.at(-1),
      op = m.operation;
    if (
      op &&
      [
        "rotate",
        "correct",
        "annotate",
        "crop",
        "ocr",
        "bookmark",
        "restore_color",
      ].includes(op.action) &&
      (op.page === body.page ||
        Number(q.match(/\bpage\s+(\d+)\b/i)?.[1]) === op.page) &&
      (!op.end || op.end === op.page) &&
      /^(please )?(rotate|correct|annotate|crop|fix|restore|add|rerun)\b/i.test(
        q,
      ) &&
      !q.includes("?") &&
      op.index == null
    ) {
      await edit(op, false, true);
      if (op.page !== page) jump(op.page);
    }
  } catch (e) {
    chatText = q;
    throw e;
  } finally {
    requesting = false;
    renderSide();
  }
}
async function bootReview() {
  await ready;
  activeJob = await api(jobURL);
  $("title").textContent = title(activeJob);
  if (activeJob.state !== "completed") {
    const first = activeJob.completed_page_numbers?.[0] || 1;
    $("revision").textContent = "In progress";
    $("publish").disabled = true;
    $("srcPages").innerHTML =
      '<img width="100%" src="' + jobURL + "/pages/" + first + '/source.png">';
    const r = await api(jobURL + "/pages/" + first);
    $("outPages").innerHTML = textSVG(r.lines, ...r.size_pt);
    $("feed").innerHTML =
      "<b>" +
      esc(activeJob.stage) +
      "</b><p>Preview of page " +
      first +
      ". Full review opens after verification.</p>";
    document
      .querySelectorAll("main button")
      .forEach((b) => (b.disabled = true));
    if (!terminal(activeJob)) setTimeout(() => location.reload(), 6000);
    return;
  }
  doc = await api(base);
  if (sessionStorage.getItem("closed") === "1" || mobile())
    document.body.classList.add("closed");
  if (!mobile()) width(Number(localStorage.getItem("sidebar")) || 352);
  page = Math.min(
    doc.pages.length,
    Number(sessionStorage.getItem("p" + key)) || 1,
  );
  if (location.search.includes("check"))
    page = doc.findings.find((f) => !f.status)?.page || page;
  tab =
    doc.findings.some((f) => !f.status) || assistant.config.mode === "offline"
      ? "Checklist"
      : "Chat";
  paint();
  renderSide();
  const viewer = document.querySelector(".viewer");
  viewer.addEventListener("dragover", event => {
    if (event.dataTransfer.types.includes("Files")) {
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    }
  });
  viewer.addEventListener("drop", event => {
    if (!event.dataTransfer.files.length) return;
    event.preventDefault();
    if (event.dataTransfer.files.length !== 1) {
      toast("Drop one replacement scan file at a time.");
      return;
    }
    matchRescan(event.dataTransfer.files[0]);
  });
  let delay;
  new ResizeObserver(() => {
    clearTimeout(delay);
    delay = setTimeout(() => {
      if (view()?.children.length) {
        for (const pane of scrolls)
          sharpen(pane.children[page - 1]?.querySelector("img"));
      }
    }, 180);
  }).observe(document.querySelector(".pair"));
}
bootReview();
