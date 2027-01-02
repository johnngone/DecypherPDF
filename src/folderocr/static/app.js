"use strict";
const $ = (id) => document.getElementById(id),
  vis = (id, v) => ($(id).hidden = !v);
const icons = {
  gear: "M10 2h4l1 3 3 1 3-1 2 4-3 2v3l2 2-2 4-3-1-3 1-1 2H9l-1-3-2-1-3 1-2-4 3-2v-3L2 8l2-4 3 1 2-1Z M16 12a4 4 0 1 0-8 0 4 4 0 1 0 8 0",
  upload: "M12 16V3m-6 6 6-6 6 6M3 15v5h18v-5",
  doc: "M5 2h9l5 5v15H5ZM14 2v6h5M9 12h6m-6 4h6",
  archive: "M3 3h18v5H3ZM5 8v13h14V8M10 12h4",
  search: "M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0m-2 5 6 6",
  back: "M21 12H3m7-7-7 7 7 7",
  undo: "M3 10h11a6 6 0 1 1 0 12H9M9 4l-6 6 6 6",
  redo: "M21 10H10a6 6 0 1 0 0 12h5M15 4l6 6-6 6",
  panel: "M3 4h18v16H3ZM15 4v16",
  down: "M12 3v13m-5-5 5 5 5-5M3 17v4h18v-4",
  empty: "M3 13 7 4h10l4 9v7H3ZM3 13h6l1 3h4l1-3h6",
};
const icon = (k) =>
  '<svg aria-hidden="true" class="icon" viewBox="0 0 24 24"><path d="' +
  icons[k] +
  '"/></svg>';
document
  .querySelectorAll("[data-icon]")
  .forEach((e) => (e.outerHTML = icon(e.dataset.icon)));
const esc = (t) =>
  String(t ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const size = (n) =>
  n > 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.round(n / 1024) + " KB";
const btn = (title, fn, cl = "") =>
  '<button class="' +
  cl +
  '" onclick="' +
  esc(fn) +
  '">' +
  esc(title) +
  "</button>";
const tip = (help) => (help ? ' title="' + esc(help) + '"' : "");
const field = (id, title, val, type = "text", help = "") =>
  "<label" +
  tip(help) +
  ">" +
  esc(title) +
  '<input id="' +
  id +
  '" type="' +
  type +
  '" value="' +
  esc(val) +
  '"' +
  tip(help) +
  "></label>";
const check = (id, title, val, help = "") =>
  "<label" +
  tip(help) +
  '><input type="checkbox" id="' +
  id +
  '" ' +
  (val ? "checked" : "") +
  tip(help) +
  "> " +
  esc(title) +
  "</label>";
const select = (id, title, options, val, help = "") =>
  "<label" +
  tip(help) +
  ">" +
  esc(title) +
  '<select id="' +
  id +
  '"' +
  tip(help) +
  ">" +
  Object.entries(options)
    .map(
      ([k, v]) =>
        '<option value="' +
        esc(k) +
        '" ' +
        (val == k ? "selected" : "") +
        ">" +
        esc(v) +
        "</option>",
    )
    .join("") +
  "</select></label>";
const modal = $("modal");
let timer;
function toast(t, ms = 4500) {
  clearTimeout(timer);
  let el = $("toast");
  (modal.open ? modal : document.body).append(el);
  el.textContent = t;
  el.hidden = false;
  if (ms) timer = setTimeout(() => (el.hidden = true), ms);
}
function show(title, html, dismissOnBackdrop = false) {
  document.body.append($("toast"));
  modal.innerHTML =
    '<div class="modalHead row"><h2 class="flex">' +
    esc(title) +
    "</h2>" +
    btn("✕", "modal.close()", "quiet") +
    '</div><div class="modalBody">' +
    html +
    "</div>";
  function outside(event) {
    const { left, right, top, bottom } = modal.getBoundingClientRect();
    return (
      event.target === modal &&
      (event.clientX < left ||
        event.clientX >= right ||
        event.clientY < top ||
        event.clientY >= bottom)
    );
  }
  let startedOutside = false;
  modal.onpointerdown = dismissOnBackdrop
    ? (event) => {
        startedOutside = event.button === 0 && outside(event);
      }
    : null;
  modal.onclick = dismissOnBackdrop
    ? (event) => {
        if (startedOutside && outside(event)) modal.close();
        startedOutside = false;
      }
    : null;
  if (!modal.open) modal.showModal();
  modal.scrollTop = 0;
}
modal.onclose = () => document.body.append($("toast"));
window.addEventListener("unhandledrejection", (e) => {
  toast(e.reason?.message || "Operation failed");
  document.body.classList.remove("busy");
});
async function api(url, data, method) {
  const r = await fetch(url, {
    method: method || (data ? "POST" : "GET"),
    ...(data instanceof FormData
      ? { body: data }
      : data
        ? {
            body: JSON.stringify(data),
            headers: { "Content-Type": "application/json" },
          }
        : {}),
  });
  return apiResult(r.status, await r.json().catch(() => null));
}
function apiResult(status, result) {
  if (status === 401) {
    location.href = "/login";
    throw Error("Sign in required");
  }
  const x = result ?? { detail: "The request failed. Check the job log." };
  if (status < 200 || status >= 300)
    throw Error(
      typeof x.detail === "string"
        ? x.detail
        : "Check the values and try again.",
    );
  return x;
}
let sys,
  assistant,
  profile,
  config,
  selected = new Set(),
  jobs = [],
  order = [],
  filter = sessionStorage.getItem("filter") || "All",
  activeJob;
const home = !!$("history");
async function statusInfo() {
  [sys, assistant] = await Promise.all([
    api("/api/status"),
    api("/api/v1/assistant"),
  ]);
  config = sys.settings;
  profile = sys.profiles.smart;
  const health = $("health");
  health.textContent = sys.health.ok
    ? config.paused
      ? "Paused"
      : "Ready"
    : "Check system";
  health.classList.remove("ok", "idle", "bad");
  health.classList.add(!sys.health.ok ? "bad" : config.paused ? "idle" : "ok");
  health.title = !sys.health.ok
    ? "Health check failed: " +
      (sys.health.errors || []).join("; ")
    : config.paused
      ? "Queue is paused. Backend checks passed."
      : "Ready: backend checks passed (storage, OCR models and database).";
  const gpu = $("gpu"),
    gpuState = sys.health.gpu?.state;
  gpu.hidden = gpuState !== "ready";
  if (gpuState === "ready") {
    const devices = (sys.metrics?.gpu?.devices || []).map((d) => d.name);
    gpu.textContent = "GPU";
    gpu.title = devices.length
      ? "GPU available: " + devices.join(", ")
      : "GPU available for OCR";
  } else if (gpuState === "checking") {
    setTimeout(statusInfo, 2000);
  }
  if (home)
    $("pause").textContent = config.paused ? "Resume queue" : "Pause queue";
}
const settingTabs = [
  "Folders",
  "Processing",
  "Assistant",
  "Resources",
  "Storage",
  "System",
];
async function settings(tab = 0) {
  await statusInfo();
  const a = assistant.config,
    b = a.budget,
    r = config.resources,
    ocr = profile.files.ocr,
    archive = profile.files.originals;
  const sub = (s) => s.replace(/\/?\{relative_dir\}$/, "");
  const folders = (id, label, mount, val, help = "") =>
    "<label" +
    tip(help) +
    ">" +
    label +
    '<div class="row"><select style="width:118px" id="' +
    id +
    'Mount" ' +
    (id === "watch" ? "disabled" : "") +
    ">" +
    (id === "watch"
      ? '<option value="input">/input</option>'
      : ["output", "originals"]
          .map(
            (k) =>
              "<option " +
              (mount === k ? "selected" : "") +
              ' value="' +
              k +
              '">/' +
              k +
              "</option>",
          )
          .join("")) +
    '</select><input class="flex" id="' +
    id +
    '" value="' +
    esc(val) +
    '" placeholder="Subfolder"' +
    tip(help) +
    ">" +
    btn("Browse", "browse('" + id + "')") +
    "</div></label>";
  const tooltips = {
    ocr_workers: "Number of pages processed in parallel by OCR workers.",
    compression_workers: "Number of image-compression workers run in parallel.",
    cpu_threads: "CPU threads available to each OCR or compression process.",
    concurrency: "Maximum number of CPU OCR jobs processed at the same time.",
    gpu_concurrency: "Maximum number of GPU OCR jobs processed at the same time.",
    ram_reserve_mb: "System RAM kept free for the operating system (MB).",
    gpu_reserve_mb: "GPU memory kept free for the system (MB).",
    gpu_memory_mb: "Approximate GPU memory needed per GPU OCR worker (MB).",
  };
  const content = [
    check(
      "watchOn",
      "Watch for new files",
      config.watch,
      "Automatically process files placed in the watch folder.",
    ) +
      folders(
        "watch",
        "Watch folder",
        "input",
        config.watch_path,
        "Subfolder inside /input to watch for new files.",
      ) +
      folders(
        "out",
        "Searchable PDFs",
        ocr.destination,
        sub(ocr.subfolder),
        "Folder and subfolder where processed searchable PDFs are saved.",
      ) +
      folders(
        "arc",
        "Original archives",
        archive.destination,
        sub(archive.subfolder),
        "Folder and subfolder where original scans and archives are saved.",
      ) +
      '<p>Choose folders inside the mounted storage. Change the host mappings in Docker or Unraid. Existing documents stay in their saved locations.</p><div id="picker"></div>' +
      btn("Test folders", "testFolders()", "soft"),
    select(
      "defMode",
      "Compression",
      { custom: "Smart lossy", lossless: "Lossless" },
      profile.image_mode,
      "Smart lossy compresses images after OCR while protecting fine detail. Lossless keeps original image pixels.",
    ) +
      check(
        "autoLayout",
        "Apply verified swaps, foldout joins and scanner-border crops (Smart lossy)",
        profile.auto_layout,
        "Apply only verified page swaps, foldout joins and scanner-border crops. Only available with Smart lossy; Lossless leaves pages unchanged.",
      ) +
      select(
        "defColor",
        "Color",
        { auto: "Automatic", preserve: "Preserve color", mono: "Monochrome" },
        profile.color_policy,
        "Automatic keeps color where it helps. Preserve color keeps RGB scans. Monochrome converts to grayscale or black-and-white. Disabled with Lossless.",
      ) +
      select(
        "defBookmarks",
        "Bookmarks",
        { yes: "Yes", no: "No" },
        profile.bookmarks === false ? "no" : "yes",
        "Yes builds bookmarks automatically and preserves authored ones. No skips automatic bookmark extraction; authored bookmarks stay intact.",
      ) +
      select(
        "modelSize",
        "OCR model",
        { small: "Small", medium: "Medium" },
        profile.model,
        "Small is faster and lighter. Medium can improve accuracy on difficult scans at higher CPU and RAM cost.",
      ) +
      field(
        "ocrDpi",
        "OCR resolution (dpi)",
        profile.ocr_dpi,
        "number",
        "Resolution used for text recognition. Higher values can read small text better but use more time and memory.",
      ) +
      field(
        "sizeTarget",
        "Soft target in MB · 0 for automatic",
        profile.target_mb,
        "number",
        "Raises a checklist warning when the output PDF is larger than this. It does not force extra compression; 0 disables the target.",
      ) +
      field(
        "settle",
        "Watch delay in seconds",
        config.stable_seconds,
        "number",
        "How long a new file must stay unchanged before the folder watcher processes it.",
      ) +
      field(
        "quality",
        "Archive level (0–9)",
        archive.compression_level,
        "number",
        "7-Zip compression level for original archives. Higher levels take longer and usually make smaller archives.",
      ) +
      "<p>Applies to automatic folder jobs and default web uploads.</p>",
    '<label class="aiSwitch"' +
      tip("Enable optional AI for bookmark review, investigation and document chat.") +
      '><input type="checkbox" id="aiEnabled" role="switch"' +
      (a.mode !== "offline" ? " checked" : "") +
      tip("Enable optional AI for bookmark review, investigation and document chat.") +
      "> Enable AI</label>" +
      '<div id="providerOptions"><div class="row wrap">' +
      ["Ollama (local)", "OpenAI", "DeepSeek", "OpenRouter"]
        .map((v, i) => btn(v, "preset(" + i + ")", "soft"))
        .join("") +
      "</div>" +
      field(
        "endpoint",
        "API base URL",
        a.url,
        "text",
        "OpenAI-compatible API address. It must be reachable from the DecypherPDF server.",
      ) +
      check(
        "allowHttp",
        "Allow insecure HTTP on trusted local servers",
        a.allow_http,
        "Allow plain HTTP endpoints on trusted local networks.",
      ) +
      field("model", "Model", a.model, "text", "Model ID sent to the provider.") +
      '<label' +
      tip("Provider API key. Leave blank to keep the saved key.") +
      '>API key<input id="key" type="password" autocomplete="off"' +
      (assistant.has_key ? ' placeholder="********"' : "") +
      tip("Provider API key. Leave blank to keep the saved key.") +
      "></label>" +
      check(
        "removeKey",
        "Forget saved key",
        false,
        "Clear the saved provider API key when settings are saved.",
      ) +
      check(
        "automatic",
        "Investigate ambiguous findings automatically",
        a.automatic,
        "Let the configured provider review ambiguous OCR and navigation findings. May incur usage charges.",
      ) +
      check(
        "images",
        "Allow selected image crops in cloud requests",
        a.images,
        "Allow selected page image crops to be sent to cloud providers during bookmark review.",
      ) +
      '<p>Hosted providers receive selected OCR excerpts. Changing the endpoint clears the saved key.</p><div class="row">' +
      field(
        "rateIn",
        "USD / 1M input",
        a.input_rate,
        "number",
        "Price per 1 million input tokens, used for local budget estimates.",
      ) +
      field(
        "rateOut",
        "USD / 1M output",
        a.output_rate,
        "number",
        "Price per 1 million output tokens, used for local budget estimates.",
      ) +
      '</div><div class="row">' +
      field(
        "cap",
        "Budget / document",
        a.per_job,
        "number",
        "Estimated spending limit per document in USD.",
      ) +
      field(
        "month",
        "Monthly budget",
        a.monthly,
        "number",
        "Estimated monthly spending limit in USD.",
      ) +
      "</div><p>Rates are examples. Enter your own provider rates for budget estimates.</p>" +
      "<h3>Bookmark agent limits</h3>" +
      "<p>Rounds and calls scale with document pages. The agent adds one round for each started block of pages above the base page count. Calls are twice the rounds, bounded by the minimum and maximum. Time scales with rounds and provider, up to each provider maximum.</p>" +
      '<div class="row wrap">' +
      field(
        "agentBasePages",
        "Pages before scaling",
        b.base_pages,
        "number",
        "Documents up to this page count use the base number of rounds.",
      ) +
      field(
        "agentBaseRounds",
        "Base rounds",
        b.base_rounds,
        "number",
        "Number of review rounds allowed for a small document.",
      ) +
      field(
        "agentPagesPerRound",
        "Pages per extra round",
        b.pages_per_round,
        "number",
        "Add one review round for each started block of pages above the base page count.",
      ) +
      field(
        "agentMaxRounds",
        "Maximum rounds",
        b.max_rounds,
        "number",
        "Upper limit on bookmark review rounds regardless of page count.",
      ) +
      field(
        "agentMinCalls",
        "Minimum calls",
        b.min_calls,
        "number",
        "Lower bound on provider/tool calls per document.",
      ) +
      field(
        "agentMaxCalls",
        "Maximum calls",
        b.max_calls,
        "number",
        "Upper bound on provider/tool calls per document.",
      ) +
      "</div>" +
      [
        ["local", "Local", "Local"],
        ["deepseek", "Deepseek", "DeepSeek"],
        ["sol", "Sol", "OpenAI Sol"],
        ["other", "Other", "Other"],
      ]
        .map(
          ([key, id, label]) =>
            '<div class="row wrap">' +
            field(
              "agent" + id + "Turn",
              label + " seconds / round",
              b[key].seconds_per_round,
              "number",
              "Maximum time allowed for each bookmark review round with this provider type.",
            ) +
            field(
              "agent" + id + "Max",
              label + " maximum seconds",
              b[key].max_seconds,
              "number",
              "Overall time limit for bookmark review with this provider type.",
            ) +
            "</div>",
        )
        .join("") +
      btn("Test connection", "testAI()", "soft") +
      '<div id="models"></div></div>',
    select(
      "device",
      "OCR device",
      { auto: "Automatic", cpu: "CPU", gpu: "GPU" },
      r.device,
      "Choose Automatic, CPU or GPU processing for OCR.",
    ) +
      select(
        "management",
        "Worker allocation",
        { auto: "Automatic", manual: "Manual" },
        r.management,
        "Automatic chooses worker counts and overlap from available resources. Manual uses the values below.",
      ) +
      [
        "ocr_workers",
        "compression_workers",
        "cpu_threads",
        "concurrency",
        "gpu_concurrency",
        "ram_reserve_mb",
        "gpu_reserve_mb",
        "gpu_memory_mb",
      ]
        .map((k) =>
          field(k, k.replaceAll("_", " "), r[k], "number", tooltips[k]),
        )
        .join(""),
    '<p>Drafts, previous revisions and original scans are retained for restoration. Preview cleanup leaves them intact. Deleting Trash entries removes them from the list only; files on disk stay permanently.</p><div class="row">' +
      btn("Clear previews", "cleanup('previews')") +
      btn("Clear logs", "cleanup('logs')") +
      "</div>" +
      field(
        "free",
        "Minimum free space (MB)",
        config.minimum_free_mb,
        "number",
        "Pause new work if free disk space falls below this amount (MB).",
      ) +
      field(
        "uploadMax",
        "Maximum upload (MB)",
        config.max_upload_mb,
        "number",
        "Largest single file accepted by web uploads and folder staging (MB).",
      ) +
      field(
        "trashDays",
        "Trash retention (days) · 0 keeps forever",
        config.trash_retention_days,
        "number",
        "Remove Trash entries from the list after this many days. Files on disk are kept permanently; 0 keeps entries until manually deleted.",
      ),
    "<p>For trusted networks. Protect this installation before sharing access.</p>" +
      field(
        "pass",
        "Set or change application password",
        "",
        "password",
        "Protect the web interface. Leave blank to keep the current password.",
      ) +
      (assistant.password
        ? check(
            "removePass",
            "Remove password",
            false,
            "Remove web interface protection when settings are saved.",
          ) +
          '<form method="post" action="/logout"><button>Sign out</button></form>'
        : "") +
      "<h3>Diagnostics</h3><pre>" +
      esc(JSON.stringify(sys.health, null, 2)) +
      '</pre><a href="/api/config/export">Export processing configuration</a><label>Import processing configuration<input type="file" id="importer" accept=".json" onchange="importConfig()"></label>',
  ];
  show(
    "Settings",
    "<nav>" +
      settingTabs
        .map((v, i) => btn(v, "settings(" + i + ")", tab === i ? "on" : ""))
        .join("") +
      "</nav>" +
      content[tab] +
      "<hr>" +
      btn("Save changes", "saveSettings(" + tab + ")", "primary"),
    true,
  );
  if (tab === 1) {
    const mode = $("defMode"),
      color = $("defColor"),
      layout = $("autoLayout");
    mode.onchange = () => {
      const loss = mode.value === "lossless";
      for (const control of [color, layout]) {
        control.disabled = loss;
        control.closest("label").classList.toggle("disabled", loss);
      }
      if (loss) color.value = "preserve";
    };
    mode.onchange();
  }
  if (tab === 2) {
    $("aiEnabled").onchange = () =>
      vis("providerOptions", $("aiEnabled").checked);
    $("aiEnabled").onchange();
  }
}
async function importConfig() {
  if (!confirm("Replace saved processing settings?")) return;
  await api(
    "/api/config/import",
    JSON.parse(await $("importer").files[0].text()),
  );
  location.reload();
}
function preset(i) {
  $("endpoint").value = [
    "http://ollama:11434/v1",
    "https://api.openai.com/v1",
    "https://api.deepseek.com",
    "https://openrouter.ai/api/v1",
  ][i];
  $("model").value = [
    "qwen3.5:9b",
    "gpt-6.2-sol",
    "deepseek-flash",
    "openai/gpt-4.1-mini",
  ][i];
  $("rateIn").value = [0, 2, 0.3, 0.1][i];
  $("rateOut").value = [0, 10, 1.2, 0.5][i];
}
function assistantSetup() {
  const n = (id) => Number($(id).value),
    b = assistant.config.budget,
    provider = (key, label) => ({
      ...b[key],
      seconds_per_round: n("agent" + label + "Turn"),
      max_seconds: n("agent" + label + "Max"),
    });
  const payload = {
    enabled: $("aiEnabled").checked,
    config: {
      ...assistant.config,
      url: $("endpoint").value.trim(),
      allow_http: $("allowHttp").checked,
      model: $("model").value.trim(),
      automatic: $("automatic").checked,
      images: $("images").checked,
      input_rate: n("rateIn"),
      output_rate: n("rateOut"),
      per_job: n("cap"),
      monthly: n("month"),
      budget: {
        ...b,
        base_pages: n("agentBasePages"),
        base_rounds: n("agentBaseRounds"),
        pages_per_round: n("agentPagesPerRound"),
        max_rounds: n("agentMaxRounds"),
        min_calls: n("agentMinCalls"),
        max_calls: n("agentMaxCalls"),
        local: provider("local", "Local"),
        deepseek: provider("deepseek", "Deepseek"),
        sol: provider("sol", "Sol"),
        other: provider("other", "Other"),
      },
    },
  };
  const key = $("key").value.trim();
  if (key || $("removeKey").checked)
    payload.key = $("removeKey").checked ? "" : key;
  return payload;
}
async function testAI() {
  $("models").textContent = "Testing connection…";
  let result;
  try {
    result = await api("/api/v1/models/test", assistantSetup());
  } catch (error) {
    $("models").textContent = error.message;
    return;
  }
  const all = result.models;
  $("models").innerHTML =
    "<p>" +
    esc(result.message) +
    "</p>" +
    select(
      "available",
      "Available models",
      Object.fromEntries(all.map((k) => [k, k])),
      $("model").value,
    );
  $("available").onchange = () => ($("model").value = $("available").value);
}
const folderUrl = (id) =>
  "/api/v1/folders?mount=" +
  $(id + "Mount").value +
  "&sub=" +
  encodeURIComponent($(id).value);
async function browse(id) {
  const data = await api(folderUrl(id));
  $("picker").innerHTML =
    '<h3>Choose folder</h3><div class="row">' +
    btn("Root", "$('" + id + "').value='';browse('" + id + "')") +
    data.entries
      .map((k, n) => '<button data-folder="' + n + '">' + esc(k) + "</button>")
      .join("") +
    "</div>";
  $("picker")
    .querySelectorAll("[data-folder]")
    .forEach(
      (b) =>
        (b.onclick = () => {
          $(id).value = [$(id).value, data.entries[b.dataset.folder]]
            .filter(Boolean)
            .join("/");
          browse(id);
        }),
    );
}
async function testFolders() {
  for (let k of ["watch", "out", "arc"]) await api(folderUrl(k) + "&test=true");
  toast("All three folders are writable");
}
async function saveSettings(t) {
  const val = (id) => $(id).value.trim(),
    num = (id) => Number(val(id)),
    checked = (id) => $(id).checked;
  if (t === 0) {
    await testFolders();
    config.watch = checked("watchOn");
    config.watch_path = val("watch");
    for (let [id, r] of [
      ["out", profile.files.ocr],
      ["arc", profile.files.originals],
    ]) {
      r.subfolder = [val(id), "{relative_dir}"].filter(Boolean).join("/");
      r.destination = val(id + "Mount");
    }
  }
  if (t === 1) {
    Object.assign(profile, {
      model: val("modelSize"),
      image_mode: val("defMode"),
      auto_layout: checked("autoLayout"),
      color_policy: val("defColor"),
      bookmarks: val("defBookmarks") === "yes",
      ocr_dpi: num("ocrDpi"),
      target_mb: num("sizeTarget"),
    });
    profile.files.originals.compression_level = num("quality");
    config.stable_seconds = num("settle");
  }
  if (t === 2) {
    await api("/api/v1/assistant", assistantSetup(), "PUT");
  } else if (t === 5) {
    let payload = { config: assistant.config };
    if (val("pass") || $("removePass")?.checked)
      payload.password = $("removePass")?.checked ? "" : val("pass");
    await api("/api/v1/assistant", payload, "PUT");
  } else {
    if (t === 3)
      for (let k of Object.keys(config.resources))
        if ($(k))
          config.resources[k] = ["management", "device"].includes(k)
            ? val(k)
            : num(k);
    if (t === 4) {
      config.minimum_free_mb = num("free");
      config.max_upload_mb = num("uploadMax");
      config.trash_retention_days = num("trashDays");
    }
    if (t < 2) await api("/api/profiles/smart", profile, "PUT");
    await api("/api/settings", config, "PUT");
  }
  modal.close();
  await statusInfo();
  if (home) defaults();
  else renderSide();
  toast("Settings saved");
}
async function cleanup(k) {
  const url = "/api/v1/cleanup?kind=" + k,
    plan = await api(url, {});
  if (
    confirm(
      "Clear across all documents? " +
        plan.count +
        " " +
        k +
        " (" +
        size(plan.size) +
        ")?",
    )
  ) {
    await api(url + "&confirmed=true", {});
    toast("Cleanup complete");
  }
}
function defaults() {
  $("compression").value = profile.image_mode;
  $("color").value = ["preserve", "auto", "mono"].includes(
    profile.color_policy,
  )
    ? profile.color_policy
    : "preserve";
  $("bookmarks").value = profile.bookmarks === false ? "no" : "yes";
  policy();
}
function policy() {
  const loss = $("compression").value === "lossless";
  const color = $("color");
  color.disabled = loss;
  color.closest("label").classList.toggle("disabled", loss);
  if (loss) color.value = "preserve";
  $("hint").textContent = loss
    ? "Keep original pixels and colors. Add searchable text and optimize PDF structure."
    : "Reduce clear text to 300 dpi. Protect fine drawings, covers and uncertain pages.";
}
const accepted = (files) =>
  Array.from(files).filter((f) => /\.(pdf|png|tiff?|jpe?g)$/i.test(f.name));
function choose(list) {
  if (!$("uploadProgress").hidden) return;
  order = accepted(list);
  if (!order.length) return toast("Choose a PDF, JPEG, PNG or TIFF.");
  if (order.length !== list.length)
    return toast("Remove unsupported files first.");
  if (order.length === 1) return upload(false);
  order.sort((a, b) =>
    a.name.localeCompare(b.name, undefined, { numeric: true }),
  );
  show(
    "Process " + order.length + " files",
    '<p>Process each file separately, or assemble a binder in the order below.</p><div id="order"></div>' +
      field(
        "combineName",
        "Combined filename",
        order[0].name.replace(/\.[^.]+$/, ""),
      ) +
      '<div class="row">' +
      btn("Keep separate", "upload(false)") +
      btn("Combine in order", "upload(true)", "primary") +
      "</div>",
  );
  orderList();
}
const thumbs = new WeakMap();
function orderList() {
  $("order").innerHTML = order
    .map(
      (f, i) =>
        '<div class="order row"><img alt="" id="preview' +
        i +
        '"><span class="flex clip">' +
        esc(f.name) +
        "</span>" +
        '<button type="button" class="order-grip" data-index="' +
        i +
        '" aria-label="Reorder ' +
        esc(f.name) +
        '" title="Drag to reorder or use the arrow keys">⠿</button>' +
        "</div>",
    )
    .join("");
  bindOrderGrips();
  order.forEach(async (f, i) => {
    const e = $("preview" + i),
      fd = new FormData();
    fd.append("file", f);
    if (!thumbs.has(f))
      thumbs.set(
        f,
        fetch("/api/v1/thumbnail", { method: "POST", body: fd }).then((r) =>
          r.ok ? r.blob() : null,
        ),
      );
    const blob = await thumbs.get(f);
    if (blob && e.isConnected) {
      e.src = URL.createObjectURL(blob);
      e.onload = () => URL.revokeObjectURL(e.src);
    }
  });
}
function moveUpload(from, to) {
  if (from === to || !order[to]) return;
  order.splice(to, 0, order.splice(from, 1)[0]);
  orderList();
  $("order").querySelectorAll(".order-grip")[to].focus();
}
function bindOrderGrips() {
  const list = $("order");
  for (const grip of list.querySelectorAll(".order-grip")) {
    const from = Number(grip.dataset.index);
    grip.onkeydown = (event) => {
      if (!["ArrowUp", "ArrowDown"].includes(event.key)) return;
      event.preventDefault();
      moveUpload(from, from + (event.key === "ArrowUp" ? -1 : 1));
    };
    grip.onpointerdown = (event) => {
      if (event.button !== 0) return;
      grip.setPointerCapture(event.pointerId);
      let to = from;
      grip.onpointermove = (move) => {
        const target = document
          .elementFromPoint(move.clientX, move.clientY)
          ?.closest(".order");
        if (!target || target.parentElement !== list) return;
        list.children[to].classList.remove("drop-target");
        to = Array.prototype.indexOf.call(list.children, target);
        target.classList.add("drop-target");
      };
      grip.onpointerup = () => moveUpload(from, to);
      grip.onlostpointercapture = () => {
        list.querySelector(".drop-target")?.classList.remove("drop-target");
        grip.onpointermove = null;
        grip.onpointerup = null;
      };
    };
  }
}
function uploadRequest(url, data, progress, label, percent) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.upload.onprogress = ({ lengthComputable, loaded, total }) => {
      if (!lengthComputable || total <= 0) return;
      // Keep 100% for the end of transmission, even with rounding.
      progress.value = Math.floor((loaded / total) * 100);
      percent.textContent = progress.value + "%";
    };
    request.upload.onload = () => {
      progress.value = 100;
      percent.textContent = "100%";
      label.textContent = "Upload sent. Waiting for the queue…";
    };
    request.onload = () => resolve([request.status, request.response]);
    request.onerror = () => reject(Error("Upload failed. Check your connection and try again."));
    request.onabort = () => reject(Error("Upload cancelled."));
    request.open("POST", url);
    request.responseType = "json";
    request.send(data);
  });
}
async function upload(group) {
  const status = $("uploadProgress");
  if (!status.hidden) return;
  let fd = new FormData();
  for (let file of order) fd.append("files", file);
  if (group) fd.append("name", $("combineName").value);
  fd.append("profile", "smart");
  fd.append(
    "profile_options",
    JSON.stringify({
      ...profile,
      image_mode: $("compression").value,
      color_policy: $("color").value,
      bookmarks: $("bookmarks").value === "yes",
    }),
  );
  modal.close();
  const progress = $("uploadBar"),
    label = $("uploadStatus"),
    percent = $("uploadPercent");
  progress.removeAttribute("value");
  percent.textContent = "";
  label.textContent = "Uploading…";
  status.hidden = false;
  $("drop").disabled = true;
  let data;
  try {
    const result = await uploadRequest(
      group ? "/api/v1/combine" : "/api/upload",
      fd,
      progress,
      label,
      percent,
    );
    data = apiResult(...result);
  } finally {
    status.hidden = true;
    $("drop").disabled = false;
    $("files").value = "";
  }
  document.body.classList.remove("uploading");
  filter = "All";
  $("search").value = "";
  toast(
    data.errors.length
      ? data.errors.map((e) => e.error).join(" · ")
      : "Queued " + data.jobs.length + " document(s)",
  );
  await refresh();
}
const terminal = (j) =>
  ["completed", "failed", "cancelled", "superseded"].includes(j.state);
const title = (j) =>
  j.display || j.outputs?.pdf?.split(/[\\/]/).pop() || j.relative;
const download = (j, kind, t) =>
  '<a class="btn" download href="/api/jobs/' +
  j.id +
  "/download/" +
  kind +
  '">' +
  icon("down") +
  t +
  "</a>";
async function refresh() {
  jobs = await api("/api/jobs?history=true&limit=1000");
  jobs = [...(await api("/api/jobs?limit=1000")), ...jobs];
  draw();
}
function draw() {
  const groups = {
    All: (j) => !j.trashed,
    Processing: (j) => !terminal(j),
    "Needs review": (j) => j.finding_count && !j.trashed,
    Completed: (j) => j.state === "completed" && !j.trashed,
    Failed: (j) =>
      !j.trashed && ["failed", "cancelled"].includes(j.state),
    Trash: (j) => j.trashed,
  };
  sessionStorage.setItem("filter", filter);
  sessionStorage.setItem("search", $("search").value);
  $("filters").innerHTML = Object.entries(groups)
    .map(
      ([k, fn]) =>
        '<button class="' +
        (filter === k ? "on" : "") +
        '" onclick="filter=this.dataset.tab;draw()" data-tab="' +
        k +
        '">' +
        k +
        "<span>" +
        jobs.filter(fn).length +
        "</span></button>",
    )
    .join("");
  const shown = jobs
    .filter(groups[filter])
    .filter((j) =>
      title(j).toLowerCase().includes($("search").value.toLowerCase()),
    );
  $("history").innerHTML =
    shown
      .map((j) => {
        let ready = j.state === "completed",
          pct = Math.floor((100 * j.completed_pages) / (j.total_pages || 1)),
          saved = Math.round((1 - j.output_bytes / j.source_bytes) * 100);
        let badge = j.trashed
          ? "In trash"
          : !terminal(j)
            ? j.state === "queued"
              ? "Queued"
              : j.completed_pages + " / " + j.total_pages
            : !ready
              ? j.state
              : j.finding_count
                ? j.finding_count + " to check"
                : "Ready";
        return (
          '<div class="job row" data-id="' +
          j.id +
          '" tabindex="0" role="link">' +
          (ready && !j.trashed
            ? '<input aria-label="Select" type="checkbox" ' +
              (selected.has(j.id) ? "checked" : "") +
              ">"
            : "") +
          '<div class="file">' +
          icon("doc") +
          '</div><div class="flex"><strong class="clip">' +
          esc(title(j)) +
          '</strong><small class="clip">' +
          (terminal(j)
            ? (j.total_pages || "–") +
              " pp · " +
              size(j.source_bytes) +
              (ready
                ? " → " +
                  size(j.output_bytes) +
                  (saved > 0 ? " · " + saved + "% smaller" : "")
                : "") +
              " · " +
              new Date(1000 * (j.finished || j.created)).toLocaleString()
            : esc(j.stage)) +
          "</small>" +
          (!terminal(j)
            ? '<progress value="' + pct + '" max="100"></progress>'
            : "") +
          "</div>" +
          (j.draft ? '<span class="desktop badge blue">Draft</span>' : "") +
          '<span class="badge ' +
          (j.trashed
            ? "red"
            : !terminal(j)
              ? "blue"
              : !ready
                ? "red"
                : j.finding_count
                  ? "amber"
                  : "") +
          '" data-find="' +
          !!j.finding_count +
          '">' +
          esc(badge) +
          "</span>" +
          (ready && !j.trashed ? download(j, "pdf", "PDF") : "") +
          (ready && !j.trashed && j.archive?.toLowerCase().endsWith(".7z")
            ? '<span class="desktop">' + download(j, "original-archive", "Original .7z") + "</span>"
            : "") +
          '<button class="quiet" title="Actions">•••</button></div>'
        );
      })
      .join("") ||
    '<div class="empty">' +
      icon("empty") +
      "<h2>" +
      (jobs.length ? "No matching scans" : "Your scans will appear here") +
      "</h2><p>" +
      (jobs.length
        ? "Choose another filter or search term."
        : "Drop a manual or add a file to the watch folder.") +
      "</p></div>";
  $("summary").textContent =
    shown.length +
    (shown.length === 1 ? " document · " : " documents · ") +
    jobs.filter((j) => !terminal(j)).length +
    " active";
  $("capacity").textContent = jobs.filter((j) => j.draft).length + " drafts";
  vis("trashBar", filter === "Trash");
  $("emptyTrashBtn").disabled = !jobs.some((j) => j.trashed);
  vis("bulk", selected.size > 0);
  $("bulk").innerHTML =
    selected.size +
    " selected " +
    ["Download", "Reprocess", "Move", "Rename", "Trash", "Clear"]
      .map((k) => btn(k, "bulkAction('" + k + "')"))
      .join("");
}
function goJob(j, check = false) {
  sessionStorage.setItem("scroll", $("history").scrollTop);
  location.href = "/review/" + j.id + (check ? "?check=1" : "");
}
function jobInfo(j) {
  activeJob = j;
  let ready = j.state === "completed",
    d = "/api/jobs/" + j.id;
  show(
    title(j),
    "<p>" +
      esc(j.stage) +
      " · " +
      esc(j.error) +
      '</p><div class="row">' +
      (j.trashed
        ? btn("Restore", "manage('restore_file')") +
          btn("Delete", "manage('delete')", "danger")
        : ready
          ? download(j, "pdf", "PDF") +
            download(j, "original-archive", "Original .7z") +
            download(j, "original", "Source") +
            btn("Rename", "manage('rename')") +
            btn("Move", "manage('move_file')") +
            btn("Trash", "manage('trash')", "danger") +
            btn("Review", "goJob(activeJob)", "primary")
          : btn(
              terminal(j) ? "Retry" : "Cancel",
              "jobAction('" + (terminal(j) ? "retry" : "cancel") + "')",
            ) +
            (terminal(j)
              ? btn("Trash", "manage('trash')", "danger")
              : "")) +
      "</div>" +
      (j.trashed
        ? '<p class="muted">Delete removes this entry from the list only. Files stay on disk permanently.' +
          (j.trashed_at
            ? " Trashed " + new Date(j.trashed_at * 1000).toLocaleString() + "."
            : "") +
          "</p>"
        : "") +
      "<h3>Processing summary</h3><p>" +
      esc(j.profile.name) +
      " · " +
      esc(j.actual_device) +
      " · " +
      j.completed_pages +
      " pages · " +
      Math.round(j.elapsed) +
      " s</p><p>" +
      esc(j.warnings.join(" ")) +
      '</p><a target="_blank" href="' +
      d +
      '/log">Worker log</a>',
  );
}
async function manage(action) {
  let text =
    action === "rename"
      ? prompt(
          "New filename without extension",
          title(activeJob).replace(/\.pdf$/i, ""),
        )
      : action === "move_file"
        ? prompt("Destination subfolder relative to each mount", "")
        : "";
  const confirmation =
    action === "delete"
      ? "Remove this item from the Trash list?\n\nFiles stay on disk permanently."
      : action === "trash"
        ? "Move this item to Trash?\n\nFiles stay on disk permanently." +
          (activeJob.state === "completed"
            ? " Published files move into a hidden .trash folder."
            : "")
        : action === "restore_file"
          ? "Restore this item from Trash?"
          : "Apply " +
            action.replace("_", " ") +
            " to PDF and archive? " +
            text;
  if (text === null || !confirm(confirmation)) return;
  await api("/api/v1/documents/" + activeJob.id + "/manage", {
    action,
    text,
    confirmed: true,
  });
  modal.close();
  if (action === "delete")
    toast("Removed from Trash list. Files were kept on disk.");
  if (home) refresh();
  else location.href = "/";
}
async function emptyTrash() {
  if (
    !confirm(
      "Remove all items from the Trash list?\n\nFiles stay on disk permanently.",
    )
  )
    return;
  const result = await api("/api/v1/trash/empty", { confirmed: true });
  selected.clear();
  toast(
    "Removed " +
      result.removed +
      " Trash item" +
      (result.removed === 1 ? "" : "s") +
      ". Files were kept on disk.",
  );
  await refresh();
}
async function bulkAction(k) {
  if (k === "Clear") {
    selected.clear();
    draw();
    return;
  }
  const set = jobs.filter((j) => selected.has(j.id));
  const text =
    k === "Move"
      ? prompt("Destination subfolder")
      : k === "Rename"
        ? prompt("Common prefix for numbered documents")
        : "";
  if (
    text === null ||
    !confirm(
      k +
        " " +
        set.length +
        " documents? " +
        (k === "Reprocess"
          ? "Creates new copies from whole published source files. Page edits are excluded."
          : text) +
        "\n" +
        set
          .map(
            (j, i) =>
              title(j) +
              (k === "Rename"
                ? " → " + text + "_" + String(i + 1).padStart(3, "0") + ".pdf"
                : ""),
          )
          .join("\n"),
    )
  )
    return;
  for (const [i, j] of set.entries()) {
    if (k === "Download") {
      let a = document.createElement("a");
      a.href = "/api/jobs/" + j.id + "/download/pdf";
      a.download = title(j);
      a.click();
    } else if (k === "Reprocess")
      await api("/api/jobs/" + j.id + "/reprocess", { profile: "smart" });
    else
      await api("/api/v1/documents/" + j.id + "/manage", {
        action: k === "Move" ? "move_file" : k.toLowerCase(),
        text:
          k === "Rename" ? text + "_" + String(i + 1).padStart(3, "0") : text,
        confirmed: true,
      });
    selected.delete(j.id);
  }
  await refresh();
}
async function jobAction(a) {
  await api("/api/jobs/" + activeJob.id + "/" + a, {});
  modal.close();
  refresh();
}
async function pauseQueue() {
  await api("/api/queue/pause", { paused: !config.paused });
  await statusInfo();
}
async function start() {
  await statusInfo();
  if (!home) return;
  defaults();
  $("compression").onchange = policy;
  $("files").onchange = (e) => choose(e.target.files);
  $("search").value = sessionStorage.getItem("search") || "";
  $("search").oninput = draw;
  document.ondragover = (e) => {
    e.preventDefault();
    $("drop").classList.add("drag");
  };
  document.ondragleave = () => $("drop").classList.remove("drag");
  document.ondrop = (e) => {
    e.preventDefault();
    $("drop").classList.remove("drag");
    choose(e.dataTransfer.files);
  };
  $("history").onclick = (e) => {
    const row = e.target.closest(".job");
    if (!row || e.target.closest("a")) return;
    const j = jobs.find((j) => j.id === row.dataset.id);
    if (e.target.matches("input")) {
      if (e.target.checked) selected.add(j.id);
      else selected.delete(j.id);
      draw();
      return;
    }
    if (j.trashed || e.target.closest("button") || !j.completed_pages)
      return jobInfo(j);
    goJob(j, e.target.dataset.find === "true");
  };
  $("history").onkeydown = (e) => {
    if (e.key === "Enter" && e.target.matches(".job")) e.target.click();
  };
  await refresh();
  $("history").scrollTop = Number(sessionStorage.getItem("scroll") || 0);
  const stream = new EventSource("/api/events");
  stream.addEventListener("refresh", refresh);
  stream.onerror = () => {
    const health = $("health");
    health.textContent = "Reconnecting…";
    health.classList.remove("ok", "idle", "bad");
    health.classList.add("bad");
    health.title = "Connection to the server was interrupted.";
  };
  stream.onopen = statusInfo;
  if (location.pathname === "/settings") settings();
}
const ready = start();
