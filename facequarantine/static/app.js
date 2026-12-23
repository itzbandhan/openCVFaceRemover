"use strict";
const $ = (id) => document.getElementById(id);
const PAGE = 60;
let refs = [], refsProblem = "", folders = [], results = [], running = false, listingPath = "";
let auto = false, sweepInfo = null;
let choices = new Map();              // id -> ticked by hand, overriding the slider
const shown = { yes: PAGE, no: PAGE };

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;
const size = (bytes) => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;

async function api(path, body, raw) {
  const options = body === undefined && !raw ? {} :
    { method: "POST", headers: { "X-Face-Quarantine": "1" }, body: raw || JSON.stringify(body) };
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("The app is not running. Start it again with the start script."); }
  const data = await response.json().catch(() => ({ error: "Please open the app again with its start script." }));
  if (!response.ok) throw new Error(data.error);
  return data;
}
function say(text, bad = false) {
  $("message").textContent = text;
  $("message").className = bad ? "bad" : "";
  $("message").hidden = !text;
  if (text) $("message").scrollIntoView({ block: "nearest" });
}
const guard = (work) => async (event) => {
  try { await work(event); } catch (error) { say(error.message, true); }
};

// Jobs -----------------------------------------------------------------
async function follow() {
  running = true; update();
  try {
    for (;;) {
      const job = await api("/api/status");
      if (job.state !== "running") {
        if (job.message) say(job.message, job.state === "error");
        return job;
      }
      const known = job.total > 0;
      if (known) { $("bar").max = job.total; $("bar").value = job.done; } else $("bar").removeAttribute("value");
      let text = job.phase;
      if (known) text += `: ${job.done.toLocaleString()} of ${job.total.toLocaleString()}`;
      else if (job.done) text += `: ${job.done.toLocaleString()} found`;
      if (known && job.done > 20 && job.seconds > 10) {
        const minutes = Math.ceil(job.seconds / job.done * (job.total - job.done) / 60);
        text += minutes > 90 ? `, about ${Math.round(minutes / 60)} hours left` : `, about ${minutes} min left`;
      }
      $("phase").textContent = text;
      $("note").textContent = job.note;
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  } finally { running = false; update(); }
}

// References -----------------------------------------------------------
async function upload(files) {
  if (!files.length || running) return;
  say("");
  const failed = [];
  for (const file of files) {
    try { await api(`/api/refs/add?name=${encodeURIComponent(file.name)}`, undefined, file); }
    catch (error) { failed.push(error.message); }
  }
  await checkRefs();
  if (failed.length) say(failed.join("\n"), true);
}
async function checkRefs() {
  clearResults();
  $("accept").checked = false;
  await loadRefs();
  if (!refs.length) return;
  await api("/api/refs/check", {});
  await follow();
  await loadRefs();
}
async function loadRefs() {
  const data = await api("/api/refs");
  refs = data.refs; refsProblem = refs.length ? data.problem : "";
  $("refs").replaceChildren(...refs.map((ref) => {
    const waiting = ref.problem === "not checked yet";
    const remove = el("button", { textContent: "Remove", disabled: running });
    remove.setAttribute("aria-label", `Remove ${ref.name}`);
    remove.onclick = guard(async () => { await api("/api/refs/remove", { name: ref.name }); await checkRefs(); });
    return el("li", { className: waiting ? "" : ref.problem ? "bad" : "ok" },
      el("img", { src: `/api/ref-image?name=${encodeURIComponent(ref.name)}&v=${waiting ? 0 : 1}`, alt: ref.name }),
      el("span", { textContent: waiting ? "Checking…" : ref.problem ? `Not used: ${ref.problem}` : "Good" }), remove);
  }));
  update();
}

// Folders --------------------------------------------------------------
function addFolder(path) {
  if (!folders.includes(path)) folders.push(path);
  drawFolders();
}
function drawFolders() {
  $("folders").replaceChildren(...folders.map((path) => {
    const remove = el("button", { textContent: "Remove" });
    remove.setAttribute("aria-label", `Remove ${path}`);
    remove.onclick = () => { folders = folders.filter((other) => other !== path); drawFolders(); };
    return el("li", {}, el("span", { textContent: path }), remove);
  }));
  update();
}
async function open(path) {
  let data;
  try { data = await api("/api/browse", { path }); }
  catch (error) { $("browse-error").textContent = error.message; $("browse-error").hidden = false; return; }
  $("browse-error").hidden = true;
  listingPath = data.path;
  $("path").value = data.path;
  $("shortcuts").replaceChildren(...data.shortcuts.map((s) => {
    const button = el("button", { textContent: s.name, title: s.path }); button.onclick = () => open(s.path); return button;
  }));
  const rows = data.folders.map((folder) => {
    const enter = el("button", { className: "open", textContent: folder.name }); enter.onclick = () => open(folder.path);
    const add = el("button", { className: "add", textContent: folders.includes(folder.path) ? "Added" : "Add" });
    add.setAttribute("aria-label", `Add ${folder.name}`);
    add.onclick = () => { addFolder(folder.path); add.textContent = "Added"; };
    return el("li", {}, enter, add);
  });
  if (data.parent) {
    const up = el("button", { className: "open", textContent: "↑ Up one folder" }); up.onclick = () => open(data.parent);
    rows.unshift(el("li", {}, up));
  }
  if (!data.folders.length) rows.push(el("li", {}, el("span", { className: "open", textContent: "No folders in here" })));
  $("listing").replaceChildren(...rows);
  $("listing").scrollTop = 0;
}

// Automatic mode -------------------------------------------------------
async function loadSweep() {
  sweepInfo = await api("/api/sweep");
  $("places").replaceChildren(...sweepInfo.places.map((p) => el("li", {
    textContent: p.path === "/" ? "This computer’s main drive" : p.path + (p.read_only ? " (read-only, so nothing can be deleted there)" : "") })));
  $("unopened").hidden = !sweepInfo.unopened.length;
  $("unopened").textContent = `Not open, so not searched: ${sweepInfo.unopened.join(", ")}. To include them, open them in your file manager, then reload this page.`;
  update();
}

// Results --------------------------------------------------------------
function clearResults() { results = []; choices.clear(); $("review").hidden = true; }
const ticked = (r) => choices.get(r.id) ?? r.score >= Number($("slider").value);

async function loadResults() {
  const data = await api("/api/results");
  results = data.results; shown.yes = shown.no = PAGE;
  const s = data.summary;
  if (s.files === undefined) return;
  const parts = [`${plural(s.files, "file")} checked`, `${s.no_face.toLocaleString()} without a usable face`];
  if (s.skipped) parts.push(`${s.skipped.toLocaleString()} skipped`);
  if (s.errors) parts.push(`${s.errors.toLocaleString()} unreadable`);
  if (s.sparse_videos) parts.push(`${plural(s.sparse_videos, "long video")} checked less closely`);
  $("summary").textContent = `${parts.join(", ")}. Full report: ${data.report}`;
  $("problems").hidden = !s.problems.length;
  $("problems").firstChild.textContent = "Files that could not be checked";
  $("problems").lastChild.textContent = s.problems.join("\n");
  $("review").hidden = false;
  draw();
}
function card(r) {
  const name = r.path.split(/[\\/]/).pop();
  const box = el("input", { type: "checkbox", checked: ticked(r) });
  box.setAttribute("aria-label", `Move ${name}`);
  const node = el("label", { className: ticked(r) ? "card on" : "card", title: r.path },
    el("img", { className: "photo", loading: "lazy", src: `/api/preview?id=${r.id}`, alt: "" }),
    el("img", { className: "face", loading: "lazy", src: `/api/preview?id=${r.id}&face`, alt: "" }), box,
    el("div", {}, el("b", { textContent: name }), el("small", {
      textContent: `${Math.round(r.score * 100)}% similar` + (r.type === "video" ? `, video at ${Math.floor(r.time / 60)}:${String(Math.floor(r.time % 60)).padStart(2, "0")}` : "") })));
  // Stay in place when ticked by hand, so cards don't jump around under the pointer.
  box.onchange = () => { choices.set(r.id, box.checked); node.classList.toggle("on", box.checked); totals(); };
  return node;
}
function draw() {
  const limit = Number($("slider").value);
  $("slider-value").textContent = `${Math.round(limit * 100)}%`;
  const groups = { yes: results.filter((r) => r.score >= limit), no: results.filter((r) => r.score < limit) };
  for (const key of ["yes", "no"]) {
    $(key).replaceChildren(...groups[key].slice(0, shown[key]).map(card));
    $(`${key}-more`).hidden = groups[key].length <= shown[key];
  }
  $("yes-title").textContent = groups.yes.length ? `Matches (${groups.yes.length.toLocaleString()})` : "No matches at this sensitivity";
  $("no-title").textContent = groups.no.length ? `Possible, not ticked (${groups.no.length.toLocaleString()})` : "";
  totals();
}
function totals() {
  const chosen = results.filter(ticked);
  $("move").textContent = `Move ${plural(chosen.length, "file")} to quarantine`;
  $("move").disabled = running || !chosen.length;
}

async function loadQuarantines() {
  const list = await api("/api/quarantines");
  $("quarantine").hidden = !list.length;
  $("quarantines").replaceChildren(...list.map((q) => {
    const undo = el("button", { textContent: "Put all back", disabled: running });
    undo.onclick = guard(async () => { await api("/api/undo", { id: q.id }); clearResults(); await follow(); await loadQuarantines(); });
    const remove = el("button", { className: "danger", textContent: "Delete permanently…", disabled: running });
    remove.onclick = () => {
      $("confirm-text").textContent = `${plural(q.files, "file")} (${size(q.size)}) in ${q.path}. This cannot be undone.`;
      $("confirm-word").value = "";
      $("confirm-form").onsubmit = guard(async (event) => {
        event.preventDefault();
        if ($("confirm-word").value !== "DELETE") { $("confirm-word").focus(); return; }
        $("confirm").close();
        await api("/api/delete", { id: q.id, confirm: "DELETE" });
        await follow(); await loadQuarantines();
      });
      $("confirm").showModal();
    };
    return el("li", {}, el("span", { textContent: `${q.path}: ${plural(q.files, "file")}, ${size(q.size)}` }), undo, remove);
  }));
}

function update() {
  const good = refs.filter((r) => !r.problem).length, bad = refs.some((r) => r.problem && r.problem !== "not checked yet");
  const usable = good > 0 && !refsProblem;
  $("accept-row").hidden = !(bad && usable) || running;
  const note = refsProblem || (usable && good < 3 && !running ? "Add a few more photos of this person. With fewer than 3, more photos will be missed." : "");
  $("refs-note").textContent = note; $("refs-note").hidden = !note;
  const hint = !usable ? "Add photos of the person first." : bad && !$("accept").checked ? "Remove the photos marked in red, or tick the box to continue." :
    !folders.length ? "Add at least one folder." : "";
  $("scan").disabled = running || Boolean(hint);
  $("scan-hint").textContent = running ? "" : hint;
  $("progress").hidden = !running;
  for (const id of ["files", "quit", "thorough", "add-folder"]) $(id).disabled = running;
  for (const button of document.querySelectorAll("#refs button, #folders button, #quarantines button")) button.disabled = running;
  if (auto && sweepInfo) {
    const again = sweepInfo.unfinished, ready = usable && !bad && good >= 3;
    $("sweep-label").hidden = $("sweep-word").hidden = again;
    $("sweep").textContent = again ? "Continue" : "Start deleting";
    $("sweep").disabled = running || !ready || (!again && $("sweep-word").value !== "DELETE");
    $("erase").disabled = $("sweep-word").disabled = running || again;
    $("sweep-hint").textContent = running ? "" : !ready ? "Add at least 3 good photos of the person and remove any marked in red." : again ? "The last run was not finished." : "";
    $("accept-row").hidden = true;
    $("scan-section").hidden = !running;
  }
  totals();
}

// Wiring ---------------------------------------------------------------
$("files").onchange = guard(async (e) => { const files = [...e.target.files]; e.target.value = ""; await upload(files); });
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = guard(async (e) => { e.preventDefault(); $("drop").classList.remove("over"); await upload([...e.dataTransfer.files]); });
$("accept").onchange = update;
$("add-folder").onclick = () => { $("browser").showModal(); open(listingPath); };
$("go").onsubmit = (e) => { e.preventDefault(); open($("path").value.trim()); };
$("add-this").onclick = () => { addFolder(listingPath); $("browser").close(); };
$("close-browser").onclick = () => $("browser").close();
$("confirm-cancel").onclick = () => $("confirm").close();
$("scan").onclick = guard(async () => {
  say(""); clearResults();
  await api("/api/scan", { folders, thorough: $("thorough").checked });
  if ((await follow()).state === "done") await loadResults();
});
$("sweep-word").oninput = update;
$("sweep-form").onsubmit = guard(async (event) => {
  event.preventDefault();
  if ($("sweep").disabled) return;
  say("");
  await api("/api/sweep/start", { confirm: $("sweep-word").value, erase: $("erase").checked });
  $("sweep-word").value = "";
  await follow();
  await loadRefs(); await loadSweep(); await loadQuarantines();
});
$("cancel").onclick = guard(async () => { await api("/api/cancel", {}); $("phase").textContent = "Stopping…"; });
$("slider").oninput = () => { shown.yes = shown.no = PAGE; draw(); };
for (const key of ["yes", "no"]) $(`${key}-more`).onclick = () => { shown[key] += PAGE; draw(); };
$("move").onclick = guard(async () => {
  await api("/api/move", { ids: results.filter(ticked).map((r) => r.id) });
  const job = await follow();
  await loadResults(); await loadQuarantines();
  say(job.message, job.state === "error");
});
$("quit").onclick = guard(async () => { await api("/api/quit", {}); document.body.replaceChildren(el("main", {}, el("p", { textContent: "Closed. You can close this tab." }))); });

guard(async () => {                    // pick up where a reloaded page left off
  auto = (await api("/api/mode")).auto;
  if (auto) {
    document.body.className = "auto";
    document.title = $("title").textContent = "Photo Cleaner";
    $("quarantine-title").textContent = "Set aside";
    await loadSweep();
  }
  await loadRefs(); await loadQuarantines();
  const job = await api("/api/status");
  if (auto && job.kind === "sweep" && job.message) say(job.message, job.state === "error");
  if (auto && job.state !== "running" && refs.some((r) => r.problem === "not checked yet")) await checkRefs();
  if (job.state === "running") { await follow(); await loadRefs(); await loadQuarantines(); if (auto) await loadSweep(); }
  await loadResults();
  update();
})();
