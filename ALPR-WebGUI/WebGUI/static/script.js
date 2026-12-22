const $ = id => document.getElementById(id);
const stages = ["Image Enhancement", "Colour Image Processing", "Image Segmentation", "Feature Extraction", "Pattern Recognition"];
const settings = ["enh", "noise", "colour", "colour-op", "threshold", "kernel", "strategy"];
const escape = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
let items = [], results = [], nextId = 0, mode = "Automatic", autoStrategy = "Standard Mode", busy = false;
let low = 50, high = 150, startTime = 0;
const heldUrls = new Set();

function releaseUnusedUrls() {
    const used = new Set([...items, ...results].map(item => item.url));
    for (const url of heldUrls) {
        if (!used.has(url)) {
            URL.revokeObjectURL(url);
            heldUrls.delete(url);
        }
    }
}

function renderQueue() {
    $("file-count").textContent = `${items.length} image${items.length === 1 ? "" : "s"} selected`;
    $("queue").innerHTML = items.map(item => `<div class="thumb">${item.url ? `<img src="${item.url}" alt="Vehicle preview">` : `<div class="sample-car">${item.sample === 1 ? "🚙" : "🚘"}</div>`}<button class="remove" data-remove="${item.id}" aria-label="Remove ${escape(item.name)}" ${busy ? "disabled" : ""}>×</button><small title="${escape(item.name)}">${escape(item.name)}</small></div>`).join("");
    $("start").disabled = busy || !items.length;
    $("clear").disabled = busy || !items.length;
    ["upload", "drop", "sample", "auto", "manual", "standard", "advanced", "reset", "reset-canny"].forEach(id => $(id).disabled = busy);
    $("manual-panel").querySelectorAll("select,input").forEach(el => el.disabled = busy);
    releaseUnusedUrls();
}

function addFiles(fileList) {
    if (busy) return;
    const rejected = [];
    for (const file of fileList) {
        if (!["image/jpeg", "image/png", "image/webp", "image/bmp", "image/x-ms-bmp"].includes(file.type)) {
            rejected.push(file.name);
            continue;
        }
        const url = URL.createObjectURL(file);
        heldUrls.add(url);
        items.push({id: ++nextId, name: file.name, url});
    }
    $("file-error").hidden = !rejected.length;
    $("file-error").textContent = rejected.length ? `Unsupported image format: ${rejected.join(", ")}` : "";
    renderQueue();
}

$("drop").onclick = () => $("upload").click();
$("upload").onchange = event => { addFiles(event.target.files); event.target.value = ""; };
$("drop").ondragover = event => { event.preventDefault(); if (!busy) $("drop").classList.add("drag"); };
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = event => { event.preventDefault(); $("drop").classList.remove("drag"); addFiles(event.dataTransfer.files); };
$("sample").onclick = () => {
    if (!items.some(item => item.sample === 1)) items.push({id: ++nextId, name: "car_01.jpg", sample: 1});
    if (!items.some(item => item.sample === 2)) items.push({id: ++nextId, name: "car_02.jpg", sample: 2});
    renderQueue();
};
$("clear").onclick = () => { items = []; $("file-error").hidden = true; renderQueue(); };
$("queue").onclick = event => {
    const button = event.target.closest("[data-remove]");
    if (button && !busy) { items = items.filter(item => item.id !== Number(button.dataset.remove)); renderQueue(); }
};

function setMode(nextMode) {
    if (busy) return;
    mode = nextMode;
    const isAuto = mode === "Automatic";
    $("auto").classList.toggle("active", isAuto);
    $("manual").classList.toggle("active", !isAuto);
    $("auto").setAttribute("aria-pressed", String(isAuto));
    $("manual").setAttribute("aria-pressed", String(!isAuto));
    $("manual-panel").hidden = isAuto;
    $("auto-panel").hidden = !isAuto;
    updateModeNotice();
}
$("auto").onclick = () => setMode("Automatic");
$("manual").onclick = () => setMode("Manual");

function updateModeNotice() {
    $("mode-notice").textContent = mode === "Automatic" ? `Automatic / ${autoStrategy}` : "Manual / Custom parameters";
}
function setAutoStrategy(strategy) {
    if (busy || mode !== "Automatic") return;
    autoStrategy = strategy;
    const standard = strategy === "Standard Mode";
    $("standard").classList.toggle("active", standard);
    $("advanced").classList.toggle("active", !standard);
    $("standard").setAttribute("aria-pressed", String(standard));
    $("advanced").setAttribute("aria-pressed", String(!standard));
    updateModeNotice();
}
$("standard").onclick = () => setAutoStrategy("Standard Mode");
$("advanced").onclick = () => setAutoStrategy("Advanced Mode");

function clamp(value) { return Math.max(0, Math.min(255, Math.round(Number(value) || 0))); }
function syncCanny() {
    $("low-n").value = low; $("low-r").value = low;
    $("high-n").value = high; $("high-r").value = high;
}
function setLow(value) { low = clamp(value); if (low > high) high = low; syncCanny(); }
function setHigh(value) { high = clamp(value); if (high < low) low = high; syncCanny(); }
$("low-r").oninput = event => setLow(event.target.value);
$("high-r").oninput = event => setHigh(event.target.value);
$("low-n").oninput = event => { if (event.target.value !== "") setLow(event.target.value); };
$("high-n").oninput = event => { if (event.target.value !== "") setHigh(event.target.value); };
$("low-n").onblur = $("high-n").onblur = syncCanny;
$("reset-canny").onclick = () => { low = 50; high = 150; syncCanny(); };
$("reset").onclick = () => { settings.forEach(id => $(id).selectedIndex = id === "kernel" ? 1 : 0); low = 50; high = 150; syncCanny(); };

function configuration() {
    if (mode === "Automatic") return {"Processing Strategy": autoStrategy, "Parameter Selection": "System-selected (manual settings ignored)"};
    return {
        "Enhancement": $("enh").value, "Noise Reduction": $("noise").value,
        "Colour Space": $("colour").value, "Colour Processing": $("colour-op").value,
        "Thresholding": $("threshold").value, "Canny Thresholds": `${low} / ${high}`,
        "Morphological Kernel": $("kernel").value, "Search Strategy": $("strategy").value,
        "Feature Extraction": "Default", "Pattern Recognition": "Default"
    };
}

function renderResults() {
    $("summary").hidden = false;
    $("result-count").textContent = `${results.length} processed`;
    $("processed").textContent = results.length;
    $("matched").textContent = results.filter(item => item.sample).length;
    $("duration").textContent = `${((performance.now() - startTime) / 1000).toFixed(1)} s`;
    $("results").className = "table-wrap";
    $("results").innerHTML = `<table><thead><tr><th>Image</th><th>Plate Number</th><th>Status</th><th>Mode</th><th>Demo Time</th><th>Details</th></tr></thead><tbody>${results.map((item, index) => `<tr><td>${item.url ? `<img src="${item.url}" alt="">` : ""}${escape(item.name)}</td><td>${item.sample ? `<span class="plate">${escape(item.plate)}</span>` : "—"}</td><td class="${item.sample ? "accent" : ""}">${item.sample ? "Sample match" : "Not analyzed"}</td><td>${escape(item.strategy || "Manual Mode")}</td><td>${escape(item.time)} s</td><td><button class="secondary compact" data-detail="${index}">View details</button></td></tr>`).join("")}</tbody></table>`;
}

$("start").onclick = async () => {
    if (busy || !items.length) return;
    busy = true;
    results = [];
    const batch = [...items], runMode = mode, runStrategy = mode === "Automatic" ? autoStrategy : null, config = configuration();
    startTime = performance.now();
    $("detail").hidden = true;
    $("summary").hidden = true;
    $("results").className = "empty";
    $("results").textContent = "Simulating processing…";
    $("result-count").textContent = "0 processed";
    $("progress-area").hidden = false;
    $("start").textContent = "Processing…";
    renderQueue();
    try {
        for (let i = 0; i < batch.length; i++) {
            const begin = performance.now();
            const stageTimes = [];
            for (let j = 0; j < stages.length; j++) {
                const stageBegin = performance.now();
                $("current-stage").textContent = `Demo: ${stages[j]}`;
                $("current-file").textContent = `${i + 1} / ${batch.length} · ${batch[i].name}`;
                const percent = Math.round((i * stages.length + j) / (batch.length * stages.length) * 100);
                $("progress").value = percent;
                $("percentage").textContent = `${percent}%`;
                $("elapsed").textContent = `${((performance.now() - startTime) / 1000).toFixed(1)} s elapsed`;
                await delay(420);
                stageTimes.push(((performance.now() - stageBegin) / 1000).toFixed(2));
            }
            const item = batch[i];
            results.push({...item, mode: runMode, strategy: runStrategy, stageTimes, config, plate: item.sample === 1 ? "ABC 1234" : item.sample === 2 ? "XYZ 5678" : "—", time: ((performance.now() - begin) / 1000).toFixed(1)});
            renderResults();
        }
        $("progress").value = 100;
        $("percentage").textContent = "100%";
        $("current-stage").textContent = "Demo processing completed";
        $("elapsed").textContent = `${((performance.now() - startTime) / 1000).toFixed(1)} s elapsed`;
    } finally {
        busy = false;
        $("start").textContent = "▶ Start Recognition";
        renderQueue();
    }
};

$("results").onclick = event => {
    const button = event.target.closest("[data-detail]");
    if (!button) return;
    const item = results[Number(button.dataset.detail)];
    $("detail").hidden = false;
    $("detail").innerHTML = `<div class="between"><h2>Processing Details</h2><button id="close-detail" class="secondary compact">Close</button></div><p>${escape(item.name)} · ${escape(item.strategy ? `${item.mode} / ${item.strategy}` : "Manual Mode")}</p>${item.url ? `<img src="${item.url}" alt="Original uploaded image">` : ""}<div class="grid summary"><div class="metric"><small>Sample Plate</small><strong>${escape(item.plate)}</strong></div><div class="metric"><small>Simulated Processing Time</small><strong>${item.time} s</strong></div></div><h3>DIP Pipeline (Demo Timing)</h3>${stages.map((stage, i) => `<div class="stage between"><span>${i + 1}. ${stage}</span><small>${item.stageTimes[i]} s (simulated)</small></div>`).join("")}<h3>Selected Settings</h3>${Object.entries(item.config).map(([name, value]) => `<div class="stage between"><small>${escape(name)}</small><span>${escape(value)}</span></div>`).join("")}<p class="detail-note">No real image analysis was performed. Actual algorithm parameters and processing times will appear after backend integration.</p>`;
    $("close-detail").onclick = () => { $("detail").hidden = true; };
};

syncCanny();
renderQueue();
