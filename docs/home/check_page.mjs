// Checks the built home page in a browser without a window:
//     node docs/home/check_page.mjs build/site/index.html [folder for pictures]
// Needs Node.js 22 or newer and Edge, Chrome or Chromium; another program: BROWSER=<program> node ...
// The page may also be an address, for example http://localhost:8000/.
// Prints one line per check and ends with an error if one of them fails.
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const [target, pictures] = process.argv.slice(2);
const wait = ms => new Promise(done => setTimeout(done, ms));
let failed = 0;
const check = (name, ok, detail = "") => {
    console.log(`${ok ? "ok    " : "FAILED"} ${name}${detail === "" ? "" : ": " + detail}`);
    if (!ok) failed++;
};

// ---- a plain server for the built site ----
let address = target;
if (!/^https?:/.test(target)) {
    const root = path.dirname(path.resolve(target));
    const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json", ".svg": "image/svg+xml",
        ".webp": "image/webp", ".png": "image/png", ".mp4": "video/mp4", ".woff2": "font/woff2" };
    const server = http.createServer((request, answer) => {
        const file = path.join(root, decodeURIComponent(new URL(request.url, "http://x").pathname));
        if (!file.startsWith(root) || !fs.existsSync(file) || !fs.statSync(file).isFile()) return answer.writeHead(404).end();
        const data = fs.readFileSync(file);
        answer.writeHead(200, { "Content-Type": types[path.extname(file)] ?? "application/octet-stream", "Content-Length": data.length }).end(data);
    });
    await new Promise(done => server.listen(0, "127.0.0.1", done));
    address = `http://127.0.0.1:${server.address().port}/${path.basename(target)}`;
}

// ---- the browser ----
const programs = [process.env.BROWSER, "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/microsoft-edge", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"];
const program = programs.find(file => file && fs.existsSync(file));
if (!program) throw new Error("no browser found: set BROWSER to the program");
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "home-page-check-"));
const browser = spawn(program, ["--headless=new", "--disable-gpu", "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required", "--remote-debugging-port=0",
    `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });
let port;
for (let i = 0; i < 100 && !port; i++) {
    await wait(200);
    try { port = fs.readFileSync(path.join(profile, "DevToolsActivePort"), "utf8").split("\n")[0]; } catch {}
}
const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(tab => tab.type === "page");
const socket = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(done => socket.onopen = done);
const answers = new Map(), errors = [];
let calls = 0, files = [];
socket.onmessage = ({ data }) => {
    const { id, result, error, method, params } = JSON.parse(data);
    if (id) answers.get(id)(result ?? error);
    else if (method === "Runtime.exceptionThrown") errors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    else if (method === "Log.entryAdded" && params.entry.level === "error" && !params.entry.url?.endsWith("/favicon.ico")) errors.push(`${params.entry.text} ${params.entry.url ?? ""}`);
    else if (method === "Network.requestWillBeSent") files.push({ id: params.requestId, url: params.request.url, size: 0 });
    else if (method === "Network.loadingFinished") files.filter(file => file.id === params.requestId).forEach(file => file.size = params.encodedDataLength);
};
const send = (method, params = {}) => new Promise(done => {
    answers.set(++calls, done);
    socket.send(JSON.stringify({ id: calls, method, params }));
});
const js = async expression => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description);
    return result.value;
};
const until = async (expression, ms = 6000) => {
    for (const end = Date.now() + ms; Date.now() < end; await wait(100)) if (await js(expression)) return true;
    return false;
};
const press = async (key, code) => {
    for (const type of ["keyDown", "keyUp"]) await send("Input.dispatchKeyEvent", { type, key, code: key, windowsVirtualKeyCode: code });
};
const mouse = (type, x, y) => send("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1 });
const open = async (width, height, { dark = false, still = false, script = true, hash = "" } = {}) => {
    await send("Emulation.setScriptExecutionDisabled", { value: !script });
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 700 });
    await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: dark ? "dark" : "light" },
        { name: "prefers-reduced-motion", value: still ? "reduce" : "no-preference" }] });
    await send("Page.navigate", { url: "about:blank" });
    files = [];
    await send("Page.navigate", { url: address + hash });
    await until("document.readyState === 'complete'");
    await wait(700);
};
const picture = async name => {
    if (!pictures) return;
    fs.mkdirSync(pictures, { recursive: true });
    fs.writeFileSync(path.join(pictures, name + ".png"), Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
};
for (const domain of ["Page", "Runtime", "Log", "Network"]) await send(domain + ".enable");
await send("Network.setCacheDisabled", { cacheDisabled: true });

const shown = "document.querySelector('.lf-step.lf-on')", clip = shown + ".querySelector('video')";
const sideways = "document.documentElement.scrollWidth - document.documentElement.clientWidth";

// ---- the first screen: what is loaded, what moves ----
await open(1440, 900);
const steps = await js("[...document.querySelectorAll('.lf-step')].map(step => step.id)"), chip = i => `document.querySelectorAll('.lf-chips button')[${i}]`;
check("the first clip starts by itself", await until(`!${clip}.paused && ${clip}.currentTime > 0.1`), `${steps.length} steps`);
const media = files.filter(file => /\.(mp4|webp|png|jpg)$/.test(file.url)).map(file => path.basename(file.url)), kB = n => Math.round(n / 1000);
check("of the clips and pictures only those of the first step are loaded, and of the next one when it is near",
    media.slice(0, 2).join() === `${steps[0]}.webp,${steps[0]}.mp4` && media.slice(2).every(file => file.startsWith(steps[1] + ".")), media.join(", "));
const weight = list => kB(list.reduce((sum, file) => sum + file.size, 0)) + " kB";
console.log(`       first screen: ${files.length} files, ${weight(files)}, of them clips and pictures ${weight(files.filter(file => file.url.includes("/home/")))}`);
const own = ["", new URL(address).host, "duc-nguyen1410.github.io"];        // the last one: the list of versions of the published site
const others = [...new Set(files.map(file => new URL(file.url).host))].filter(host => !own.includes(host));
check("nothing comes from another server", others.length === 0, others.join(", "));
await picture("light");

// ---- the window ----
const atEnd = `new Promise(done => ${clip}.addEventListener("ended", () => setTimeout(done, 700), { once: true }))`;      // 0.7 s after the end
await js(atEnd);
check("after a clip the next step follows and plays", await js(`${shown}.id === "${steps[1]}" && !${clip}.paused`));
await js(chip(3) + ".click()");
await js(atEnd);
check("after a click the chosen step stays and repeats", await js(`${shown}.id === "${steps[3]}" && !${clip}.paused && ${clip}.currentTime < 2`));
await js("document.querySelector('[data-do=play]').click()");
check("Pause stops the clip", await js(`${clip}.paused && document.querySelector('[data-do=play]').textContent === "Play"`));
await js("document.querySelector('[data-do=play]').click()");
check("Play starts it again", await until(`!${clip}.paused`));
await js("scrollTo(0, 2500)");
check("the clip stops when it is out of view", await until(`${clip}.paused`));
await js("scrollTo(0, 0)");
check("and goes on when it is seen again", await until(`!${clip}.paused`));
const broken = [];
for (const [i, name] of steps.entries()) {
    await js(chip(i) + ".click()");
    if (!await until(`${shown}.id === "${name}" && ${clip}.readyState > 1 && ${clip}.videoWidth === 4 * ${clip}.videoHeight`)) broken.push(name);
}
check("every step has its clip", broken.length === 0, broken.join(", "));
const plain = await js(`[...document.querySelectorAll(".lf-chips")].flatMap(row => [...row.children].slice(1)).map(b => document.querySelectorAll(".lf-step")[b.dataset.go])
    .filter(step => !step.querySelector(".lf-new")).map(step => step.id)`);
check("every step after the first of its tab marks its new lines", plain.length === 0, plain.join(", "));
await open(1440, 900, { hash: "#" + steps.at(-1) });
check("index.html#<step> opens a step", await js(`${shown}.id === "${steps.at(-1)}"`), "#" + steps.at(-1));

// ---- the sliders ----
const boxes = await js("document.querySelectorAll('.lf-ask').length");
for (let k = 0; k < boxes; k++) {
    const box = `document.querySelectorAll('.lf-ask')[${k}]`, film = box + ".querySelector('video')",
        words = `(b => "state " + b.querySelector("input").value + ": " + b.querySelector(".lf-now").textContent)(${box})`;
    await js(box + ".scrollIntoView({ block: 'center' })");
    check(`slider ${k + 1}: the clip starts when it is seen`, await until(`!${film}.paused && ${film}.currentTime > 0.1`));
    const [x, y, width] = await js(`(() => { const r = ${box}.querySelector("input").getBoundingClientRect(); return [r.left, r.top + r.height / 2, r.width]; })()`);
    const seen = [];
    for (const part of [0.75, 0.3]) {
        await mouse("mousePressed", x + width / 2, y);
        for (let i = 1; i <= 8; i++) await mouse("mouseMoved", x + width * (0.5 + (part - 0.5) * i / 8), y);
        await mouse("mouseReleased", x + width * part, y);
        await wait(300);
        const before = await js(words);
        await wait(2500);
        seen.push(before, await js(words));
    }
    check(`slider ${k + 1}: a chosen state stays`, seen[0] === seen[1] && seen[2] === seen[3] && seen[0] !== seen[2] && await js(`!${film}.paused`), seen[0] + ", " + seen[2]);
    await js(box + ".querySelector('input').focus()");
    const old = await js(words);
    await press("ArrowRight", 39);
    await wait(200);
    check(`slider ${k + 1}: an arrow key goes to the next state`, old !== await js(words), old + ", " + await js(words));
    await js(film + ".click()");
    check(`slider ${k + 1}: a click on the clip goes through all states again`, await until(`${words} !== ${JSON.stringify(await js(words))}`, 9000));
}
await picture("light_sliders");

// ---- widths ----
for (const width of [1440, 1200, 1110, 1000, 960, 768, 375, 320]) {
    await open(width, 900, { still: true });
    await js(`document.documentElement.style.setProperty("--pst-font-family-monospace", "'Courier New'")`);       // as wide as the code fonts of phones and Macs
    const cut = [], hidden = [], heights = new Set();
    for (const [i, name] of steps.entries()) {
        await js(chip(i) + ".click()");
        const [script, equation, height] = await js(`(() => { const p = ${shown}, w = e => e.scrollWidth - e.clientWidth;
            return [Math.max(...[p, ...document.querySelectorAll(".lf-ask")].map(e => w(e.querySelector("pre")))), w(p.querySelector(".lf-eq")), document.querySelector(".lf-win").offsetHeight]; })()`);
        heights.add(height);
        if (script > 0 || equation > 0) cut.push(`${name} ${Math.max(script, equation)} px`);
        if (!await js(`[...document.querySelectorAll(".lf-tabs [aria-current], .lf-chips.lf-on [aria-current]")].every(b => {
            const button = b.getBoundingClientRect(), row = b.parentElement.getBoundingClientRect(); return button.left >= row.left - 1 && button.right <= row.right + 1; })`)) hidden.push(name);
    }
    check(`${width} px: the page does not scroll sideways`, await js(sideways) === 0);
    if (width >= 375) check(`${width} px: the chosen tab and step are seen in full`, hidden.length === 0, hidden.join(", "));
    check(`${width} px: the window has one height for all steps`, heights.size === 1, [...heights].join(", ") + " px");
    if (width >= 768) check(`${width} px: all tabs are seen`, await js("(t => t.scrollWidth <= t.clientWidth)(document.querySelector('.lf-tabs'))"));
    if (width >= 375) check(`${width} px: every equation and script fits`, cut.length === 0, cut.join("; "));
    const rows = await js(`(() => { const r = [...document.querySelectorAll(".bd-header .nav-item, .bd-header .navbar-item")].filter(e => e.checkVisibility() && e.offsetHeight)
        .map(e => e.getBoundingClientRect()); return Math.round(Math.max(...r.map(q => q.top + q.height / 2)) - Math.min(...r.map(q => q.top + q.height / 2))); })()`);
    check(`${width} px: the menu bar has one row`, rows < 12, rows < 12 ? "" : `${rows} px between the entries`);
}

// ---- the switch for light and dark: in the menu bar, on a phone in the opened menu ----
for (const width of [1440, 960, 375]) {
    await open(width, 900, { still: true });
    const button = "[...document.querySelectorAll('.theme-switch-button')].find(e => e.checkVisibility())";
    if (!await js(`!!${button}`)) await js("document.querySelector('.primary-toggle').click()");
    const there = await until(`!!${button}`);
    if (there) await js(`${button}.click(); ${button}.parentElement.querySelector("button[data-mode=dark]").click()`);
    check(`${width} px: the switch turns the page dark`, there && await js("document.documentElement.dataset.theme === 'dark'"));
    await js("localStorage.clear()");
}

// ---- contrast of every text ----
const contrast = `(() => {
    const canvas = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    const over = (below, colour) => { canvas.fillStyle = "rgb(" + below + ")"; canvas.fillRect(0, 0, 1, 1); canvas.fillStyle = colour; canvas.fillRect(0, 0, 1, 1); return [...canvas.getImageData(0, 0, 1, 1).data].slice(0, 3); };
    const light = c => { const [r, g, b] = c.map(v => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const behind = e => e === null || e.className === "lf-clip" ? [255, 255, 255] : over(behind(e.parentElement), getComputedStyle(e).backgroundColor);
    const low = new Set(), walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let least = 99;
    while (walk.nextNode()) {                                    // not: the logo, and what the theme shows only with the keyboard
        const e = walk.currentNode.parentElement;
        if (!walk.currentNode.data.trim() || !e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) || e.closest("script, style, title, noscript, .headerlink, .copybtn, .navbar-brand, #pst-skip-link")) continue;
        const svg = e.closest("svg"), ground = behind(svg ? svg.parentElement : e), a = light(over(ground, getComputedStyle(e)[svg ? "fill" : "color"])), b = light(ground);
        const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
        least = Math.min(least, ratio);
        if (ratio < 4.5) low.add(walk.currentNode.data.trim().slice(0, 30) + " " + ratio.toFixed(2));
    }
    return [least.toFixed(2), [...low].slice(0, 6)];
})()`;
for (const dark of [false, true]) {
    await open(1440, 900, { dark, still: true });
    const low = new Set();
    let least = 99;
    for (const i of steps.keys()) {
        await js(chip(i) + ".click()");
        const [ratio, texts] = await js(contrast);
        least = Math.min(least, ratio);
        texts.forEach(text => low.add(text));
    }
    check(`${dark ? "dark" : "light"}: every text has a contrast of 4.5 or more`, low.size === 0, low.size ? [...low].join("; ") : `lowest ${least}`);
}

// ---- keyboard, less motion, no script ----
await open(1440, 900, { still: true });
const stops = [];
for (let i = 0; i < 90; i++) {
    await press("Tab", 9);
    stops.push(await js(`(() => { const e = document.activeElement; if (!e.closest("article")) return null;
        return [e.getAttribute("aria-label") || e.textContent.trim().slice(0, 20), getComputedStyle(e).outlineStyle !== "none"]; })()`));
}
const reached = stops.filter(Boolean);
check("Tab reaches the window, the sliders and the links, each with an outline", reached.length > 40 && reached.every(stop => stop[1]),
    `${reached.length} stops` + reached.filter(stop => !stop[1]).map(stop => ", none at " + stop[0]).join(""));
await open(1440, 900, { still: true });
await js("document.querySelector('.lf-ask').scrollIntoView({ block: 'center' })");
await wait(1500);
check("less motion: nothing moves by itself, no clip is loaded", await js("[...document.querySelectorAll('video')].every(v => v.paused)") && !files.some(file => file.url.endsWith(".mp4")));
await js("document.querySelector('.lf-play').click()");
check("less motion: Play still works", await until("!document.querySelector('.lf-ask video').paused"));
await open(1440, 900, { script: false });
check("without script the first step and all texts are there", await js(`${shown}.id === "${steps[0]}" && ${shown}.querySelector("pre").checkVisibility({ visibilityProperty: true })
    && !document.querySelector(".lf-ctl button").checkVisibility({ visibilityProperty: true })`));

// ---- pictures of the other looks ----
await open(1440, 900, { dark: true });
await wait(3000);
await picture("dark");
await js("document.querySelector('.lf-ask').scrollIntoView({ block: 'center' })");
await wait(4000);
await picture("dark_sliders");
await open(375, 812);
await wait(3000);
await picture("phone");
const lost = await js(`(async () => { const lost = []; for (const a of document.querySelectorAll("article a[href]")) { const to = new URL(a.href);
    if (to.origin !== location.origin) continue;
    const answer = await fetch(to.pathname), text = await answer.text();
    if (!answer.ok || to.hash && !text.includes('id="' + to.hash.slice(1) + '"')) lost.push(a.getAttribute("href")); } return lost; })()`);
check("every link inside the site leads to a page and a section", lost.length === 0, lost.join(", "));
const unseen = await js("[...document.querySelectorAll('article img')].filter(image => !image.alt).length");
check("every picture has an alternative text", unseen === 0);
check("no errors in the browser", errors.length === 0, [...new Set(errors)].join("; "));

await send("Browser.close");
await wait(800);
try { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); } catch {}
console.log(failed ? `${failed} checks failed` : "all checks passed");
process.exit(failed ? 1 : 0);
