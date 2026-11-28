// Render a GLB through the website's own three.js scene, in headless Chrome.
//
//   node tools/render_glb/render.mjs job.json
//
// job.json: {"glb": "/abs/model.glb", "out": "/abs/prefix",
//            "registered": {"width": W, "height": H, "bounds": [l, r, b, t]},   (optional)
//            "posed": {"views": {"front": {"yaw": 0}, ...}, "lensCentersCm": [[x,y],[x,y]],
//                      "occluder": true},                                      (optional)
//            "align": {"frame": "/abs/camera.jpg", "lensCentersCm": [...], "points": {name: [x,y,z] m}}}
//                                                                              (optional)
// Writes <out>-registered.png and <out>-<view>.png, and prints timings as JSON.
// The frontend's TypeScript modules are served with their types stripped, so the
// renderer, lights, transforms and occluder are exactly the site's.
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { createServer } from "node:http";
import { stripTypeScriptTypes } from "node:module";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";

const HERE = new URL(".", import.meta.url).pathname;
const FRONTEND = resolve(HERE, "../../frontend");
const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const job = JSON.parse(readFileSync(process.argv[2], "utf8"));
const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".ts": "text/javascript", ".html": "text/html",
                ".glb": "model/gltf-binary", ".wasm": "application/wasm", ".jpg": "image/jpeg", ".png": "image/png" };

const server = createServer((request, response) => {
  const path = decodeURIComponent(new URL(request.url, "http://x").pathname);
  let file = null;
  if (path === "/") file = join(HERE, "harness.html");
  else if (path === "/align.html") file = join(HERE, "align.html");
  else if (path === "/model.glb") file = job.glb;
  else if (path === "/frame" && job.align) file = job.align.frame;
  else if (path.startsWith("/mediapipe-js/")) file = join(FRONTEND, "node_modules/@mediapipe/tasks-vision", path.slice(14));
  else if (path.startsWith("/mediapipe/")) file = join(FRONTEND, "public", path.slice(1));
  else if (path.startsWith("/three/")) file = join(FRONTEND, "node_modules", path.slice(1));
  else if (path.startsWith("/src/")) file = join(FRONTEND, path.slice(1));
  const allowed = file && (file === job.glb || file === join(HERE, "harness.html") || file === join(HERE, "align.html")
                           || (job.align && file === job.align.frame)
                           || resolve(file).startsWith(FRONTEND + "/"));
  if (!allowed || !existsSync(file)) {
    response.writeHead(404).end();
    return;
  }
  let body = readFileSync(file);
  if (extname(file) === ".ts") body = stripTypeScriptTypes(body.toString(), { mode: "strip" });
  response.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream" }).end(body);
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const site = `http://127.0.0.1:${server.address().port}/`;

const port = 9800 + Math.floor(Math.random() * 150);
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${port}`,
  `--user-data-dir=${mkdtempSync(join(tmpdir(), "render-glb-"))}`, "--ignore-gpu-blocklist",
  "--enable-unsafe-swiftshader", "--no-first-run", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 60 && !target; i++) {
  await sleep(200);
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page"); } catch {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const pending = new Map();
ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  else if (msg.method === "Runtime.exceptionThrown") console.error("page exception:", msg.params.exceptionDetails.exception?.description);
  else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") console.error("page error:", msg.params.args.map((a) => a.value ?? a.description).join(" "));
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const n = ++id;
  pending.set(n, (msg) => (msg.error ? reject(new Error(`${method}: ${msg.error.message}`)) : resolve(msg.result)));
  ws.send(JSON.stringify({ id: n, method, params }));
});
const evaluate = async (expression) => {
  const result = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? "evaluation failed");
  return result.result.value;
};
const save = (name, dataUrl) => writeFileSync(`${job.out}-${name}.png`, Buffer.from(dataUrl.split(",")[1], "base64"));

let exitCode = 0;
try {
  await send("Runtime.enable");
  await send("Page.navigate", { url: job.align ? `${site}align.html` : site });
  for (let i = 0; i < 100 && !(await evaluate("!!window.harnessReady").catch(() => false)); i++) await sleep(100);
  const timings = {};
  if (job.align) {
    const { frame, ...options } = job.align;
    const result = await evaluate(`harness.align(${JSON.stringify({ frameUrl: "/frame", modelUrl: "/model.glb", ...options })})`);
    if (result.error) throw new Error(result.error);
    save("overlay", result.overlay);
    save("mirrored", result.mirrored);
    delete result.overlay; delete result.mirrored;
    writeFileSync(`${job.out}-align.json`, JSON.stringify(result));
  }
  if (job.registered) {
    save("registered", await evaluate(`harness.registered(${JSON.stringify({ url: "/model.glb", ...job.registered })})`));
  }
  if (job.posed) {
    const result = await evaluate(`harness.posed(${JSON.stringify({ url: "/model.glb", ...job.posed })})`);
    for (const [name, value] of Object.entries(result)) {
      if (value && value.image) { save(name, value.image); timings[name] = Math.round(value.ms * 10) / 10; }
    }
    timings.frameMs = Math.round(result.frameMs * 100) / 100;
    timings.triangles = result.triangles;
  }
  console.log(JSON.stringify(timings));
} catch (error) {
  console.error(error.message);
  exitCode = 1;
} finally {
  ws.close();
  chrome.kill();
  server.close();
}
process.exit(exitCode);
