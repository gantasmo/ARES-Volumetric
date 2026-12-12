// Bench server for the WebGPU page. Serves index.html, model files from a
// local directory under /models/, and appends every POST /report to a JSONL file.
// Usage: node serve.mjs <models_dir> [port] [report.jsonl]
// Reach it from the Quest with: adb reverse tcp:<port> tcp:<port>
import { createServer } from 'node:http';
import { createReadStream, appendFileSync, statSync } from 'node:fs';
import { join, resolve, extname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const modelsDir = resolve(process.argv[2] || 'models');
const port = Number(process.argv[3] || 8787);
const reportFile = resolve(process.argv[4] || 'report.jsonl');
const types = { '.html': 'text/html', '.json': 'application/json', '.js': 'text/javascript', '.onnx': 'application/octet-stream', '.onnx_data': 'application/octet-stream' };

function sendFile(res, path) {
  let st;
  try { st = statSync(path); } catch { res.writeHead(404).end(); return; }
  if (!st.isFile()) { res.writeHead(404).end(); return; }
  res.writeHead(200, { 'content-type': types[extname(path)] || 'application/octet-stream', 'content-length': st.size, 'access-control-allow-origin': '*' });
  createReadStream(path).pipe(res);
}

createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  if (req.method === 'GET') console.log(`GET ${url.pathname}`);
  if (req.method === 'POST' && url.pathname === '/report') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      appendFileSync(reportFile, body.replace(/\n/g, ' ') + '\n');
      try { const o = JSON.parse(body); console.log(o.log ?? JSON.stringify(o)); } catch { console.log(body); }
      res.writeHead(204).end();
    });
    return;
  }
  if (url.pathname === '/' || url.pathname === '/index.html') return sendFile(res, join(here, 'index.html'));
  if (url.pathname.startsWith('/models/')) {
    const p = resolve(modelsDir, decodeURIComponent(url.pathname.slice('/models/'.length)));
    if (!p.startsWith(modelsDir + sep)) { res.writeHead(403).end(); return; }
    return sendFile(res, p);
  }
  res.writeHead(404).end();
}).listen(port, '127.0.0.1', () => console.log(`bench server on http://127.0.0.1:${port} models=${modelsDir}`));
