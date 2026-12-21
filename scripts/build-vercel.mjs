/**
 * Build statis frontend IsyaratKu untuk Vercel.
 * - Menyalin templates/index.html -> public/index.html (mengganti token Jinja2 asset_v)
 * - Menyuntikkan window.__ISYARATKU_BACKEND_URL__ dari Environment Variable Vercel (ISYARATKU_BACKEND_URL)
 * - Menyalin seluruh aset static/ -> public/static/
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const TEMPLATE_FILE = path.join(ROOT_DIR, 'templates', 'index.html');
const STATIC_SRC = path.join(ROOT_DIR, 'static');
const OUT_DIR = path.join(ROOT_DIR, 'public');
const STATIC_DST = path.join(OUT_DIR, 'static');

const buildVersion = String(Date.now());
const backendUrl = (
  process.env.ISYARATKU_BACKEND_URL ||
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  ''
)
  .trim()
  .replace(/\/+$/, '');

// Bersihkan dan buat folder output public/
fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

// Proses templates/index.html -> public/index.html
let html = fs.readFileSync(TEMPLATE_FILE, 'utf-8');
html = html.replace(/\{\{\s*asset_v\s*\|\s*default\(1\)\s*\}\}/g, buildVersion);

const runtimeConfigScript = `  <script>window.__ISYARATKU_BACKEND_URL__ = ${JSON.stringify(backendUrl)};</script>\n`;
const appScriptMarker = '  <!-- Application Logic -->';
if (html.includes(appScriptMarker)) {
  html = html.replace(appScriptMarker, `${runtimeConfigScript}${appScriptMarker}`);
} else {
  html = html.replace('</body>', `${runtimeConfigScript}</body>`);
}

fs.writeFileSync(path.join(OUT_DIR, 'index.html'), html, 'utf-8');

// Salin seluruh aset statis (CSS, JS, logo, foto & video Kamus)
fs.cpSync(STATIC_SRC, STATIC_DST, { recursive: true });

console.log(`[build-vercel] Output siap di: ${OUT_DIR}`);
console.log(`[build-vercel] Asset version: ${buildVersion}`);
console.log(
  `[build-vercel] Backend URL: ${backendUrl || '(belum diset — atur env ISYARATKU_BACKEND_URL di Vercel)'}`
);
