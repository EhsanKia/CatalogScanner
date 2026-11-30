#!/usr/bin/env node
// Runs nook.lol/static/webscan/*.js modules directly in Node.js for Python <-> JS parity tests.
// Reads raw 1280x720 RGBA frames from a binary file and proxies ONNX sessions to a local Python ORT bridge.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const key = argv[i];
    if (!key.startsWith('--')) continue;
    const name = key.slice(2);
    const val = argv[i + 1];
    args[name] = val;
    i++;
  }
  return args;
}

const args = parseArgs(process.argv);
const webscanDir = args['webscan-dir'];
const framesFile = args['frames-file'];
const ortUrl = args['ort-url'];
const locale = args.locale || 'auto';
const forSale = args['for-sale'] === '1' || args['for-sale'] === 'true';
const isImage = args['is-image'] === '1' || args['is-image'] === 'true';

if (!webscanDir || !framesFile || !ortUrl) {
  console.error('Usage: webscan_parity_runner.mjs --webscan-dir DIR --frames-file BIN --ort-url URL');
  process.exit(2);
}

// Intercept relative /static/webscan/assets/* fetches and serve from disk.
const origFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = async (input, init) => {
  const urlStr = typeof input === 'string' ? input : input?.url || '';
  if (urlStr.startsWith('/static/webscan/assets/')) {
    const rel = urlStr.replace(/^\/static\/webscan\/assets\//, '').split('?')[0];
    const fullPath = path.join(webscanDir, 'assets', rel);
    const buf = fs.readFileSync(fullPath);
    return new Response(buf, { status: 200 });
  }
  return origFetch(input, init);
};

// Minimal ORT shim backed by Python onnxruntime HTTP bridge so we validate the real exported .onnx.gz assets.
class ParityTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
  dispose() {}
}

globalThis.__WEBSCAN_ORT__ = { Tensor: ParityTensor };
globalThis.__WEBSCAN_CREATE_SESSION__ = async (_ort, onnxBytes) => {
  const createResp = await origFetch(`${ortUrl}/create`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: onnxBytes,
  });
  if (!createResp.ok) {
    throw new Error(`ORT bridge /create failed: ${createResp.status}`);
  }
  const { id } = await createResp.json();
  return {
    async run(feeds) {
      const inputName = Object.keys(feeds)[0];
      const tensor = feeds[inputName];
      const bytes = new Uint8Array(
        tensor.data.buffer,
        tensor.data.byteOffset,
        tensor.data.byteLength
      );
      const runResp = await origFetch(`${ortUrl}/run?id=${encodeURIComponent(id)}&input=${encodeURIComponent(inputName)}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Dims': tensor.dims.join(','),
        },
        body: bytes,
      });
      if (!runResp.ok) {
        throw new Error(`ORT bridge /run failed: ${runResp.status} ${await runResp.text()}`);
      }
      const outDims = runResp.headers.get('X-Dims').split(',').map(Number);
      const outName = runResp.headers.get('X-Output-Name') || 'output';
      const outBuf = await runResp.arrayBuffer();
      const outData = new Float32Array(outBuf);
      return { [outName]: new ParityTensor('float32', outData, outDims) };
    },
  };
};

const importWebscan = (file) => import(pathToFileURL(path.join(webscanDir, file)).href);

const { FRAME_W, FRAME_H, detectFrameMode } = await importWebscan('common.js');
const { scanAchievements } = await importWebscan('achievements.js');
const { scanCatalog, scanWardell } = await importWebscan('catalog.js');
const { scanCritters } = await importWebscan('critters.js');
const { scanMusic } = await importWebscan('music.js');
const { scanReactions } = await importWebscan('reactions.js');
const { scanRecipes } = await importWebscan('recipes.js');
const { scanStorage } = await importWebscan('storage.js');

const SCANNERS = {
  achievements: scanAchievements,
  catalog: scanCatalog,
  wardell: scanWardell,
  recipes: scanRecipes,
  critters: scanCritters,
  reactions: scanReactions,
  music: scanMusic,
  storage: scanStorage,
};

const frameBytes = FRAME_W * FRAME_H * 4;
const rawAll = fs.readFileSync(framesFile);
const frameCount = Math.floor(rawAll.byteLength / frameBytes);

function getFrameRgba(idx) {
  const off = rawAll.byteOffset + idx * frameBytes;
  return new Uint8ClampedArray(rawAll.buffer, off, frameBytes);
}

let detectedMode = null;
let firstError = null;
const probeCount = Math.min(frameCount, 20);
for (let i = 0; i < probeCount; i++) {
  const det = detectFrameMode(getFrameRgba(i));
  if (det.mode) {
    detectedMode = det.mode;
    break;
  }
  if (det.error && !firstError) firstError = det.error.message;
}

if (!detectedMode) {
  process.stdout.write(JSON.stringify({ detectedMode: null, error: firstError || 'unknown_type' }));
  process.exit(0);
}

async function* frameGenerator() {
  for (let i = 0; i < frameCount; i++) {
    yield { rgba: getFrameRgba(i), t: i };
  }
}

const scanFn = SCANNERS[detectedMode];
const result = await scanFn(frameGenerator(), { locale, forSale, isImage });
process.stdout.write(JSON.stringify({ detectedMode, ...result }));
