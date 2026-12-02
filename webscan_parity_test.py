"""Unified Python <-> browser-native JS (webscan) parity test suite.

Extracts 1280x720 RGBA frames from the reference fixtures in examples/ and runs
them through the real nook.lol/static/webscan/*.js modules in Node.js (with a
local Python onnxruntime HTTP bridge validating the real exported .onnx.gz
assets), asserting exact parity with scanner.scan_media().
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import onnxruntime as ort

import scanner
from common import is_image_file

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
RUNNER_PATH = os.path.join(REPO_DIR, 'tools', 'webscan_parity_runner.mjs')
DEFAULT_WEBSCAN_DIR = os.path.abspath(
    os.path.join(REPO_DIR, '..', '..', 'AppEngine', 'catalog-scanner', 'static', 'webscan')
)
WEBSCAN_DIR = os.environ.get('WEBSCAN_DIR', DEFAULT_WEBSCAN_DIR)

# Frame strides matching native_client.js (30 fps switch clips)
MODE_FRAME_STRIDE = {
    'critters': 1,
    'music': 2,
    'catalog': 3,
    'recipes': 4,
    'storage': 4,
    'achievements': 4,
    'reactions': 3,
}


class _OrtBridgeServer:
    """Tiny localhost HTTP bridge exposing Python onnxruntime to Node parity tests."""

    def __init__(self):
        self._sessions = {}
        self._lock = threading.Lock()
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                parsed = urlparse(self.path)
                length = int(self.headers.get('Content-Length', '0'))
                body = self.rfile.read(length)

                if parsed.path == '/create':
                    key = hashlib.sha256(body).hexdigest()[:16]
                    with bridge._lock:
                        if key not in bridge._sessions:
                            bridge._sessions[key] = ort.InferenceSession(
                                body, providers=['CPUExecutionProvider']
                            )
                    resp = json.dumps({'id': key}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if parsed.path == '/run':
                    qs = parse_qs(parsed.query)
                    sid = qs.get('id', [''])[0]
                    input_name = qs.get('input', ['images'])[0]
                    dims = tuple(int(x) for x in self.headers.get('X-Dims', '').split(',') if x)
                    sess = bridge._sessions.get(sid)
                    if sess is None:
                        self.send_error(404, 'Unknown session')
                        return
                    arr = np.frombuffer(body, dtype=np.float32).reshape(dims)
                    out_name = sess.get_outputs()[0].name
                    out = sess.run([out_name], {input_name: arr})[0]
                    out_f32 = np.ascontiguousarray(out, dtype=np.float32)
                    raw = out_f32.tobytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/octet-stream')
                    self.send_header('X-Dims', ','.join(str(d) for d in out_f32.shape))
                    self.send_header('X-Output-Name', out_name)
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_error(404)

        self._httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self._httpd.server_address[1]}'
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()


def _extract_rgba_frames(media_path, stride=3):
    """Extract 1280x720 RGBA frames into a temporary binary file."""
    frames = []
    if is_image_file(media_path):
        img = cv2.imread(media_path)
        assert img is not None, f'Failed to read {media_path}'
        if img.shape[1] != 1280 or img.shape[0] != 720:
            img = cv2.resize(img, (1280, 720))
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGBA))
    else:
        cap = cv2.VideoCapture(media_path)
        assert cap.isOpened(), f'Failed to open {media_path}'
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    if frame.shape[1] != 1280 or frame.shape[0] != 720:
                        frame = cv2.resize(frame, (1280, 720))
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
                idx += 1
        finally:
            cap.release()
    return frames


@unittest.skipUnless(
    os.path.isdir(WEBSCAN_DIR) and shutil.which('node'),
    f'Requires Node.js and webscan directory at {WEBSCAN_DIR}',
)
class WebscanParityTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls._bridge = _OrtBridgeServer()

    @classmethod
    def tearDownClass(cls):
        cls._bridge.close()

    def _run_js_scan(self, media_path, expected_mode, locale='auto', for_sale=False):
        stride = MODE_FRAME_STRIDE.get(expected_mode, 3)
        frames = _extract_rgba_frames(media_path, stride=stride)
        with tempfile.NamedTemporaryFile(suffix='.rgba', delete=False) as tf:
            frames_file = tf.name
            for fr in frames:
                tf.write(fr.tobytes())
        try:
            cmd = [
                'node',
                RUNNER_PATH,
                '--webscan-dir', WEBSCAN_DIR,
                '--frames-file', frames_file,
                '--ort-url', self._bridge.url,
                '--locale', locale,
                '--for-sale', '1' if for_sale else '0',
                '--is-image', '1' if is_image_file(media_path) else '0',
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                self.fail(f'Node parity runner failed ({proc.returncode}):\n{proc.stderr}')
            return json.loads(proc.stdout)
        finally:
            if os.path.exists(frames_file):
                os.unlink(frames_file)

    def _assert_parity(self, rel_path, expected_mode, locale='auto', for_sale=False, check_details=False):
        media_path = os.path.join(REPO_DIR, rel_path)
        if not os.path.exists(media_path):
            self.skipTest(f'Fixture not present: {rel_path}')

        py_res = scanner.scan_media(media_path, for_sale=for_sale, locale=locale)
        js_res = self._run_js_scan(media_path, expected_mode, locale=locale, for_sale=for_sale)

        self.assertEqual(js_res['detectedMode'], expected_mode)
        self.assertEqual(js_res['mode'], py_res.mode.name.lower())
        self.assertEqual(js_res['locale'], py_res.locale)
        self.assertEqual(js_res['items'], py_res.items)
        if check_details:
            self.assertEqual(js_res.get('details'), py_res.details)

    def test_parity_catalog(self):
        self._assert_parity('examples/catalog.mp4', 'catalog')

    def test_parity_catalog_for_sale(self):
        self._assert_parity('examples/catalog.mp4', 'catalog', for_sale=True)

    def test_parity_wardell(self):
        self._assert_parity('examples/extra/catalog_wardell.mp4', 'wardell')

    def test_parity_recipes(self):
        self._assert_parity('examples/recipes.mp4', 'recipes')

    def test_parity_recipes_workbench(self):
        self._assert_parity('examples/extra/recipes_wood.mp4', 'recipes')

    def test_parity_critters(self):
        self._assert_parity('examples/critters.mp4', 'critters')

    def test_parity_critters_pictures_mode(self):
        self._assert_parity('examples/extra/critters_picture_mode.mp4', 'critters')

    def test_parity_reactions(self):
        self._assert_parity('examples/reactions.jpg', 'reactions')

    def test_parity_music(self):
        self._assert_parity('examples/music.mp4', 'music')

    def test_parity_storage(self):
        self._assert_parity('examples/extra/storage_sample.mp4', 'storage', check_details=True)

    def test_parity_achievements(self):
        self._assert_parity('examples/extra/achievements_sample.mp4', 'achievements', check_details=True)

    def test_parity_achievements_non_english(self):
        self._assert_parity('examples/extra/achievements_non_eng_sample.mp4', 'achievements', check_details=True)

    def test_parity_rejects_blank_frame(self):
        blank = np.zeros((720, 1280, 4), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.rgba', delete=False) as tf:
            frames_file = tf.name
            tf.write(blank.tobytes())
        try:
            proc = subprocess.run(
                [
                    'node',
                    RUNNER_PATH,
                    '--webscan-dir', WEBSCAN_DIR,
                    '--frames-file', frames_file,
                    '--ort-url', self._bridge.url,
                    '--is-image', '1',
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(proc.stdout)
            self.assertIsNone(res['detectedMode'])
        finally:
            if os.path.exists(frames_file):
                os.unlink(frames_file)


if __name__ == '__main__':
    unittest.main()
