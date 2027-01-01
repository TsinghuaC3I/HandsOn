"""CPU rollout tests with a real HTTP transport and episode-owned history."""
import http.server
import io
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE), str(Path(__file__).resolve().parent)]
from handson.evaluation import policy as benchmark_policy
from handson.evaluation import rollout as benchmark_rollout
from handson.evaluation import cameras as live_camera_probe
from handson.evaluation import history as entry

META = dict(model='hy', step=120000, checkpoint='/ckpt/fixture')


class Server:
    def __init__(self, drops=0, nan=False, horizon=30):
        self.requests, self.drops, self.nan = [], drops, nan
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.reply(META)

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                if outer.drops:
                    outer.drops -= 1
                    self.close_connection = True
                    self.connection.close()
                    return
                d = np.load(io.BytesIO(body), allow_pickle=False)
                outer.requests.append({k: d[k] for k in d.files})
                actions = np.zeros((horizon, 52)) + int(d['seed'])
                if outer.nan and int(d['request']) == 1:
                    actions[3, 7] = np.nan
                self.reply(dict(actions=[[None if np.isnan(v) else v for v in row] for row in actions.tolist()]))

            def reply(self, value):
                data = json.dumps(value).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.httpd.server_address[1]}'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def value(step):
    return 200 if step == 0 else step // 10


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.saved = live_camera_probe.render_probe
        retry = patch.object(benchmark_policy, "RETRY_WAIT_S", 0.01)
        retry.start()
        self.addCleanup(retry.stop)

    def tearDown(self):
        live_camera_probe.render_probe = self.saved

    def trial(self, frames=6, stride=10, wire='front', drops=0, nan=False, seconds=4.0,
              *, horizon=30, websocket=False, initial=0, **settings):
        if websocket:
            server = Mock()
            server.get_server_metadata.return_value = META
            server.infer.return_value = dict(actions=np.zeros((horizon, 52)))
            module = SimpleNamespace(WebsocketClientPolicy=lambda **kwargs: server)
            self.enterContext(patch.dict(sys.modules, {'openpi_client.websocket_client_policy': module}))
            transport = dict(transport='openpi_websocket', host='localhost', port=8000)
        else:
            server = Server(drops=drops, nan=nan, horizon=horizon)
            transport = dict(transport='http_physical_eef52', endpoint=server.url)
        env = SimpleNamespace(_control_dt=1/30, _physics_dt=1/120, _time_limit=seconds, env_step=0,
                              _n_substeps=4, _sim=SimpleNamespace(current_time_step_index=0))

        def step(command):
            env.env_step += 1
            env._sim.current_time_step_index += 4
            return None, 0, env.env_step == 110, False, {'succeed': env.env_step == 110}
        env.step = step
        rendered = []

        def render(env_, job, output, number, seed, phase, capture, *, save_png=True, image_sink=None):
            rendered.append(phase)
            v = value(env_.env_step)
            images = {k: np.full((4, 5, 3), v + i, dtype=np.uint8) for i, k in enumerate(entry.RENDER_VIEWS)}
            image_sink(images)
        live_camera_probe.render_probe = render

        class Video:
            def __init__(self, *a, **kw): self.n = 0
            def write(self, frames): self.n += 1
            def close(self): return {k: dict(exit_code=0, frames=self.n) for k in entry.RENDER_VIEWS}

        def measured(env):
            return np.arange(52, dtype=np.float32) + initial + env.env_step, {}

        render_stride = stride if frames > 1 else horizon
        job = dict(task='t24_place_ball_in_bowl', source_execution=None,
                   reference_provenance={'recorded_git': {'commit': 'fixture'}},
                   benchmark={'executor': 'legacy_native_eef', 'render_stride': render_stride},
                   policy_probe={'max_chunks': 120, 'prompt': 'Pick the golf ball and place it into the bowl.',
                                 'ffmpeg': 'fixture', 'required_metadata': META, 'front_wire_key': wire,
                                 'action_horizon': horizon, 'history_frames': frames, 'history_stride': stride,
                                 **transport, **settings})
        try:
            with tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                for i, k in enumerate(entry.RENDER_VIEWS):
                    Image.fromarray(np.full((4, 5, 3), 200 + i, dtype=np.uint8)).save(folder/f'initial_000_{k}.png')
                with patch.object(benchmark_rollout, 'Videos', Video), \
                     patch.object(benchmark_rollout, 'live_state', measured), \
                     patch.object(benchmark_rollout, 'command_readback', lambda e, c: {}):
                    try:
                        result = benchmark_rollout.run(env, job, folder, 0, 77, lambda e: {})
                        error = None
                    except Exception as exc:
                        result, error = None, exc
                files = sorted(p.name for p in (folder/'policy_000').iterdir())
                requests = [call.args[0] for call in server.infer.call_args_list] if websocket else server.requests
                if websocket:
                    for i, request in enumerate(requests):
                        with np.load(folder/'policy_000'/f'input_{i:03d}.npz') as saved:
                            self.assertEqual('state_history' in saved, 'state_history' in request)
                            if 'state_history' in request:
                                np.testing.assert_array_equal(saved['state_history'], request['state_history'])
            return dict(result=result, error=error, requests=requests, files=files, rendered=rendered)
        finally:
            server.close()

    def test_websocket_custom_image_key(self):
        for frames in (1, 5):
            with self.subTest(state_history_frames=frames):
                trial = self.trial(websocket=True, frames=1, wire='custom_rgb', state_history_frames=frames)
                self.assertIsNone(trial['error'])
                request = trial['requests'][0]
                self.assertNotIn('base', request)
                self.assertEqual(int(request['custom_rgb'][0, 0, 0]), value(0))
                self.assertEqual('state_history' in request, frames > 1)

    def test_websocket_image_key_cannot_overwrite_request_fields(self):
        for wire in ('state', 'state_history', 'wrist_left', 'wrist_right', 'prompt'):
            with self.subTest(wire=wire):
                trial = self.trial(websocket=True, frames=1, wire=wire, state_history_frames=5)
                self.assertIsInstance(trial['error'], ValueError)
                self.assertIn('Unknown policy image key', str(trial['error']))
                self.assertFalse(trial['requests'])

    def test_http_rejects_custom_image_key(self):
        trial = self.trial(frames=1, wire='custom_rgb')
        self.assertIsInstance(trial['error'], ValueError)
        self.assertFalse(trial['requests'])

    def test_http_keeps_archived_trial_field_order(self):
        trial = self.trial(frames=1, paper_trial_index=0)
        self.assertIsNone(trial['error'])
        request = trial['requests'][0]
        self.assertEqual(list(request), ['state', 'front', 'paper_trial_index', 'wrist_left', 'wrist_right',
                                         'prompt', 'task', 'paper_variant', 'seed', 'request'])
        self.assertEqual(request['paper_trial_index'].item(), 0)

    def test_state_history_keeps_independent_measurements_at_control_rate(self):
        history = entry.StateHistory(frames=31)
        state = np.zeros(52, np.float32)
        for step in range(41):
            state.fill(step)
            history.record(state)
        np.testing.assert_array_equal(history.request_fields()['state_history'][:, 0], np.arange(10, 41))

    def test_state_history_across_chunks(self):
        # At step 40 the oldest two samples precede the previous policy request.
        steps = [[0] * 5, [0, 0, 6, 13, 20], [12, 19, 26, 33, 40]]
        for websocket, frames, wire in [(False, 6, 'front'), (True, 1, 'base')]:
            with self.subTest(websocket=websocket):
                config = dict(horizon=20, seconds=2, frames=frames, wire=wire, websocket=websocket)
                plain = self.trial(**config)
                enabled = self.trial(**config, state_history_frames=5, state_history_stride=7)
                for trial in (plain, enabled):
                    self.assertIsNone(trial['error'])
                    self.assertEqual(len(trial['requests']), len(steps))
                    self.assertEqual(trial['result']['steps'], 60)
                self.assertEqual(plain['rendered'], enabled['rendered'])
                self.assertEqual(plain['result']['frame_steps'], enabled['result']['frame_steps'])
                fields = {'state', wire, 'wrist_left', 'wrist_right', 'prompt'}
                if not websocket:
                    fields.update({'seed', 'request', 'task', 'paper_variant'})
                for old, new, expected in zip(plain['requests'], enabled['requests'], steps):
                    self.assertEqual(set(old), fields)
                    self.assertEqual(set(new), set(old) | {'state_history'})
                    for key in old:
                        np.testing.assert_array_equal(new[key], old[key])
                    history = new['state_history']
                    self.assertEqual(history.dtype, np.float32)
                    self.assertEqual(history.shape, (5, 52))
                    np.testing.assert_array_equal(history[-1], new['state'])
                    np.testing.assert_array_equal(history, np.array(expected)[:, None] + np.arange(52))

    def test_state_history_starts_fresh_after_reset(self):
        for initial in (100, 200):
            trial = self.trial(websocket=True, frames=1, wire='base', initial=initial,
                               state_history_frames=5, state_history_stride=7)
            self.assertIsNone(trial['error'])
            first = trial['requests'][0]['state_history']
            np.testing.assert_array_equal(first, np.tile(initial + np.arange(52), (5, 1)))

    def test_history_ring(self):
        t = self.trial()
        self.assertIsNone(t['error'])
        self.assertEqual(t['result']['steps'], 110)
        self.assertTrue(t['result']['success'])
        self.assertEqual(t['result']['frame_steps'], [0] + list(range(10, 111, 10)))
        req = t['requests']
        self.assertEqual([int(r['request']) for r in req], [0, 1, 2, 3])
        self.assertEqual([int(r['seed']) for r in req], [77, 78, 79, 80])
        self.assertEqual([float(r['state'][0]) for r in req], [0, 30, 60, 90])
        expect = {0: [0] * 6, 1: [0, 0, 0, 10, 20, 30], 2: [10, 20, 30, 40, 50, 60], 3: [40, 50, 60, 70, 80, 90]}
        for r in req:
            k = int(r['request'])
            for i, role in enumerate(('front', 'wrist_left', 'wrist_right')):
                self.assertEqual(r[role].shape, (6, 4, 5, 3))
                self.assertEqual(r[role].dtype, np.uint8)
                self.assertEqual([int(f[0, 0, 0]) for f in r[role]], [value(s) + i for s in expect[k]], (k, role))
            self.assertEqual(str(r['prompt']), 'Pick the golf ball and place it into the bowl.')
        self.assertFalse([f for f in t['files'] if f.endswith(('.npz', '.npy'))], t['files'])

    def test_single_frame_front_and_base(self):
        for wire in ('front', 'base'):
            t = self.trial(frames=1, stride=0, wire=wire)
            self.assertIsNone(t['error'])
            self.assertEqual(t['result']['frame_steps'], [0, 30, 60, 90, 110])
            for r in t['requests']:
                k = int(r['request'])
                self.assertEqual(r[wire].shape, (4, 5, 3))
                self.assertEqual(int(r[wire][0, 0, 0]), value(30 * k))
                self.assertEqual(int(r['wrist_right'][0, 0, 0]), value(30 * k) + 2)
                self.assertNotIn('front' if wire == 'base' else 'base', r)
            self.assertFalse([f for f in t['files'] if f.endswith(('.npz', '.npy'))])

    def test_retry_after_dropped_connections(self):
        clean, retried = self.trial(frames=1, stride=0), self.trial(frames=1, stride=0, drops=2)
        self.assertIsNone(retried['error'])
        self.assertEqual(clean['result']['steps'], retried['result']['steps'])
        self.assertEqual(len(retried['requests']), 4)

    def test_nonfinite_is_classifiable(self):
        t = self.trial(frames=1, stride=0, nan=True)
        self.assertIsNotNone(t['error'])
        self.assertIn("Model must return finite physical world EEF52 commands", repr(t['error']))

    def test_history_needs_matching_render_stride(self):
        with self.assertRaises(Exception):
            entry.ImageHistory(frames=6, stride=10, horizon=30, render_stride=30)


if __name__ == '__main__':
    unittest.main()
