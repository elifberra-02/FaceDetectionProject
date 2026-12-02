"""Fresh-process regression for Windows native imports with piped GUI stdin."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CameraStartupTests(unittest.TestCase):
    def test_native_import_finishes_before_control_pipe_reader_starts(self):
        # Keep stdin open throughout the first cv2/NumPy import. communicate()
        # would close it immediately and hide the original Windows deadlock.
        program = r'''
import sys, threading
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'src'))
import camera_worker

def prepare(settings, status):
    assert not any(thread.name == 'CameraControl' for thread in threading.enumerate()), 'Control reader started before native imports'
    import cv2
    import numpy
    status('Native imports completed')
    return cv2, lambda image: [], lambda image: image

def probe(settings, emit, *, stop, cv2_module, **kwargs):
    import cv2
    import numpy
    assert cv2 is cv2_module
    emit({'event':'native_import_probe','cv2':cv2.__version__,'numpy':numpy.__version__,
          'control_reader_started':any(thread.name == 'CameraControl' for thread in threading.enumerate())})
    if not stop.wait(8):
        raise RuntimeError('The test stop command was not received')

raise SystemExit(camera_worker.main(['--detector','haar'], runtime_factory=prepare, stream_runner=probe))
'''
        environment = os.environ.copy()
        environment['PYTHONUTF8'] = '1'
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
        process = subprocess.Popen([sys.executable, '-u', '-B', '-c', program], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', env=environment, **options)
        lines = queue.Queue()
        def read_output():
            for line in process.stdout:
                lines.put(line.rstrip())
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        records, messages = [], []
        deadline = time.monotonic() + 20
        probe_record = None
        try:
            while time.monotonic() < deadline:
                try:
                    line = lines.get(timeout=0.1)
                except queue.Empty:
                    if process.poll() is not None:
                        break
                    continue
                messages.append(line)
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                records.append(event)
                if event.get('event') == 'native_import_probe':
                    probe_record = event
                    break
            self.assertIsNotNone(probe_record, 'Native import stalled or failed: ' + '\n'.join(messages))
            self.assertTrue(probe_record['control_reader_started'])
            self.assertTrue(probe_record['cv2'])
            self.assertTrue(probe_record['numpy'])
            self.assertFalse(any(event.get('event') == 'error' for event in records), records)
            process.stdin.write('{"command":"stop"}\n')
            process.stdin.flush()
            self.assertEqual(process.wait(timeout=5), 0, '\n'.join(messages))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            process.stdin.close()
            reader.join(timeout=2)
            process.stdout.close()


if __name__ == '__main__':
    unittest.main()
