from __future__ import annotations

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moss_tts_nano import cli  # noqa: E402


class TestServeCpuThreadsCLI(unittest.TestCase):
    def test_serve_accepts_both_hyphen_and_underscore_cpu_threads(self) -> None:
        parser = cli._build_parser()
        args_hyphen = parser.parse_args(["serve", "--cpu-threads", "4"])
        args_underscore = parser.parse_args(["serve", "--cpu_threads", "4"])
        self.assertEqual(args_hyphen.cpu_threads, 4)
        self.assertEqual(args_underscore.cpu_threads, 4)

    def test_serve_pytorch_forwards_cpu_threads_when_specified(self) -> None:
        parser = cli._build_parser()
        args = parser.parse_args(["serve", "--cpu_threads", "4"])
        captured: list[list[str]] = []
        fake_app = types.ModuleType("app")
        fake_app.main = lambda argv: captured.append(list(argv))
        with mock.patch.dict(sys.modules, {"app": fake_app}):
            cli._run_serve_pytorch(args)
        self.assertEqual(len(captured), 1)
        argv = captured[0]
        idx = argv.index("--cpu-threads")
        self.assertEqual(argv[idx + 1], "4")

    def test_serve_pytorch_omits_cpu_threads_when_unspecified(self) -> None:
        parser = cli._build_parser()
        args = parser.parse_args(["serve"])
        captured: list[list[str]] = []
        fake_app = types.ModuleType("app")
        fake_app.main = lambda argv: captured.append(list(argv))
        with mock.patch.dict(sys.modules, {"app": fake_app}):
            cli._run_serve_pytorch(args)
        self.assertEqual(len(captured), 1)
        self.assertNotIn("--cpu-threads", captured[0])

    def test_serve_onnx_defaults_cpu_threads_to_4_and_forwards_override(self) -> None:
        parser = cli._build_parser()
        for cli_args, expected in (
            (["serve", "--backend", "onnx"], "4"),
            (["serve", "--backend", "onnx", "--cpu_threads", "2"], "2"),
        ):
            args = parser.parse_args(cli_args)
            captured: list[list[str]] = []
            fake_app_onnx = types.ModuleType("app_onnx")
            fake_app_onnx.main = lambda argv: captured.append(list(argv))
            with mock.patch.dict(sys.modules, {"app_onnx": fake_app_onnx}):
                cli._run_serve_onnx(args)
            self.assertEqual(len(captured), 1)
            argv = captured[0]
            idx = argv.index("--cpu-threads")
            self.assertEqual(argv[idx + 1], expected)


class TestRuntimeManagerDefaultCpuThreads(unittest.TestCase):
    def _load_class(self, filename: str, class_name: str, extra_globals: dict) -> type:
        source = (REPO_ROOT / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                mod = ast.Module(body=[node], type_ignores=[])
                ast.fix_missing_locations(mod)
                ns = dict(extra_globals)
                exec(compile(mod, filename, "exec"), ns)
                return ns[class_name]
        raise AssertionError(f"{class_name} not found in {filename}")

    def test_onnx_runtime_manager_defaults_to_runtime_thread_count(self) -> None:
        import os
        import threading
        from contextlib import contextmanager
        from typing import Any, Iterator

        cls = self._load_class(
            "app_onnx.py",
            "OnnxRequestRuntimeManager",
            {
                "os": os,
                "threading": threading,
                "contextmanager": contextmanager,
                "Path": Path,
                "Iterator": Iterator,
                "Any": Any,
                "OnnxNanoTTSServiceAdapter": Any,
                "WeTextProcessingManager": Any,
                "Callable": Any,
                "T": Any,
            },
        )
        fake_runtime = types.SimpleNamespace(thread_count=4, execution_provider="cpu")
        manager = cls(fake_runtime)
        self.assertEqual(manager.default_cpu_threads, 4)
        self.assertEqual(manager._resolve_cpu_threads(0), 4)
        self.assertEqual(manager._resolve_cpu_threads(None), 4)
        self.assertEqual(manager._resolve_cpu_threads(2), 2)

    def test_pytorch_runtime_manager_respects_default_cpu_threads(self) -> None:
        import os
        import threading
        from typing import Any, Iterator

        cls = self._load_class(
            "app.py",
            "RequestRuntimeManager",
            {
                "os": os,
                "threading": threading,
                "Iterator": Iterator,
                "Any": Any,
                "NanoTTSService": Any,
                "Callable": Any,
                "T": Any,
            },
        )
        fake_runtime = types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))
        manager = cls(fake_runtime, default_cpu_threads=4)
        self.assertEqual(manager.default_cpu_threads, 4)
        self.assertEqual(manager._resolve_cpu_threads(0), 4)
        self.assertEqual(manager._resolve_cpu_threads(None), 4)
        self.assertEqual(manager._resolve_cpu_threads(2), 2)


if __name__ == "__main__":
    unittest.main()
