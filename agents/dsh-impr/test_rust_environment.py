import importlib.util
import subprocess
from pathlib import Path


spec = importlib.util.spec_from_file_location("test_rust_environment_test", Path(__file__).with_name("rust_environment.py"))
environment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(environment)


def test_prepare_rust_environment_falls_back_to_ambient_on_lockfile_v4(tmp_path, monkeypatch):
    ws = tmp_path / "ws" / "checkout"
    ws.mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "Cargo.lock").write_text("# generated\nversion = 4\n", encoding="utf-8")
    monkeypatch.delenv("RUSTBENCH_EVAL_TOOLCHAIN_OVERRIDE", raising=False)
    monkeypatch.setenv("RUSTBENCH_CARGO_CACHE_DIR", str(tmp_path / "cargo_cache"))

    def fake_run(cmd, **kw):
        if cmd[0] == "cargo":
            return subprocess.CompletedProcess(cmd, 0, "cargo 1.99.1 (abcdef 2026-01-01)\n", "")
        return subprocess.CompletedProcess(cmd, 0, "rustc 1.99.1 (abcdef 2026-01-01)\n", "")

    monkeypatch.setattr(environment.subprocess, "run", fake_run)
    env, info = environment.prepare_rust_environment(ws, "1.56.0", repo_path=ws, instance_id="aya-rs__aya-90")
    assert info["source"] == "ambient_lockfile_v4"
    assert info["selected"] is None
    assert not (ws.parent / "rust-toolchain").exists()
