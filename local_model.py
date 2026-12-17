"""Install and run the pinned llama.cpp server and GGUF model."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


LOCAL = Path(__file__).resolve().parent / ".local"
MODEL = "Qwen3-Coder-Next-heretic.Q3_K_L"
MODEL_FILE = f"{MODEL}.gguf"
MODEL_URL = (
    "https://huggingface.co/mradermacher/Qwen3-Coder-Next-heretic-GGUF/"
    f"resolve/ff28a2b079349fda88de02df259093de9a27205b/{MODEL_FILE}"
)
LLAMA_RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13405/"
RUNTIME_DIR = LOCAL / "llama-b13405"
RUNTIME_ASSETS = (
    (
        "llama-b13405-bin-ubuntu-cuda-12.8-x64.tar.gz",
        242970820,
        "8517cf7e8db780592412ff9829dba1af34dd40d606ea4050238332c59f7dae1e",
    ),
    (
        "cudart-llama-b13405-bin-ubuntu-cuda-12.8-x64.tar.gz",
        594379714,
        "352d3c5be3c2aa92099435d7fe86cc41918102eecab6dce15760669a7237ce17",
    ),
)
CONTEXT_SIZE = 16_384
GPU_MEMORY_MARGIN_MIB = 2_048


class ModelError(Exception):
    """A download, startup, or inference failed."""


def download(filename, url, size, expected_hash):
    destination = LOCAL / filename
    if destination.is_file() and destination.stat().st_size == size:
        return destination

    partial = LOCAL / f"{filename}.part"
    downloaded = partial.stat().st_size if partial.exists() else 0
    if downloaded > size:
        partial.unlink()
        downloaded = 0
    if downloaded < size:
        remaining = size - downloaded
        if shutil.disk_usage(LOCAL).free < remaining:
            raise ModelError(f"Free at least {remaining / 1e9:.2f} GB to download {filename}.")
        print(f"Downloading {filename} ({size / 1e9:.2f} GB)…", flush=True)
        try:
            subprocess.run(
                [
                    "curl", "--fail", "--location", "--retry", "3",
                    "--connect-timeout", "20", "--continue-at", "-",
                    "--progress-bar", "--output", str(partial), url,
                ],
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise ModelError(f"Download interrupted for {filename}. Relaunch to resume.") from error

    print(f"Verifying {filename}…", flush=True)
    with partial.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != expected_hash:
        partial.unlink()
        raise ModelError(f"Checksum mismatch for {filename}. Relaunch to download it again.")
    partial.replace(destination)
    return destination


def install_runtime():
    if not RUNTIME_DIR.is_dir():
        with tempfile.TemporaryDirectory(dir=LOCAL) as temporary:
            extracted = Path(temporary) / "runtime"
            extracted.mkdir()
            for name, size, digest in RUNTIME_ASSETS:
                archive_path = download(name, LLAMA_RELEASE + name, size, digest)
                with tarfile.open(archive_path, "r:gz") as archive:
                    archive.extractall(extracted, filter="data")
                archive_path.unlink()
            if not any(extracted.rglob("llama-server")):
                raise ModelError("The llama.cpp archive did not contain llama-server.")
            extracted.rename(RUNTIME_DIR)
    executable = next(RUNTIME_DIR.rglob("llama-server"), None)
    if executable is None:
        raise ModelError(f"llama-server is missing from {RUNTIME_DIR}.")
    return executable


def install_model():
    return download(
        MODEL_FILE, MODEL_URL, 41313812384,
        "4d61e181edbfc6cb36b1c41635fd2cf33df3a5ae8ab9eb54d62427d50831cbed",
    )


class ModelClient:
    def __init__(self, base_url):
        self.base_url = base_url
        self.opener = build_opener(ProxyHandler({}))

    def open(self, path, payload=None, timeout=180):
        if payload is None:
            return self.opener.open(self.base_url + path, timeout=timeout)
        request = Request(
            self.base_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return self.opener.open(request, timeout=timeout)


@contextmanager
def serve(executable, model_file):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    client = ModelClient(f"http://127.0.0.1:{port}")
    env = os.environ.copy()
    library_paths = sorted({str(path.parent) for path in RUNTIME_DIR.rglob("*.so*")})
    if env.get("LD_LIBRARY_PATH"):
        library_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths)

    print(f"Loading {MODEL} on the GPU…", flush=True)
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [
                str(executable), "--model", str(model_file), "--alias", MODEL,
                "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
                "--ctx-size", str(CONTEXT_SIZE), "--n-gpu-layers", "auto",
                "--fit", "on", "--fit-target", str(GPU_MEMORY_MARGIN_MIB),
                "--flash-attn", "on", "--jinja", "--reasoning", "off",
                "--no-ui", "--cors-origins", "localhost",
            ],
            env=env, stdout=log, stderr=log, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with client.open("/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.25)
            else:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 4000))
                diagnostics = log.read().decode("utf-8", errors="replace").strip()
                raise ModelError(f"The model server did not start.\n{diagnostics}")
            yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
