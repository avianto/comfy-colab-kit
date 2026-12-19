import importlib.util
import json
import shlex
import struct
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
colab_setup = ROOT / "packages/colab/setup.py" if (ROOT / "packages/colab/setup.py").is_file() else ROOT / "colab/setup.py"
spec = importlib.util.spec_from_file_location("kit_setup", colab_setup)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)

GRAPH = {"nodes": [{"id": 12, "type": "LoraLoaderModelOnly", "widgets_values": ["a.safetensors", 1.0]},
                   {"id": 9, "type": "SaveImage", "widgets_values": ["x"]}], "extra": {"ds": {}}}
WF = {"id": "w", "format": "json", "app_inputs": [[3, "text"]], "app_outputs": [9],
      "overrides": [{"node": 12, "widget_index": 0, "value": "b.safetensors"}]}


def test_prepare_workflow_sets_app_mode_and_override():
    g = setup.prepare_workflow(WF, json.dumps(GRAPH).encode(), "app")
    assert g["extra"]["linearMode"] is True
    assert g["extra"]["linearData"] == {"inputs": [[3, "text"]], "outputs": [9]}
    assert g["nodes"][0]["widgets_values"][0] == "b.safetensors"
    assert g["extra"]["ds"] == {}
    g = setup.prepare_workflow(WF, json.dumps(GRAPH).encode(), "graph")
    assert g["extra"]["linearMode"] is False


def test_override_on_missing_node_fails_loudly():
    wf = {**WF, "overrides": [{"node": 99, "widget_index": 0, "value": "x"}]}
    with pytest.raises(RuntimeError, match="upstream workflow changed"):
        setup.prepare_workflow(wf, json.dumps(GRAPH).encode(), "app")


def test_prepare_workflow_preserves_node_cleanliness():
    wf = {
        "id": "w",
        "format": "json",
        "app_inputs": [
            [3, "text"],
            [4, "text", "自定义负向词 (Custom Negative)"]
        ],
        "app_outputs": [9]
    }
    graph = {
        "nodes": [
            {"id": 3, "type": "CLIPTextEncode", "title": "Prompt", "widgets_values": ["prompt"], "inputs": []},
            {"id": 4, "type": "CLIPTextEncode", "title": "Negative", "widgets_values": ["neg"], "inputs": []},
            {"id": 9, "type": "SaveImage", "widgets_values": ["x"]}
        ],
        "extra": {}
    }
    g = setup.prepare_workflow(wf, json.dumps(graph).encode(), "app")
    node3 = g["nodes"][0]
    node4 = g["nodes"][1]

    # Invariant: node["widgets"] MUST NOT be created in serialization JSON
    assert "widgets" not in node3, "Must never serialize 'widgets' key on nodes (clobbers live LiteGraph widgets)"
    assert "widgets" not in node4, "Must never serialize 'widgets' key on nodes"

    # Canonical backing input slots in node["inputs"] for widget labels
    assert len(node3.get("inputs", [])) == 1
    slot3 = node3["inputs"][0]
    assert slot3.get("widget", {}).get("name") == "text"
    assert slot3.get("label") == "正向提示词 (Positive Prompt)"
    assert slot3.get("link") is None

    assert len(node4.get("inputs", [])) == 1
    slot4 = node4["inputs"][0]
    assert slot4.get("widget", {}).get("name") == "text"
    assert slot4.get("label") == "自定义负向词 (Custom Negative)"
    assert slot4.get("link") is None

    # extra.linearData.inputs must stay clean 2-tuples [nid, wname]
    assert g["extra"]["linearData"]["inputs"] == [[3, "text"], [4, "text"]]


def _png_with(text_chunks):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    body = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    for k, v in text_chunks:
        body += chunk(b"tEXt", k.encode() + b"\0" + v.encode())
    return b"\x89PNG\r\n\x1a\n" + body + chunk(b"IEND", b"")


def test_png_embedded_workflow():
    png = _png_with([("prompt", "{}"), ("workflow", json.dumps(GRAPH))])
    assert setup.png_workflow(png)["nodes"][1]["id"] == 9
    with pytest.raises(RuntimeError):
        setup.png_workflow(_png_with([("prompt", "{}")]))


def test_comfy_cmd_uses_profile_args(monkeypatch):
    monkeypatch.setattr(setup, "PLAN", {"comfyui": {"args": ["--fast"], "extra_model_paths": None}})
    cmd = setup.comfy_cmd()
    assert cmd[:2] == ["python", "main.py"] and cmd[-1] == "--fast"
    assert cmd.count("--listen") == 1


def test_setup_model_store_plan_overrides_env(monkeypatch):
    monkeypatch.setenv("KIT_MODEL_STORE", "ram")
    assert setup.setup_model_store({"model_store": "disk", "models": [{"size_gb": 1.0}]}) is None


def test_smoke_prompt_unwraps_request_body():
    import importlib.util, pathlib
    p = pathlib.Path(__file__).parent.parent / "packages/colab/setup.py"
    if not p.is_file():
        p = pathlib.Path(__file__).parent.parent / "colab/setup.py"
    spec = importlib.util.spec_from_file_location("kit_setup", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    g = {"1": {"class_type": "X", "inputs": {}}}
    assert m.smoke_prompt({"prompt": g, "presets": []}) == g
    assert m.smoke_prompt(g) == g


def test_fetch_only_repins_pip_packages_after_custom_nodes(monkeypatch):
    calls = []
    monkeypatch.setattr(setup, "PLAN", {"workflows": [{"id": "wf"}], "models": []})
    monkeypatch.setattr(setup, "setup_model_store", lambda plan: None)
    monkeypatch.setattr(setup, "install_custom_nodes", lambda: calls.append("nodes"))
    monkeypatch.setattr(setup, "install_pip_packages", lambda: calls.append("pins"))
    monkeypatch.setattr(setup, "install_workflows", lambda update_default: None)
    setup.fetch_only()
    assert calls == ["nodes", "pins"]


def test_install_pip_packages_runs_uv_and_skips_when_empty(monkeypatch):
    cmds = []
    monkeypatch.setattr(setup, "sh", lambda cmd, check=True, quiet=False, env=None: cmds.append(cmd))
    monkeypatch.setattr(setup, "PLAN", {"comfyui": {"pip_packages": []}, "pip_installer": "uv"})
    setup.install_pip_packages()
    assert cmds == []

    monkeypatch.setattr(setup, "PLAN", {
        "comfyui": {"pip_packages": ["transformers==4.57.6", "huggingface-hub==0.36.2"]},
        "pip_installer": "uv",
    })
    setup.install_pip_packages()
    assert cmds == ["uv pip install --system -q transformers==4.57.6 huggingface-hub==0.36.2 || pip install -q transformers==4.57.6 huggingface-hub==0.36.2"]



def test_remap_models_rewrites_nodes_subgraphs_and_api_inputs():
    al = {"moss_image_sft_int8_convrot.safetensors": "moss_image_sft_bf16.safetensors"}
    g = {"nodes": [{"id": 1, "widgets_values": ["moss_image_sft_int8_convrot.safetensors", "default"]}],
         "definitions": {"subgraphs": [{"nodes": [{"id": 2, "widgets_values": ["moss_image_sft_int8_convrot.safetensors"]}]}]}}
    assert setup.remap_models(g, al) == 2
    assert g["nodes"][0]["widgets_values"][0] == "moss_image_sft_bf16.safetensors"
    api = {"3": {"class_type": "UNETLoader", "inputs": {"unet_name": "moss_image_sft_int8_convrot.safetensors"}}}
    setup.remap_models(api, al)
    assert api["3"]["inputs"]["unet_name"] == "moss_image_sft_bf16.safetensors"


def _fake_models(tmp_path, monkeypatch, script):
    monkeypatch.setattr(setup, "COMFY", str(tmp_path / "ComfyUI"))
    monkeypatch.setattr(setup, "HF_DL_SCRIPT", script)
    monkeypatch.setattr(setup, "HF_TMP", str(tmp_path / "hf"))
    return [{"id": "a", "dest": "x/a.bin", "url": "https://huggingface.co/o/r/resolve/main/a.bin",
             "size_gb": 0.000001, "core": True}]


import pathlib  # noqa: E402


def test_stalled_file_is_restarted(tmp_path, monkeypatch):
    # first attempt writes nothing and hangs; the second attempt (marker present) succeeds
    script = r"""
import os, sys, time
d = sys.argv[4]; os.makedirs(d, exist_ok=True)
marker = d + '.tried'
if not os.path.exists(marker):
    open(marker, 'w').close(); time.sleep(60)
p = os.path.join(d, 'a.bin'); open(p, 'wb').write(b'x' * 1000); print(p)
"""
    models = _fake_models(tmp_path, monkeypatch, script)
    dl = setup.Downloads(models, 2, busy=lambda: False, stall_s=4)
    dl.start()
    dl.wait(["a"])
    assert dl.restarts == 1 and dl.files_done == 1
    assert (tmp_path / "ComfyUI/models/x/a.bin").exists()
    p = dl.progress(0)
    assert p["bytes_total"] == 1000 and p["core_done"] is True


def test_non_hf_download_sends_user_agent(tmp_path, monkeypatch):
    import io
    import urllib.request

    monkeypatch.setattr(setup, "COMFY", str(tmp_path / "ComfyUI"))
    monkeypatch.setattr(setup, "STORE_ROOT", None)
    monkeypatch.setattr(setup.shutil, "which", lambda _cmd: None)

    seen_reqs = []

    class _BytesCtx(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()
            return False

    def _fake_urlopen(req, timeout=60):
        seen_reqs.append(req)
        return _BytesCtx(b"lora-bytes")

    monkeypatch.setattr(setup.urllib.request, "urlopen", _fake_urlopen)

    m1 = {"id": "civit", "dest": "loras/test.safetensors",
          "url": "https://civitai.com/api/download/models/2615554", "size_gb": 0.000001, "core": True}
    dl = setup.Downloads([m1], 1, busy=lambda: False)
    dl._one(m1)

    assert len(seen_reqs) == 1
    assert isinstance(seen_reqs[0], urllib.request.Request)
    assert seen_reqs[0].get_header("User-agent") == "comfy-colab-kit"
    assert (tmp_path / "ComfyUI/models/loras/test.safetensors").read_bytes() == b"lora-bytes"

    cmds = []
    monkeypatch.setattr(setup.shutil, "which", lambda cmd: "/usr/bin/aria2c" if cmd == "aria2c" else None)
    monkeypatch.setattr(setup, "sh", lambda cmd, check=True, quiet=False, env=None: (cmds.append(cmd), 0)[1])

    m2 = {"id": "civit2", "dest": "loras/test2.safetensors",
          "url": "https://civitai.com/api/download/models/2615554", "size_gb": 0.000001, "core": True}
    dl2 = setup.Downloads([m2], 1, busy=lambda: False)
    dl2._one(m2)

    assert len(cmds) == 1
    assert "--user-agent='comfy-colab-kit'" in cmds[0]

    hostile_url = "https://example.com/a';touch /tmp/pwned;'.safetensors"
    m3 = {"id": "hostile", "dest": "loras/test3.safetensors", "url": hostile_url, "size_gb": 0.000001, "core": True}
    setup.Downloads([m3], 1, busy=lambda: False)._one(m3)
    assert shlex.split(cmds[1])[-1] == hostile_url


def test_civitai_download_sends_token_without_aria2c(tmp_path, monkeypatch):
    import io

    monkeypatch.setattr(setup, "COMFY", str(tmp_path / "ComfyUI"))
    monkeypatch.setattr(setup, "STORE_ROOT", None)
    monkeypatch.setenv("CIVITAI_TOKEN", "civitai-secret")
    monkeypatch.setattr(setup.shutil, "which", lambda cmd: "/usr/bin/aria2c")
    monkeypatch.setattr(setup, "sh", lambda *a, **k: pytest.fail("aria2c must not get the Civitai token"))

    seen = {}

    class _Opener:
        def open(self, req, timeout=60):
            seen["req"] = req
            return io.BytesIO(b"lora-bytes")

    def _build_opener(*handlers):
        seen["handlers"] = handlers
        return _Opener()

    monkeypatch.setattr(setup.urllib.request, "build_opener", _build_opener)

    m = {"id": "civit", "dest": "loras/red.safetensors",
         "url": "https://civitai.red/api/download/models/2615554", "size_gb": 0.000001, "core": True}
    setup.Downloads([m], 1, busy=lambda: False)._one(m)

    assert seen["req"].get_header("Authorization") == "Bearer civitai-secret"
    assert seen["handlers"] == (setup.CivitaiRedirect,)
    assert (tmp_path / "ComfyUI/models/loras/red.safetensors").read_bytes() == b"lora-bytes"


def test_civitai_redirect_drops_token_off_civitai():
    import urllib.request

    handler = setup.CivitaiRedirect()
    req = urllib.request.Request("https://civitai.com/api/download/models/1",
                                 headers={"Authorization": "Bearer t", "User-Agent": "comfy-colab-kit"})
    hop = handler.redirect_request(req, None, 307, "", {}, "https://civitai.red/api/download/models/1")
    assert hop.get_header("Authorization") == "Bearer t"
    storage = handler.redirect_request(req, None, 307, "", {}, "https://b2.civitai.com/file?sig=x")
    assert storage.get_header("Authorization") is None
    assert storage.get_header("User-agent") == "comfy-colab-kit"


FAILING_DOWNLOAD = r"""
import os, sys
d = sys.argv[4]; os.makedirs(d, exist_ok=True)
tries = d + '.tries'
open(tries, 'a').write('x')
if os.path.getsize(tries) < {succeed_on}:
    print('  File "urllib/request.py", line 521, in open'); print({error!r}); sys.exit(1)
p = os.path.join(d, 'a.bin'); open(p, 'wb').write(b'x' * 1000); print(p)
"""


def _skip_waits(monkeypatch):
    real_sleep = setup.time.sleep
    monkeypatch.setattr(setup.time, "sleep", lambda seconds: real_sleep(min(seconds, 0.05)))


def test_missing_file_fails_without_retry(tmp_path, monkeypatch):
    # traceback line numbers such as 521 must not make a 404 look like a server error
    script = FAILING_DOWNLOAD.format(succeed_on=99, error="urllib.error.HTTPError: HTTP Error 404: Not Found")
    dl = setup.Downloads(_fake_models(tmp_path, monkeypatch, script), 2, busy=lambda: False)
    _skip_waits(monkeypatch)
    dl.start()
    with pytest.raises(RuntimeError, match="404"):
        dl.wait(["a"])
    assert [p.stat().st_size for p in tmp_path.rglob("*.tries")] == [1]


@pytest.mark.parametrize("error", ["urllib.error.HTTPError: HTTP Error 503: Service Unavailable",
                                   "http.client.RemoteDisconnected: Remote end closed connection without response"])
def test_transient_error_is_retried(tmp_path, monkeypatch, error):
    script = FAILING_DOWNLOAD.format(succeed_on=2, error=error)
    dl = setup.Downloads(_fake_models(tmp_path, monkeypatch, script), 2, busy=lambda: False)
    _skip_waits(monkeypatch)
    dl.start()
    dl.wait(["a"])
    assert dl.files_done == 1


def test_prepare_controlnet_workflow_attaches_ref_image():
    import yaml

    profile_dir = ROOT / "profiles/examples/minimax-h3-video"
    profile_data = yaml.safe_load((profile_dir / "profile.yaml").read_text())
    wf_cfg = next(w for w in profile_data["workflows"] if w["id"] == "h3-controlnet")
    wf = {
        "id": wf_cfg["id"],
        "format": "json",
        "overrides": list(wf_cfg.get("overrides") or []),
        "app_inputs": [list(x) for x in wf_cfg["app"]["inputs"]],
        "app_outputs": list(wf_cfg["app"]["outputs"]),
    }
    orig_app_inputs = [list(x) for x in wf["app_inputs"]]
    raw = (profile_dir / wf_cfg["file"]).read_bytes()

    g = setup.prepare_workflow(wf, raw, "app")

    # Caller's wf dict/app_inputs must not be mutated in-place
    assert wf["app_inputs"] == orig_app_inputs

    nodes_by_id = {n["id"]: n for n in g["nodes"]}
    ref_node = nodes_by_id[136]
    assert ref_node["type"] == "MiniMaxH3ReferenceToVideo"
    ref_slot_idx, ref_slot = next(
        (i, s) for i, s in enumerate(ref_node["inputs"]) if s.get("name") == "ref_images.ref_image_0"
    )
    new_lid = ref_slot["link"]
    assert isinstance(new_lid, int) and new_lid == g["last_link_id"]

    link_entry = next(l for l in g["links"] if l and l[0] == new_lid)
    new_nid = link_entry[1]
    assert link_entry == [new_lid, new_nid, 0, 136, ref_slot_idx, "IMAGE"]
    assert new_nid == g["last_node_id"]

    # Node IDs and link IDs are unique and bounded by last_node_id / last_link_id
    node_ids = [n["id"] for n in g["nodes"]]
    link_ids = [l[0] for l in g["links"] if l]
    assert len(node_ids) == len(set(node_ids))
    assert len(link_ids) == len(set(link_ids))
    assert max(int(nid) for nid in node_ids) <= g["last_node_id"]
    assert max(int(lid) for lid in link_ids) <= g["last_link_id"]

    load_node = nodes_by_id[new_nid]
    assert load_node["type"] == "LoadImage"
    assert load_node["title"] == "参考角色图 (Reference Character)"
    assert load_node["widgets_values"] == ["example.png", "image"]
    assert load_node["outputs"][0]["links"] == [new_lid]
    assert any(
        s.get("widget", {}).get("name") == "image" and s.get("label") == "参考角色图 (Reference Character)"
        for s in load_node.get("inputs", [])
    )

    linear_inputs = g["extra"]["linearData"]["inputs"]
    assert [new_nid, "image"] in linear_inputs
    assert linear_inputs[0] == [new_nid, "image"]
    assert linear_inputs[1] == [174, "file"]

    # ZERO nodes (top-level or subgraph) may contain a "widgets" key
    all_nodes = list(g.get("nodes", []))
    for sg in (g.get("definitions") or {}).get("subgraphs") or []:
        all_nodes.extend(sg.get("nodes", []))
    assert all("widgets" not in n for n in all_nodes)


def test_dl_script_partial_chunk_retry_preserves_exact_bytes_and_sha256(tmp_path, monkeypatch, capsys):
    import hashlib
    import random
    import sys
    import time
    import urllib.request

    # 36 MiB payload with 16 MiB chunks -> 3 chunks (16 MiB, 16 MiB, 4 MiB)
    # Chunk 0: attempt 1 flushes 8 MiB then raises mid-buffer (tests 8 MiB pwrite on retry + trailing pwrite on retry)
    # Chunk 1: attempt 1 closes early after 9 MiB (tests EOF resume via trailing pwrite then retry pwrite)
    # Chunk 2: clean single-shot transfer
    chunk_bytes = 16 * 1024 * 1024
    payload = random.Random(42).randbytes(36 * 1024 * 1024 + 777)
    expect_sha = hashlib.sha256(payload).hexdigest()
    seen_chunks = {}

    class _FakeResp:
        def __init__(self, data, start, end, total, cut_at=None, fail_after=None):
            self._data = data
            self._pos = 0
            self._cut_at = cut_at
            self._fail_after = fail_after
            self.status = 206
            self.headers = {"Content-Range": f"bytes {start}-{end}/{total}", "ETag": '"test"'}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            if self._fail_after is not None and self._pos >= self._fail_after:
                raise ConnectionResetError("simulated mid-chunk reset")
            limit = len(self._data) if self._cut_at is None else min(len(self._data), self._cut_at)
            if self._pos >= limit:
                return b""
            step = limit - self._pos if n < 0 else min(n, limit - self._pos)
            out = self._data[self._pos:self._pos + step]
            self._pos += step
            return out

    class _FakeOpener:
        def open(self, req, timeout=60):
            rng = req.get_header("Range")
            assert rng and rng.startswith("bytes=")
            start, end = (int(x) for x in rng.split("=", 1)[1].split("-", 1))
            if start == 0 and end == 0:
                return _FakeResp(payload[:1], 0, 0, len(payload))
            chunk_idx = start // chunk_bytes
            seen_chunks[chunk_idx] = seen_chunks.get(chunk_idx, 0) + 1
            attempt = seen_chunks[chunk_idx]
            data = payload[start:end + 1]
            if chunk_idx == 0 and attempt == 1:
                # 8 MiB flushed + 2 MiB uncommitted in buf -> ConnectionResetError
                return _FakeResp(data, start, end, len(payload), fail_after=10 * 1024 * 1024)
            if chunk_idx == 1 and attempt == 1:
                # 8 MiB flushed + 1 MiB flushed on premature EOF -> resume from start + 9 MiB
                return _FakeResp(data, start, end, len(payload), cut_at=9 * 1024 * 1024)
            return _FakeResp(data, start, end, len(payload))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setenv("KIT_DL_CHUNK_MB", "16")
    monkeypatch.setenv("KIT_DL_CONNS", "3")
    monkeypatch.setenv("KIT_VERIFY_SHA", "1")
    monkeypatch.setattr(sys, "argv", ["dl", "o/r", "weights.safetensors", "main", str(tmp_path), expect_sha])

    ns = {}
    exec(compile(setup.DL_SCRIPT, "DL_SCRIPT", "exec"), ns)

    out_path = tmp_path / "weights.safetensors"
    captured = capsys.readouterr().out
    assert "range download failed" not in captured
    assert seen_chunks[0] == 2 and seen_chunks[1] == 2 and seen_chunks[2] == 1
    assert out_path.read_bytes() == payload
    assert hashlib.sha256(out_path.read_bytes()).hexdigest() == expect_sha

    # Verify incomplete chunk across all retries fails loudly rather than writing a zero-padded file
    class _TruncatedOpener:
        def open(self, req, timeout=60):
            rng = req.get_header("Range")
            start, end = (int(x) for x in rng.split("=", 1)[1].split("-", 1))
            return _FakeResp(payload[start:start + 1024], start, end, len(payload), cut_at=1024)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **kw: _TruncatedOpener())
    with pytest.raises(RuntimeError, match="incomplete"):
        ns["fetch_range"]("https://huggingface.co/o/r/resolve/main/trunc.bin", 1024 * 1024, str(tmp_path / "trunc.bin"))


def test_prepare_continuation_workflow_attaches_color_transfer(monkeypatch):
    from gate.config import Settings
    from gate.plan import build_plan
    from gate.profiles import load_profile

    profile = load_profile(ROOT / "profiles/examples/minimax-h3-video")
    plan = build_plan(profile, Settings.from_env({"AUTH_DISABLED": "true"}), ["h3-extend"], actual_accelerator="A100")
    monkeypatch.setattr(setup, "PLAN", plan)
    wf = next(w for w in plan["workflows"] if w["id"] == "h3-extend")

    g = setup.prepare_workflow(wf, wf["inline"].encode(), "app")

    sg = g["definitions"]["subgraphs"][0]
    nodes_by_id = {n["id"]: n for n in sg["nodes"]}
    ct_nodes = [n for n in sg["nodes"] if n.get("type") == "ColorTransfer"]
    assert len(ct_nodes) == 1
    ct = ct_nodes[0]
    assert ct["widgets_values"] == ["reinhard_lab", "uniform", 0.85]
    assert ct["id"] == sg["state"]["lastNodeId"]

    links_by_id = {l["id"]: l for l in sg["links"]}
    target_link = links_by_id[ct["inputs"][0]["link"]]
    ref_link = links_by_id[ct["inputs"][1]["link"]]
    out_link = links_by_id[ct["outputs"][0]["links"][0]]
    assert nodes_by_id[target_link["origin_id"]]["type"] == "VAEDecode"
    assert ref_link["origin_id"] == -10 and ref_link["origin_slot"] == 0
    assert ref_link["id"] in sg["inputs"][0]["linkIds"]
    assert nodes_by_id[out_link["target_id"]]["type"] == "CreateVideo"
    assert nodes_by_id[out_link["target_id"]]["inputs"][0]["link"] == out_link["id"]

    node_ids = [n["id"] for n in sg["nodes"]]
    link_ids = [l["id"] for l in sg["links"]]
    assert len(node_ids) == len(set(node_ids)) and max(node_ids) <= sg["state"]["lastNodeId"]
    assert len(link_ids) == len(set(link_ids)) and max(link_ids) <= sg["state"]["lastLinkId"]

    all_nodes = list(g.get("nodes", []))
    for s in (g.get("definitions") or {}).get("subgraphs") or []:
        all_nodes.extend(s.get("nodes", []))
    assert all("widgets" not in n for n in all_nodes)


def test_prepare_extender_latent_workflow(monkeypatch):
    from gate.config import Settings
    from gate.plan import build_plan
    from gate.profiles import load_profile

    profile = load_profile(ROOT / "profiles/examples/minimax-h3-video")
    plan = build_plan(profile, Settings.from_env({"AUTH_DISABLED": "true"}), ["h3-extender-latent"], actual_accelerator="A100")
    monkeypatch.setattr(setup, "PLAN", plan)
    wf = next(w for w in plan["workflows"] if w["id"] == "h3-extender-latent")

    g = setup.prepare_workflow(wf, wf["inline"].encode(), "app")
    by_id = {n["id"]: n for n in g["nodes"]}

    assert by_id[1]["widgets_values"][4] == 8
    assert by_id[30]["widgets_values"][1] == 0.8
    assert by_id[4]["widgets_values"][0] == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    assert by_id[5]["widgets_values"][0] == "minimax_h3_video_vae_fp16.safetensors"
    assert by_id[3]["widgets_values"][0] == "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors"
    assert by_id[13]["mode"] == 4
    assert all("widgets" not in n for n in g["nodes"])


def test_prepare_workflow_syncs_mxslider_property_value():
    graph = {
        "nodes": [
            {
                "id": 791,
                "type": "mxSlider",
                "properties": {"value": 1024, "min": 480, "max": 2400},
                "widgets_values": [1024, 1024, 0],
            }
        ],
        "extra": {},
    }
    wf = {
        "id": "w",
        "format": "json",
        "overrides": [
            {"node": 791, "widget_index": 0, "value": 576},
            {"node": 791, "widget_index": 1, "value": 576},
        ],
        "app_inputs": [],
        "app_outputs": [],
    }
    g = setup.prepare_workflow(wf, json.dumps(graph).encode(), "app")
    node = g["nodes"][0]
    assert node["widgets_values"] == [576, 576, 0]
    assert node["properties"]["value"] == 576


def test_prepare_workflow_bypasses_declared_nodes():
    wf = {**WF, "overrides": [], "bypass_nodes": [12]}
    g = setup.prepare_workflow(wf, json.dumps(GRAPH).encode(), "app")
    assert g["nodes"][0]["mode"] == 4
    with pytest.raises(RuntimeError, match="bypass_nodes target"):
        setup.prepare_workflow({**wf, "bypass_nodes": [999]}, json.dumps(GRAPH).encode(), "app")


def test_install_custom_nodes_runs_install_py_only_when_opted_in(monkeypatch, tmp_path):
    cmds = []

    def fake_sh(cmd, check=True, quiet=False, env=None):
        cmds.append(cmd)
        if cmd.startswith("git clone"):
            dst = Path(cmd.split()[4])
            dst.mkdir(parents=True)
            (dst / "install.py").write_text("")

    monkeypatch.setattr(setup, "COMFY", str(tmp_path))
    monkeypatch.setattr(setup, "sh", fake_sh)
    monkeypatch.setattr(setup, "PLAN", {"custom_nodes": [
        {"id": "opted-in", "url": "https://github.com/a/opted-in", "install_script": True},
        {"id": "plain", "url": "https://github.com/a/plain"},
    ]})
    setup.install_custom_nodes()
    assert [c for c in cmds if "install.py" in c] == [f"cd {tmp_path}/custom_nodes/opted-in && python install.py"]
