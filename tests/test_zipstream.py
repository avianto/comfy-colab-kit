import io
import shutil
import subprocess
import zipfile

from gate.zipstream import ZipSink, flat_entry_name, sanitize_filename


def _build_zip(entries: list[tuple[str, bytes, bool]]) -> bytes:
    sink = ZipSink()
    out = bytearray()
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data, force_zip64 in entries:
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 15, 0, 0, 0))
            with zf.open(info, "w", force_zip64=force_zip64) as w:
                for i in range(0, len(data), 4096):
                    w.write(data[i : i + 4096])
                    out += sink.drain()
        zf.writestr("manifest.json", b'{"count":2}')
    out += sink.drain()
    return bytes(out)


def test_zip_sink_streams_valid_zip64_utf8(tmp_path):
    payload = b"x" * 100_000
    data = _build_zip([("测试_render.png", payload, True), ("b.mp4", b"y" * 7, False)])
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert zf.testzip() is None
        assert zf.namelist() == ["测试_render.png", "b.mp4", "manifest.json"]
        assert zf.read("测试_render.png") == payload
    if shutil.which("unzip"):
        path = tmp_path / "t.zip"
        path.write_bytes(data)
        assert subprocess.run(["unzip", "-tq", str(path)], capture_output=True).returncode == 0


def test_flat_entry_name_sanitizes_and_deduplicates():
    seen: set[str] = set()
    first = flat_entry_name("moss-image", 1765756800.0, "abcdef123456", "../../etc/ComfyUI_00001_.png", seen)
    second = flat_entry_name("moss-image", 1765756800.0, "abcdef123456", "COMFYUI_00001_.png", seen)
    assert "/" not in first and ".." not in first and "\\" not in first
    assert first == "moss-image_20251215_abcdef12_ComfyUI_00001_.png"
    assert second.endswith("_2.png")
    assert flat_entry_name("p", None, "j", "", set()) == "p_00000000_j_output.bin"
    assert flat_entry_name("p", 1765756800.0, "job_94d58455c8aa0011", "a.png", set()) == "p_20251215_94d58455_a.png"
    assert sanitize_filename("../../../\x00bad:name?.png") == "bad_name_.png"
