import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import embed


def synthetic_heif(tmp_path):
    sips = shutil.which("sips")
    if not sips:
        pytest.skip("local HEIF decoder is available only on macOS")
    source = tmp_path / "synthetic.png"
    output = tmp_path / "synthetic.heic"
    Image.new("RGB", (320, 200), (180, 80, 120)).save(source)
    subprocess.run([sips, "-s", "format", "heic", str(source), "--out", str(output)],
                   capture_output=True, check=True, timeout=10)
    return output.read_bytes()


def test_alpha_png_flattens_on_white_and_exif_orientation_is_applied():
    import io

    rgba = Image.new("RGBA", (2, 1), (220, 20, 20, 0))
    buf = io.BytesIO()
    rgba.save(buf, "PNG")
    decoded = embed.decode_upload(buf.getvalue())
    assert decoded.mode == "RGB" and decoded.getpixel((0, 0)) == (255, 255, 255)

    jpeg = io.BytesIO()
    orientation = Image.Exif()
    orientation[274] = 6
    Image.new("RGB", (40, 20), (30, 80, 150)).save(jpeg, "JPEG", exif=orientation)
    assert embed.decode_upload(jpeg.getvalue()).size == (20, 40)


def test_heif_magic_decodes_independent_of_filename(tmp_path):
    decoded = embed.decode_upload(synthetic_heif(tmp_path))
    assert decoded.size == (320, 200) and decoded.mode == "RGB"


def test_upload_bounds_and_actionable_unknown_format():
    with pytest.raises(embed.PhotoError, match="larger than 8 MB"):
        embed.decode_upload(b"x" * (embed.MAX_BYTES + 1))
    with pytest.raises(embed.PhotoError, match="too many pixels"):
        import io
        buf = io.BytesIO()
        Image.new("RGB", (6000, 6000), "white").save(buf, "PNG")
        embed.decode_upload(buf.getvalue())
    with pytest.raises(embed.PhotoError, match="select the original .heic"):
        embed.decode_upload(b"not an image")


def test_photo_api_accepts_heif_bytes_in_mixed_case_png_part(tmp_path, monkeypatch):
    from app import main

    heif = synthetic_heif(tmp_path)
    seen = []

    class SearchStub:
        def search(self, text, shopper, face_shape, size, rx, *, photo, signed_in):
            seen.append(photo)
            return {"run_id": "local-upload-test", "results": [], "parsed": {}}

    monkeypatch.setattr(main, "engine", lambda: SearchStub())
    monkeypatch.setattr(embed, "available", lambda: True)
    client = TestClient(main.app)
    response = client.post("/api/search/photo", data={"text": ""},
                           files={"file": ("converted.PNG", heif, "IMAGE/PNG")})
    assert response.status_code == 200
    assert len(seen) == 1 and seen[0].size == (320, 200)
