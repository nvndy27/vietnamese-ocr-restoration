"""Downloads the NAFNet and EasyOCR weights into weights/ and checks their SHA-256.

NAFNet: official SIDD-width32 and GoPro-width64 checkpoints (MIT), converted to safetensors
by https://github.com/jacobsparts/nafnet-rs. EasyOCR: files from its own releases.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "weights"
NAF = "https://github.com/jacobsparts/nafnet-rs/releases/latest/download/"
EASY = "https://github.com/JaidedAI/EasyOCR/releases/download/"
FILES = {
    "nafnet-sidd-width32.safetensors": (NAF + "nafnet-sidd-width32.safetensors", "762437c287e020867a530d35308c6ff365247d1e31e9efdc660d04f7c788e2fb"),
    "nafnet-gopro-width64.safetensors": (NAF + "nafnet-gopro-width64.safetensors", "f5a3ef10b638ec3b1567e0d95620a2a2299d0404727b6976a861e995290378c5"),
    "latin_g2.pth": (EASY + "v1.3/latin_g2.zip", "aaa95be1c4a9cb3496879bed7c520886ce1164f89e026f0c54488394e74e8c55"),
    "craft_mlt_25k.pth": (EASY + "pre-v1.1.6/craft_mlt_25k.zip", "4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17"),
}


def main():
    OUT.mkdir(exist_ok=True)
    for name, (url, want) in FILES.items():
        path = OUT / name
        if not path.exists():
            print("downloading", name, flush=True)
            data = urllib.request.urlopen(url).read()
            if url.endswith(".zip"):
                data = zipfile.ZipFile(io.BytesIO(data)).read(name)
            path.write_bytes(data)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"{name}: unexpected SHA-256 {got}")
        print("ok", name)


if __name__ == "__main__":
    main()
