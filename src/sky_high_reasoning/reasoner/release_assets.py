"""Split, reassemble, verify SHA-256, and download split GitHub Release model assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

DEFAULT_REPO = "satabda-gogoi/Sky_high_reasoning"
DEFAULT_TAG = "v0.1.0"
CHUNK_BYTES = 190 * 1024 * 1024  # 190 MiB per part (< 200 MiB for reliable upload)


def sha256_file(path: Path, buf_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(buf_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def split_file(
    src_path: str | Path,
    out_dir: str | Path,
    chunk_size: int = CHUNK_BYTES,
) -> tuple[str, list[Path]]:
    """Split a large binary file into ordered .part00, .part01, ... chunks and return (full_sha256, parts)."""
    src = Path(src_path)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    full_hash = sha256_file(src)
    parts: list[Path] = []
    idx = 0
    with src.open("rb") as fh:
        while True:
            remaining = chunk_size
            part_path = dest / f"{src.name}.part{idx:02d}"
            wrote_any = False
            with part_path.open("wb") as out_f:
                while remaining > 0:
                    data = fh.read(min(4 * 1024 * 1024, remaining))
                    if not data:
                        break
                    out_f.write(data)
                    remaining -= len(data)
                    wrote_any = True
            if not wrote_any:
                part_path.unlink(missing_ok=True)
                break
            parts.append(part_path)
            idx += 1
    return full_hash, parts


def reassemble_parts(
    part_paths: list[Path],
    dest_file: str | Path,
    expected_sha256: str | None = None,
) -> Path:
    """Concatenate ordered .partXX files into dest_file and verify SHA-256 if provided."""
    out = Path(dest_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(part_paths, key=lambda p: p.name)
    if not ordered:
        raise FileNotFoundError(f"No part files supplied for {out}")

    with out.open("wb") as out_f:
        for p in ordered:
            with p.open("rb") as in_f:
                while True:
                    buf = in_f.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)

    if expected_sha256:
        actual = sha256_file(out)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {out.name}: expected {expected_sha256}, got {actual}"
            )
    return out


def build_release_chunks(
    files: list[Path],
    parts_dir: str | Path = "models/parts",
    sums_path: str | Path = "models/SHA256SUMS.txt",
    chunk_size: int = CHUNK_BYTES,
) -> dict[str, object]:
    """Split model files into parts and write models/SHA256SUMS.txt."""
    lines: list[str] = []
    all_parts: list[Path] = []
    manifest: dict[str, dict] = {}

    for f in files:
        full_hash, parts = split_file(f, parts_dir, chunk_size=chunk_size)
        lines.append(f"{full_hash}  {f.name}")
        part_names: list[str] = []
        for p in parts:
            ph = sha256_file(p)
            lines.append(f"{ph}  {p.name}")
            part_names.append(p.name)
            all_parts.append(p)
        manifest[f.name] = {"sha256": full_hash, "parts": part_names}

    sums_file = Path(sums_path)
    sums_file.parent.mkdir(parents=True, exist_ok=True)
    sums_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"sums_file": str(sums_file), "parts": [str(p) for p in all_parts], "manifest": manifest}


def parse_sha256sums(text: str) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def download_and_reassemble_release(
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    dest_dir: str | Path = "models",
) -> list[Path]:
    """Download split GGUF parts & Modelfile from GitHub Releases and verify SHA-256."""
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}
    dest = Path(dest_dir)
    parts_dir = dest / "parts"
    dest.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    sums: dict[str, str] = {}
    if "SHA256SUMS.txt" in assets:
        with urllib.request.urlopen(assets["SHA256SUMS.txt"], timeout=30.0) as r:
            sums_txt = r.read().decode("utf-8")
        (dest / "SHA256SUMS.txt").write_text(sums_txt, encoding="utf-8")
        sums = parse_sha256sums(sums_txt)

    if "Modelfile" in assets:
        urllib.request.urlretrieve(assets["Modelfile"], dest / "Modelfile")

    # Group split parts by target filename (prefix before .partXX)
    grouped: dict[str, list[str]] = {}
    for name in sorted(assets):
        if ".part" in name:
            base = name.rsplit(".part", 1)[0]
            grouped.setdefault(base, []).append(name)

    outputs: list[Path] = []
    for base_name, part_names in grouped.items():
        local_parts: list[Path] = []
        for pname in sorted(part_names):
            lp = parts_dir / pname
            if not lp.exists() or (pname in sums and sha256_file(lp) != sums[pname]):
                print(f"Downloading {pname}...")
                urllib.request.urlretrieve(assets[pname], lp)
            local_parts.append(lp)
        print(f"Reassembling {base_name}...")
        out_path = reassemble_parts(local_parts, dest / base_name, expected_sha256=sums.get(base_name))
        outputs.append(out_path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & verify split Sky_high_reasoning models from GitHub Releases")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--dest", default="models")
    args = parser.parse_args()

    out = download_and_reassemble_release(repo=args.repo, tag=args.tag, dest_dir=args.dest)
    print("Ready:", [str(p) for p in out])


if __name__ == "__main__":
    main()
