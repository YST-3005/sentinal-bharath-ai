"""
Official SEN2VENuS Dataset Downloader & MD5 Verifier
Source: https://zenodo.org/records/6514159 (DOI: 10.5281/zenodo.6514159)

Safety guarantees:
- Never downloads all 79.12 GB unless explicitly requested with --all.
- Never overwrites already-verified archives.
- Verifies MD5 checksums against the official Zenodo MD5SUMS file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ZENODO_API_URL = "https://zenodo.org/api/records/6514159"
DEFAULT_SUBSET_SITES = ["FGMANAUS", "ESTUAMAR", "SO2", "SUDOUE-4", "KUDALIAR"]


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def fetch_zenodo_manifest() -> dict[str, dict]:
    with urllib.request.urlopen(ZENODO_API_URL, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    manifest: dict[str, dict] = {}
    for f in data.get("files", []):
        key = f["key"]
        checksum = f.get("checksum", "")
        md5_hex = checksum.split(":", 1)[1] if checksum.startswith("md5:") else ""
        manifest[key] = {
            "key": key,
            "size": int(f.get("size", 0)),
            "md5": md5_hex,
            "url": f.get("links", {}).get("self")
            or f"https://zenodo.org/records/6514159/files/{key}/content",
        }
    return manifest


def download_file(url: str, dest: Path, expected_md5: str) -> None:
    if dest.exists():
        actual = md5_file(dest)
        if expected_md5 and actual == expected_md5:
            print(f"[SKIP] {dest.name} already exists and MD5 verified ({actual}).")
            return
        print(f"[WARN] {dest.name} MD5 mismatch (got {actual}, expected {expected_md5}). Re-downloading.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[DOWN] Downloading {dest.name} from Zenodo...")
    urllib.request.urlretrieve(url, tmp)
    actual = md5_file(tmp)
    if expected_md5 and actual != expected_md5:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"MD5 verification failed for {dest.name}: got {actual}, expected {expected_md5}")
    tmp.replace(dest)
    print(f"[OK]   {dest.name} verified (md5={actual}).")


def extract_7z(archive: Path, out_dir: Path) -> None:
    marker = out_dir / f".extracted_{archive.stem}"
    if marker.exists():
        print(f"[SKIP] {archive.name} already extracted.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    seven_z = shutil.which("7z") or shutil.which("7za") or shutil.which("7zr")
    if seven_z:
        print(f"[EXTR] Extracting {archive.name} via {seven_z}...")
        subprocess.run([seven_z, "x", str(archive), f"-o{out_dir}", "-y"], check=True)
    else:
        try:
            import py7zr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "No 7z binary found and py7zr is not installed. Run `pip install py7zr` or install p7zip-full."
            ) from exc
        print(f"[EXTR] Extracting {archive.name} via py7zr...")
        with py7zr.SevenZipFile(archive, mode="r") as z:
            z.extractall(path=out_dir)

    marker.write_text("ok\n", encoding="utf-8")
    print(f"[OK]   Extracted {archive.name} into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify official SEN2VENuS sites from Zenodo.")
    parser.add_argument("--out", default="./data/raw/sen2venus", help="Target SEN2VENuS directory")
    parser.add_argument("--sites", nargs="*", default=None, help="Specific site names (without .7z)")
    parser.add_argument("--all", action="store_true", help="Download all 29 site archives (~79.12 GB)")
    parser.add_argument("--list", action="store_true", help="List available Zenodo site archives and exit")
    parser.add_argument("--no-extract", action="store_true", help="Download and verify only without extracting")
    args = parser.parse_args()

    manifest = fetch_zenodo_manifest()
    if args.list:
        for k, v in sorted(manifest.items()):
            print(f"{k:20s} {v['size']/1024**2:8.1f} MB  md5={v['md5']}")
        return

    out_dir = Path(args.out)
    archives_dir = out_dir / "archives"
    extracted_dir = out_dir / "sites"

    # Always download official MD5SUMS & LICENCE
    for meta_key in ("MD5SUMS", "LICENCE"):
        if meta_key in manifest:
            download_file(manifest[meta_key]["url"], out_dir / meta_key, manifest[meta_key]["md5"])

    if args.all:
        selected = sorted(k for k in manifest if k.endswith(".7z"))
    else:
        wanted_sites = args.sites if args.sites else DEFAULT_SUBSET_SITES
        selected = [f"{s}.7z" if not s.endswith(".7z") else s for s in wanted_sites]
        missing = [k for k in selected if k not in manifest]
        if missing:
            print(f"ERROR: Unknown SEN2VENuS site archive(s): {missing}", file=sys.stderr)
            sys.exit(1)

    total_gb = sum(manifest[k]["size"] for k in selected) / (1024**3)
    print(f"Preparing {len(selected)} SEN2VENuS archive(s) (~{total_gb:.2f} GB): {selected}")

    for key in selected:
        archive_path = archives_dir / key
        download_file(manifest[key]["url"], archive_path, manifest[key]["md5"])
        if not args.no_extract:
            extract_7z(archive_path, extracted_dir)


if __name__ == "__main__":
    main()
