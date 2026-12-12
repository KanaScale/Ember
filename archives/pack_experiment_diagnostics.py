"""Archive an explicit, hash-checked list of retired experiment documents/scripts.

Usage: python archives/pack_experiment_diagnostics.py snapshot|check|refs|make|verify|remove
Set EMBER_ARCHIVE_SITE=local or h20 to select the corresponding snapshot.
The plan and ZIP paths are fixed so an archive cannot silently replace another.
"""

from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SITE = os.environ.get("EMBER_ARCHIVE_SITE", "local")
assert SITE in {"local", "h20"}
PLAN = ROOT / f"archives/experiment-diagnostics-2026-12-12-{SITE}.json"
ZIP = ROOT / f"archives/experiment-diagnostics-2026-12-12-{SITE}.zip"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_plan() -> dict:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    files = plan["files"]
    assert files and len({item["path"] for item in files}) == len(files)
    for item in files:
        rel = Path(item["path"])
        allowed_doc = rel.parts[:2] == ("docs", "experiments") and len(rel.parts) == 3 and rel.suffix == ".md"
        allowed_script = rel.parts[0] == "experiments" and len(rel.parts) == 2 and rel.suffix == ".py"
        assert allowed_doc or allowed_script, rel
        path = ROOT / rel
        assert path.resolve().is_relative_to(ROOT) and not path.is_symlink(), path
    return plan


def check_sources(plan: dict) -> tuple[int, int]:
    total = 0
    mismatches = []
    for item in plan["files"]:
        path = ROOT / item["path"]
        if not path.is_file():
            mismatches.append((item["path"], "missing"))
            continue
        data = path.read_bytes()
        if len(data) != item["bytes"] or digest(data) != item["sha256"]:
            mismatches.append((item["path"], f"bytes={len(data)} sha256={digest(data)}"))
        total += len(data)
    if mismatches:
        for path, actual in mismatches:
            print(f"mismatch {path}: {actual}")
        raise RuntimeError(f"{len(mismatches)} source files differ from plan")
    return len(plan["files"]), total


def verify_zip(plan: dict) -> None:
    with zipfile.ZipFile(ZIP) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert names == {"manifest.json", *(item["path"] for item in plan["files"])}
        assert json.loads(archive.read("manifest.json")) == plan
        for item in plan["files"]:
            data = archive.read(item["path"])
            assert len(data) == item["bytes"] and digest(data) == item["sha256"], item["path"]


def check_references(plan: dict) -> None:
    selected = {item["path"] for item in plan["files"]}
    sources = list(ROOT.glob("*.md")) + list((ROOT / "docs").rglob("*.md"))
    sources += list((ROOT / "experiments").glob("*.py"))
    sources += list((ROOT / "experiments").glob("*.sh"))
    sources += list((ROOT / "tests").glob("*.py"))
    content = {
        path: path.read_text(encoding="utf-8", errors="replace")
        for path in sources
        if path.relative_to(ROOT).as_posix() not in selected and "reports" not in path.parts
    }
    references = []
    for item in plan["files"]:
        path = Path(item["path"])
        stem = path.stem
        for source, body in content.items():
            if path.name in body or (path.suffix == ".py" and
                    (f"import {stem}" in body or f"from {stem} import" in body)):
                references.append((item["path"], source.relative_to(ROOT).as_posix()))
    for path, source in references:
        print(f"referenced {path} <- {source}")
    assert not references, f"{len(references)} active references remain"
    print("no active document or script references to selected files")


def make_zip(plan: dict) -> None:
    assert not ZIP.exists(), ZIP
    handle, temp_name = tempfile.mkstemp(prefix="experiment-diagnostics-", suffix=".tmp", dir=ZIP.parent)
    os.close(handle)
    temp = Path(temp_name)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            archive.writestr("manifest.json", json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
            for item in plan["files"]:
                archive.write(ROOT / item["path"], item["path"])
        temp.rename(ZIP)
        verify_zip(plan)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    command = sys.argv[1]
    assert command in {"snapshot", "check", "refs", "make", "verify", "remove"}
    plan = load_plan()
    if command == "snapshot":
        assert not ZIP.exists(), ZIP
        for item in plan["files"]:
            data = (ROOT / item["path"]).read_bytes()
            item["bytes"] = len(data)
            item["sha256"] = digest(data)
        plan["site"] = SITE
        PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"snapshotted {len(plan['files'])} {SITE} source files")
        return
    if command == "refs":
        check_references(plan)
        return
    if command in {"check", "make", "remove"}:
        count, size = check_sources(plan)
        print(f"source: {count} files, {size} bytes")
    if command == "make":
        make_zip(plan)
    if command in {"verify", "remove", "make"}:
        verify_zip(plan)
        print(f"archive: {ZIP.stat().st_size} bytes, sha256={digest(ZIP.read_bytes())}")
    if command == "remove":
        for item in plan["files"]:
            (ROOT / item["path"]).unlink()
        print("removed archived source paths")


if __name__ == "__main__":
    main()
