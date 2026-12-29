"""Check a rebuilt sdist and wheel against the source tree without extracting or importing them."""
import argparse
import base64
from collections import Counter
import csv
from email.parser import BytesParser
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import plan


def check(ok, why):
    if not ok:
        raise ValueError(why)


def check_names(names, expected):
    check(len(set(name.casefold() for name in names)) == len(names), "duplicate archive member")
    check(set(names) == expected, "unexpected archive contents: " + repr(sorted(set(names) ^ expected)[:5]))


def requirement(spec):
    """Normalize the simple index requirements allowed in this SDK."""
    match = re.fullmatch(r"([a-zA-Z0-9._-]+)([>=<][^;\s]*)", spec)
    check(match, "unexpected package requirement")
    name, constraints = match.groups()
    parts = constraints.split(",")
    check(all(re.fullmatch(r"(?:==|>=|<|<=|>)[0-9]+(?:\.[0-9]+)*", part) for part in parts),
          "unexpected version constraints")
    return re.sub(r"[-_.]+", "-", name.lower()), tuple(sorted(parts))


def check_metadata(data, project, root=ROOT):
    meta = BytesParser().parsebytes(data)
    for field, key in (("Name", "name"), ("Version", "version"), ("Requires-Python", "requires-python")):
        check(meta.get_all(field) == [project[key]], "wrong SDK metadata: " + field)
    if "license" in project:
        check(meta.get_all("License-Expression") == [project["license"]], "wrong license expression")
    if "urls" in project:
        check(sorted(meta.get_all("Project-URL", [])) == sorted(k + ", " + v for k, v in project["urls"].items()),
              "wrong project URLs")
    if "description" in project:
        check(meta.get_all("Summary") == [project["description"]], "wrong project summary")
    extras = project["optional-dependencies"]
    check(sorted(meta.get_all("Provides-Extra", [])) == sorted(extras), "wrong optional dependencies")
    check(sorted(meta.get_all("License-File", [])) == sorted(project["license-files"]), "missing third-party notice")
    expected = Counter((extra, requirement(spec)) for extra, specs in extras.items() for spec in specs)
    mandatory = Counter(project.get("dependencies", []))
    actual = Counter()
    for item in meta.get_all("Requires-Dist", []):
        if mandatory[item]:
            mandatory[item] -= 1
            continue
        row = re.fullmatch(r"""([^;]+); extra == (['"])([a-z0-9_-]+)\2""", item)
        check(row, "unexpected base dependency or marker")
        actual[row[3], requirement(row[1])] += 1
    check(not +mandatory and actual == expected, "unexpected package, version or dependency group")
    check(meta.get_payload(decode=True) == (root / project["readme"]).read_bytes(), "wrong package description")


def record(members, name):
    rows = list(csv.reader(io.StringIO(members[name].decode("utf-8"))))
    check(all(len(row) == 3 for row in rows), "invalid RECORD row")
    check_names([r[0] for r in rows], set(members))
    for path, pin, size in rows:
        if path == name:
            check(not pin and not size, "RECORD cannot sign itself")
        else:
            data = members[path]
            enc = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode("ascii")
            check(pin == "sha256=" + enc and size == str(len(data)), "wrong RECORD entry: " + path)


def verify(directory, settings=None, root=ROOT):
    root = root.resolve()
    build = plan(root, settings)
    project, files, sdist = build.project, build.files, build.sources
    prefix = project["name"].replace("-", "_") + "-" + project["version"]
    info = prefix + ".dist-info/"
    expected = {dest: source for source, dest in files.items()}
    expected.update({info + "licenses/" + f: f for f in project["license-files"]})
    metadata = {info + n for n in ("WHEEL", "METADATA", "RECORD")}
    if project.get("scripts"):
        metadata.add(info + "entry_points.txt")
    wheel_path = directory / (prefix + "-py3-none-any.whl")
    with zipfile.ZipFile(wheel_path) as wheel:
        check_names(wheel.namelist(), set(expected) | metadata | set(build.markers))
        members = {}
        for item in wheel.infolist():
            check(not item.is_dir() and item.external_attr >> 16 in (0o100644, 0o644)
                  and item.file_size <= 8 * 1024**2, "invalid wheel member: " + item.filename)
            data = members[item.filename] = wheel.read(item)
            if item.filename in expected:
                check(data == (root / expected[item.filename]).read_bytes(), "modified SDK file: " + item.filename)
            if item.filename in build.markers:
                check(data == build.markers[item.filename], "wrong SDK build record: " + item.filename)
        record(members, info + "RECORD")
        check_metadata(members[info + "METADATA"], project, root)
        if project.get("scripts"):
            check(members[info + "entry_points.txt"].splitlines() ==
                  [b"[console_scripts]", b"ascendvox = ascendvox.cli:console"], "unexpected console entry point")
        check(members[info + "WHEEL"].splitlines() == [
            b"Wheel-Version: 1.0", b"Generator: hatchling 1.27.0",
            b"Root-Is-Purelib: true", b"Tag: py3-none-any"], "unexpected wheel metadata")
    source_path = directory / (prefix + ".tar.gz")
    with tarfile.open(source_path, "r:gz") as archive:
        check_names(archive.getnames(), {prefix + "/" + name for name in sdist | {"PKG-INFO"}})
        for item in archive:
            check(item.isfile() and item.mode in (0o644, 0o755) and 0 <= item.size <= 8 * 1024**2,
                  "invalid source archive member: " + item.name)
            data = archive.extractfile(item).read()
            name = item.name.split("/", 1)[1]
            if name == "PKG-INFO":
                check_metadata(data, project, root)
            else:
                check(data == build.source(root, name), "modified source file: " + name)
    return {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest(),
                     "members": count} for p, count in ((wheel_path, len(members)), (source_path, len(sdist) + 1))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--inputs", action="store_true", help="verify and list the required checkout paths")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--models", help="the comma-separated bundle selection given to the builder")
    choice.add_argument("--component", help="core or the independently released family")
    args = parser.parse_args()
    settings = {k: v for k, v in vars(args).items() if k in ("models", "component") and v is not None}
    if args.inputs == (args.directory is not None):
        parser.error("choose --inputs or an archive directory")
    if args.inputs:
        print("\n".join(sorted(plan(ROOT, settings).sources)))
    else:
        print(json.dumps(verify(args.directory, settings), indent=2, sort_keys=True))
