"""Audit a release against a clean checkout before it can be uploaded."""

import argparse
import re
import subprocess
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "standard_quant_tools"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_metadata(raw, version):
    info = BytesParser().parsebytes(raw)
    require(info["Name"].replace("-", "_") == NAME, "Unexpected project name")
    require(info["Version"] == version, "Distribution version mismatch")
    require(info["Requires-Python"] == ">=3.10", "Unexpected Python support")
    require(info["License-Expression"] == "Apache-2.0", "Missing license metadata")
    require(info["Description-Content-Type"] == "text/markdown", "Missing description")
    require(info.get_all("Requires-Dist"), "Missing dependencies")


def sources():
    paths = subprocess.check_output(
        ["git", "ls-files", "--", f"src/{NAME}"], cwd=ROOT, text=True
    ).splitlines()
    allowed = {".py", ".cpp", ".cmake", ".hpp"}
    result = {}
    for item in paths:
        path = ROOT / item
        require(
            path.suffix in allowed or path.name == "CMakeLists.txt",
            f"Review new package file {item}",
        )
        require(not path.is_symlink(), f"Unexpected symlink {item}")
        result[item] = path.read_bytes()
    require(f"src/{NAME}/__init__.py" in result, "Missing source package")
    return result


def check_sdist(path, source, version):
    expected = dict(source)
    for item in ("CMakeLists.txt", "LICENSE", "NOTICE", "PYPI.md", "pyproject.toml"):
        expected[item] = (ROOT / item).read_bytes()
    prefix = f"{NAME}-{version}/"
    metadata = None
    with tarfile.open(path) as archive:
        for member in archive:
            require(member.isfile() and member.name.startswith(prefix), member.name)
            item = member.name[len(prefix) :]
            raw = archive.extractfile(member).read()
            if item == "PKG-INFO" and metadata is None:
                metadata = raw
            else:
                require(expected.pop(item, None) == raw, f"Unexpected source {item}")
    require(not expected, f"Missing sources {list(expected)[:5]}")
    require(metadata is not None, "Missing PKG-INFO")
    check_metadata(metadata, version)


def check_wheel(path, source, version):
    expected = {k.removeprefix("src/"): v for k, v in source.items()}
    info = f"{NAME}-{version}.dist-info/"
    for item in ("LICENSE", "NOTICE"):
        expected[info + "licenses/" + item] = (ROOT / item).read_bytes()
    metadata = {"METADATA", "RECORD", "WHEEL", "entry_points.txt"}
    portable = path.name.endswith("-py3-none-any.whl")
    extensions = []
    runtimes = []
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f"Bad CRC in {path.name}")
        members = archive.namelist()
        require(len(set(members)) == len(members), "Duplicate wheel path")
        for member in members:
            require(
                not member.startswith("/")
                and "\\" not in member
                and ".." not in member.split("/"),
                member,
            )
            if member.endswith("/"):
                continue
            if member in expected:
                require(expected.pop(member) == archive.read(member), member)
            elif member.startswith(info) and member[len(info) :] in metadata:
                metadata.remove(member[len(info) :])
            elif not portable and re.fullmatch(
                rf"{NAME}/_sqt_core\.[\w.-]+\.(so|pyd)", member
            ):
                extensions.append(member)
            elif not portable and re.fullmatch(
                rf"({NAME}(\.libs|/\.dylibs)?)/(libomp\.dll|libomp[\w.-]*\.dylib|libgomp[\w.-]*\.so[\d.]*)",
                member,
            ):
                runtimes.append(member)
            elif not portable and member == info + "sboms/auditwheel.cdx.json":
                continue
            else:
                raise ValueError(f"Unexpected member in {path.name}: {member}")
        require(not metadata and not expected, f"Incomplete wheel {path.name}")
        require(
            len(extensions) == int(not portable), f"Bad extension count in {path.name}"
        )
        if path.name.endswith("-win_amd64.whl"):
            require(
                runtimes == [f"{NAME}/libomp.dll"], "Missing Windows OpenMP runtime"
            )
        check_metadata(archive.read(info + "METADATA"), version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))["project"][
        "version"
    ]
    require(args.version == version, "Requested version differs from pyproject.toml")
    source = sources()
    files = sorted(args.directory.iterdir())
    require(files, "Empty release directory")
    for path in files:
        if path.name == f"{NAME}-{version}.tar.gz":
            check_sdist(path, source, version)
        elif path.name.startswith(f"{NAME}-{version}-") and path.suffix == ".whl":
            check_wheel(path, source, version)
        else:
            raise ValueError(f"Unexpected upload {path.name}")
        print(f"Verified {path.name} against {len(source)} source files")


if __name__ == "__main__":
    main()
