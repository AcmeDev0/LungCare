"""Offline checks for the standalone Colab notebook; no downloads or ML stack."""

import ast
import hashlib
import json
from pathlib import Path
import shutil
import stat
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
import zlib


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "luna16_download_inspect.ipynb"


class Progress:
    def __init__(self, iterable=None, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, size):
        pass


class Response:
    def __init__(self, payload, status=200, start=0):
        self.payload = payload
        self.status_code = status
        self.headers = {"Content-Range": f"bytes {start}-{start + len(payload) - 1}/*"}

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, size):
        yield self.payload


class Session:
    def __init__(self, response):
        self.response = response
        self.headers = None
        self.url = None

    def get(self, url, headers, **kwargs):
        self.headers = headers
        self.url = url
        return self.response


class InspectionNotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ns = {"Path": Path, "PurePosixPath": __import__("pathlib").PurePosixPath,
                   "hashlib": hashlib, "shutil": SimpleNamespace(
                       disk_usage=lambda _: SimpleNamespace(free=100 * 2**30),
                       copyfileobj=shutil.copyfileobj), "stat": stat,
                   "zipfile": zipfile, "zlib": zlib, "json": json,
                   "tqdm": Progress, "ARCHIVE_DIR": self.root, "catalog": {}}
        # Load only helper definitions, never the notebook's top-level downloads.
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                tree = ast.parse("".join(cell["source"]))
                definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
                exec(compile(ast.Module(body=definitions, type_ignores=[]), str(NOTEBOOK), "exec"), self.ns)

    def configure_download(self, data, response):
        self.ns["catalog"]["candidates_V2.zip"] = {
            "size": len(data), "checksum": "md5:" + hashlib.md5(data).hexdigest(),
            "links": {"self": "https://example.invalid/candidates_V2.zip"}, "record_id": "3723295"}
        self.ns["SESSION"] = Session(response)

    def test_all_cells_compile_and_no_outputs_are_committed(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(NOTEBOOK), "exec")
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_range_resume_verifies_complete_file(self):
        data = b"complete research archive"
        (self.root / "candidates_V2.zip.part").write_bytes(data[:7])
        self.configure_download(data, Response(data[7:], 206, 7))
        result = self.ns["download_verified"]("candidates_V2.zip")
        self.assertEqual((self.root / "candidates_V2.zip").read_bytes(), data)
        self.assertEqual(self.ns["SESSION"].headers, {"Range": "bytes=7-"})
        self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())

    def test_server_ignoring_range_restarts_instead_of_appending(self):
        data = b"complete research archive"
        (self.root / "candidates_V2.zip.part").write_bytes(data[:7])
        self.configure_download(data, Response(data))
        self.ns["download_verified"]("candidates_V2.zip")
        self.assertEqual((self.root / "candidates_V2.zip").read_bytes(), data)

    def test_corrupt_download_is_not_promoted(self):
        self.configure_download(b"good", Response(b"evil"))
        with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
            self.ns["download_verified"]("candidates_V2.zip")
        self.assertFalse((self.root / "candidates_V2.zip").exists())

    def test_insufficient_disk_stops_before_network_request(self):
        self.configure_download(b"good", Response(b"good"))
        self.ns["shutil"].disk_usage = lambda _: SimpleNamespace(free=0)
        with self.assertRaisesRegex(RuntimeError, "Insufficient space"):
            self.ns["download_verified"]("candidates_V2.zip")
        self.assertIsNone(self.ns["SESSION"].headers)

    def test_incomplete_transfer_remains_resumable(self):
        self.configure_download(b"complete", Response(b"comp"))
        with self.assertRaisesRegex(RuntimeError, "Incomplete download"):
            self.ns["download_verified"]("candidates_V2.zip")
        self.assertEqual((self.root / "candidates_V2.zip.part").read_bytes(), b"comp")
        self.assertFalse((self.root / "candidates_V2.zip").exists())

    def test_download_ignores_wrong_link_and_stale_loop_variable(self):
        self.configure_download(b"data", Response(b"data"))
        self.ns["record_id"] = "4121926"
        self.ns["catalog"]["candidates_V2.zip"]["links"]["self"] = (
            "https://zenodo.org/records/4121926/files/candidates_V2.zip?download=1")
        self.ns["download_verified"]("candidates_V2.zip")
        self.assertEqual(self.ns["SESSION"].url,
                         "https://zenodo.org/records/3723295/files/candidates_V2.zip?download=1")

    def test_official_subset_record_mapping(self):
        for n in range(10):
            name = f"subset{n}.zip"
            record = "3723295" if n <= 6 else "4121926"
            self.ns["catalog"][name] = {"record_id": record}
            self.assertEqual(self.ns["official_download_url"](name),
                             f"https://zenodo.org/records/{record}/files/{name}?download=1")

    def test_wrong_record_metadata_is_rejected(self):
        self.configure_download(b"data", Response(b"data"))
        self.ns["catalog"]["candidates_V2.zip"]["record_id"] = "4121926"
        with self.assertRaisesRegex(ValueError, "Wrong source metadata"):
            self.ns["download_verified"]("candidates_V2.zip")
        self.assertIsNone(self.ns["SESSION"].url)

    def test_pasted_incorrect_catalog_is_rejected(self):
        entries = [
            ("candidates_V2.zip", "4121926", 11140026, "md5:88647087790b8214fe233157e101d2d0"),
            ("annotations.csv", "3723295", 134106, "md5:fa5899d2ec0046bc16382ca504620f34"),
            ("subset0.zip", "3723295", 7289895690, "md5:367e94e5e8083815b3c535499252a129"),
        ]
        for entry in entries:
            with self.subTest(name=entry[0]):
                with self.assertRaisesRegex(ValueError, "Source metadata mismatch"):
                    self.ns["validated_entry"](*entry)

    def test_verified_listing_mapping_includes_subset6_in_part1(self):
        self.assertEqual(self.ns["official_file_spec"]("candidates_V2.zip"),
                         ("3723295", "md5:2d9c19aa140e6c6705bb81ee26742022"))
        self.assertEqual(self.ns["official_file_spec"]("subset6.zip")[0], "3723295")
        self.assertEqual(self.ns["official_file_spec"]("subset7.zip")[0], "4121926")

    def test_replacement_cell_matches_notebook(self):
        exported = NOTEBOOK.with_name("luna16_metadata_cell.py").read_text(encoding="utf-8")
        cell = next(c for c in self.notebook["cells"] if c["cell_type"] == "code"
                    and "def validated_entry" in "".join(c["source"]))
        self.assertEqual(exported, "".join(cell["source"]))

    def test_local_files_are_verified_without_network(self):
        data = b"synthetic official archive"
        name = "candidates_V2.zip"
        (self.root / name).write_bytes(data)
        expected = "md5:" + hashlib.md5(data).hexdigest()
        self.ns["official_file_spec"] = lambda _: ("3723295", expected)
        entries = self.ns["catalog_from_local_files"](self.root, [name])
        self.assertEqual(entries[name]["size"], len(data))
        self.assertEqual(entries[name]["checksum"], expected)
        self.assertEqual(entries[name]["metadata_method"],
                         "local_file_verified_against_official_listing")
        (self.root / name).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.ns["catalog_from_local_files"](self.root, [name])

    def test_missing_local_files_stop_before_verification(self):
        with self.assertRaisesRegex(FileNotFoundError, "Upload these official files"):
            self.ns["catalog_from_local_files"](self.root, ["candidates_V2.zip"])

    def make_archive(self, members):
        archive = self.root / "subset0.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for name, data in members.items():
                output.writestr(name, data)
        self.ns["catalog"][archive.name] = {"checksum": "synthetic"}
        return archive

    def test_extraction_preserves_layout_and_detects_modified_existing_file(self):
        archive = self.make_archive({"subset0/scan.mhd": b"header", "subset0/scan.raw": b"pixels"})
        target = self.root / "volumes" / "subset0"
        extract = self.ns["extract_verified"]
        extract(archive, target, "subset0")
        extract(archive, target, "subset0")
        self.assertEqual((target / "scan.raw").read_bytes(), b"pixels")
        (target / "scan.raw").write_bytes(b"broken")
        with self.assertRaisesRegex(RuntimeError, "differs"):
            extract(archive, target, "subset0")

    def test_archive_traversal_is_rejected_before_writing(self):
        archive = self.make_archive({"../escaped.raw": b"pixels"})
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            self.ns["extract_verified"](archive, self.root / "output", "subset0")
        self.assertFalse((self.root / "escaped.raw").exists())


if __name__ == "__main__":
    unittest.main()
