SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(
    total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"], respect_retry_after_header=True)))
def save_json(name, value):
    (REPORT_DIR / name).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
def digest_file(file, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(file).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def official_file_spec(name):
    # MD5 values transcribed from the fixed official Zenodo listings.
    checksums = {
        "candidates_V2.zip": "2d9c19aa140e6c6705bb81ee26742022",
        "annotations.csv": "f4404df491aee6445a4485061bfdffdd",
        "subset0.zip": "1065b0f42b8c25cf29260fd924a3c3a2",
        "subset1.zip": "2eda28bb123543074f5cd849499b87ff",
        "subset2.zip": "685b484b085bcdb81c525f3b1bf97c51",
        "subset3.zip": "54707e9e8954af29326eed60f38ea321",
        "subset4.zip": "98225ccb1a41fc434631f63f4284796a",
        "subset5.zip": "395ec714c4123cf213fb7b08f05ee9cc",
        "subset6.zip": "d162df1444a6f2674ab8273c7f9e1520",
        "subset7.zip": "e99b8921990d1414bb5e92130371e8a3",
        "subset8.zip": "38260ca9a8741888997bcebedfabc3f1",
        "subset9.zip": "e55c473bbeebd712eb2224a58998be8e",
    }
    if name not in checksums:
        raise ValueError(f"Unsupported official file: {name}")
    record_id = "4121926" if name in ("subset7.zip", "subset8.zip", "subset9.zip") else "3723295"
    return record_id, "md5:" + checksums[name]

def validated_entry(name, record_id, size, checksum):
    expected_record, expected_checksum = official_file_spec(name)
    if str(record_id) != expected_record or checksum != expected_checksum:
        raise ValueError(f"Source metadata mismatch for {name}; do not download using it.")
    if type(size) is not int or size <= 0:
        raise ValueError(f"No verified positive byte length for {name}")
    url = f"https://zenodo.org/records/{expected_record}/files/{name}?download=1"
    return {"key": name, "record_id": expected_record, "size": size,
            "checksum": expected_checksum, "links": {"self": url}}

def catalog_from_local_files(folder, names):
    folder = Path(folder)
    missing = [name for name in names if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Upload these official files into {folder}: {missing}")
    entries = {}
    for name in names:
        record_id, expected = official_file_spec(name)
        algorithm, checksum = expected.split(":", 1)
        file = folder / name
        print(f"Checking {name} against the official checksum...", flush=True)
        if digest_file(file, algorithm) != checksum:
            raise ValueError(f"Checksum mismatch for {file}; do not extract this file.")
        entries[name] = validated_entry(name, record_id, file.stat().st_size, expected)
        entries[name]["metadata_method"] = "local_file_verified_against_official_listing"
        entries[name]["listing_url"] = f"https://zenodo.org/records/{record_id}"
        entries[name]["checksum_source_checked"] = "2026-12-15"
    return entries

# Leave empty for direct Zenodo access. For browser-downloaded files in Drive:
# LOCAL_ARCHIVE_DIR = "/content/drive/MyDrive/LungCare/luna16_archives"
LOCAL_ARCHIVE_DIR = ""

selected_names = ["candidates_V2.zip", "annotations.csv"] + [
    f"subset{n}.zip" for n in sorted(SUBSETS)]
records, catalog, metadata_failures = {}, {}, {}
if LOCAL_ARCHIVE_DIR:
    ARCHIVE_DIR = Path(LOCAL_ARCHIVE_DIR)
    catalog = catalog_from_local_files(ARCHIVE_DIR, selected_names)
    print("Using verified local files; no Zenodo requests were made.")
else:
    for source_record in sorted({official_file_spec(name)[0] for name in selected_names}):
        try:
            response = SESSION.get(f"https://zenodo.org/api/records/{source_record}", timeout=(30, 90))
            response.raise_for_status()
        except requests.RequestException as error:
            metadata_failures[source_record] = str(error)
            print(f"Record API unavailable for {source_record}; checking official file response headers.")
            continue
        record = response.json()
        if str(record["id"]) != source_record:
            raise ValueError("Unexpected record identity in API response")
        records[source_record] = record
        by_name = {item["key"]: item for item in record["files"]}
        for name in selected_names:
            if official_file_spec(name)[0] != source_record:
                continue
            item = by_name[name]
            catalog[name] = validated_entry(name, source_record, item["size"], item["checksum"])
            catalog[name]["metadata_method"] = "official_record_api"
    
    for name in selected_names:
        if name in catalog:
            continue
        source_record, expected_checksum = official_file_spec(name)
        url = f"https://zenodo.org/records/{source_record}/files/{name}?download=1"
        # stream=True obtains response headers without consuming the archive body.
        with SESSION.get(url, headers={"Accept-Encoding": "identity"},
                         stream=True, timeout=(30, 90)) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"Official file endpoint returned {response.status_code} for {url}. "
                    "Stop here: do not invent sizes/checksums. Open the official record "
                    "in your browser to check access, or retry later.")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise RuntimeError("Encoded response: cannot establish source byte length.")
            length = response.headers.get("Content-Length", "")
            if not length.isdigit() or int(length) <= 0:
                raise RuntimeError(f"No reliable Content-Length for {name}; inspect official metadata.")
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise RuntimeError("Received an HTML page instead of the requested file.")
            catalog[name] = validated_entry(name, source_record, int(length), expected_checksum)
            catalog[name]["metadata_method"] = "official_file_length_and_pinned_listing_checksum"
            catalog[name]["listing_url"] = f"https://zenodo.org/records/{source_record}"
            catalog[name]["checksum_source_checked"] = "2026-12-15"

save_json("source_records.json", {"records": records, "api_errors": metadata_failures,
                                "resolved_files": catalog})
download_plan = [{"name": name, "bytes": catalog[name]["size"],
                  "GiB": catalog[name]["size"] / 2**30,
                  "checksum": catalog[name]["checksum"],
                  "record_id": catalog[name]["record_id"]} for name in selected_names]
display(pd.DataFrame(download_plan))
print("Compressed total GiB:", round(sum(x["bytes"] for x in download_plan) / 2**30, 2))
save_json("download_plan.json", download_plan)
save_json("environment.json", {
    "utc": RUN_ID, "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "pandas": pd.__version__,
    "SimpleITK": sitk.Version_VersionString(), "subsets_requested": SUBSETS,
    "notebook_version": "luna16-inspection-v1",
    "repository_git_revision": "not applicable: standalone notebook",
    "intended_use": "public-data inspection only; no model fitting"
})
(REPORT_DIR / "pip-freeze.txt").write_text(
    subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
    encoding="utf-8")
