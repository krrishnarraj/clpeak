"""Check the v4 schema and writer invariants on fixtures and saved baselines."""

import json
from pathlib import Path
import re
import sys

from jsonschema import Draft202012Validator, ValidationError


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fixture_privacy(doc):
    # Only the repository's shared test documents have this publishing rule.
    # A locally validated user run may contain annotations and diagnostics.
    require(not {"log", "annotations", "inventory"} & doc.keys(),
            "remove diagnostic and user content before publishing a fixture")
    private = {"serial", "serial_number", "hostname", "username", "machine_id",
               "product_uuid", "mac_address", "registry_id", "token_key"}

    def check(value):
        if isinstance(value, dict):
            require(private.isdisjoint(value), "private identifier in fixture")
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif isinstance(value, str):
            path = value.replace("\\", "/").lower()
            require(not any(marker in path for marker in
                            ("/users/", "/home/", "/var/folders/", "/data/app/", "/application/")),
                    "private path in fixture")
            require(not re.search(r"\b[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b", path),
                    "raw PCI address in fixture")

    check(doc)


def facts(item):
    paired = "subsystem_vendor_id" in item
    require(paired == ("subsystem_device_id" in item), "incomplete board ID")
    if "id_scheme" in item:
        require("vendor_id" in item and "device_id" in item, "unqualified ID scheme")
    if paired:
        require(item.get("id_scheme") == "pci", "non-PCI board ID")
        for name in ("subsystem_vendor_id", "subsystem_device_id"):
            require(0 < int(item[name], 16) < 65535, "invalid board ID")
    if item.get("id_scheme") == "pci":
        for name in ("vendor_id", "device_id"):
            require(0 < int(item[name], 16) < 65535, "invalid PCI ID")
    if "memory_bytes_from" in item:
        require(item.get("memory_bytes"), "memory source without amount")
    for key in ("cores_per_socket", "threads_available", "memory_bus_width_bits",
                "dedicated_memory_bytes"):
        require(key not in item or item[key] > 0, "unknown size or count must be omitted")
    if "cores_per_socket" in item:
        require(item.get("sockets"), "uniform topology without sockets")


def semantics(doc):
    system = doc.get("system", {})
    memory = system.get("memory", {})
    require(("installed_from" in memory) == ("installed_bytes" in memory),
            "incomplete installed capacity")
    require("installed_bytes" not in memory or memory["installed_bytes"] > 0,
            "invalid installed capacity")
    require("soc_from" not in system or system.get("soc"), "missing chip name")
    packages = set()
    for pkg in doc.get("packages", []):
        require(pkg["id"] not in packages, "duplicate package")
        packages.add(pkg["id"])
        for field in ("name", "kind"):
            require(field + "_from" not in pkg or pkg.get(field), "missing package fact")
    processors = {}
    for p in doc.get("processors", []):
        require(p["id"] not in processors, "duplicate processor")
        processors[p["id"]] = p
        require("package" not in p or p["package"] in packages, "dangling package")
        require(("name_backend" in p) == (p.get("name_from") == "backend"),
                "inconsistent name provenance")
        require("name_from" not in p or p.get("name"), "source without name")
        require("name_backend" not in p or p["name_backend"], "empty backend")
        facts(p)
    for device in doc["devices"]:
        facts(device.get("facts", {}))
        if "processor" in device:
            require(device["processor"] in processors, "dangling processor")
        else:
            require("link" not in device, "unassigned link")
        p = processors.get(device.get("processor"), {})
        for test in device["tests"]:
            for metric in test["metrics"] or [{}]:
                dims = {**test.get("dims", {}), **metric.get("dims", {})}
                if "cluster_from" in dims:
                    require("cluster" in dims, "placement without cluster")
                if "cluster" in dims:
                    require(dims.get("scope") == "core" and p.get("kind") == "cpu" and
                            0 <= dims["cluster"] < len(p.get("clusters", [])),
                            "invalid CPU cluster")


def negative_cases(validator):
    # Mutate a fresh copy for each failure. No invalid run enters the fixture glob.
    for name, change, expected in [
        ("provenance", lambda d: d["packages"][0].pop("kind"), ValidationError),
        ("provenance", lambda d: d["packages"][0].pop("name"), ValidationError),
        ("provenance", lambda d: d["processors"][0].update(name_from="os"), ValidationError),
        ("boards", lambda d: d["processors"][0].pop("id_scheme"), ValidationError),
        ("boards", lambda d: d["processors"][0].update(device_id="zz"), ValidationError),
        ("boards", lambda d: d["processors"][0].update(id_scheme="acpi"), ValidationError),
        ("boards", lambda d: d["processors"][0].update(subsystem_device_id="ffff"), ValueError),
        ("boards", lambda d: d["processors"][0].pop("vendor_id"), ValidationError),
        ("provenance", lambda d: d["processors"][0].pop("name"), ValidationError),
        ("provenance", lambda d: d["system"].pop("soc"), ValidationError),
        ("capacity", lambda d: d["system"]["memory"].pop("installed_from"), ValidationError),
        ("gpu_memory", lambda d: d["devices"][0]["facts"].pop("memory_bytes"), ValidationError),
        ("server", lambda d: d["processors"][0].pop("sockets"), ValidationError),
        ("server", lambda d: d["processors"][0].update(threads_available=0), ValidationError),
        ("server", lambda d: d["devices"][0]["tests"][0]["metrics"][0]["dims"].pop("cluster"), ValueError),
        ("skipped", lambda d: d["devices"][0]["tests"][0]["dims"].update(cluster=3), ValueError),
        ("boards", lambda d: d["processors"][0].pop("subsystem_device_id"), ValidationError),
        ("boards", lambda d: d["processors"][1].update(id="gpu0"), ValueError),
        ("server", lambda d: d["devices"][0].update(processor="ghost"), ValueError),
        ("server", lambda d: d["processors"][0].update(package="ghost"), ValueError),
        ("server", lambda d: d["devices"][0]["tests"][0]["metrics"][0]["dims"].update(cluster=2), ValueError),
        ("provenance", lambda d: d["processors"][0].pop("name_backend"), ValidationError),
        ("capacity", lambda d: d["system"]["memory"].update(installed_bytes="16 GB"), ValidationError),
    ]:
        doc = load(HERE / "format-v4" / "0" / (name + ".xpupeak.json"))
        change(doc)
        try:
            validator.validate(doc)
            semantics(doc)
        except expected:
            continue
        raise AssertionError(f"Invalid {name} accepted after {change}")


def main():
    schema = load(ROOT / "docs" / "format-v4.schema.json")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    spec = (ROOT / "docs" / "format-v4.md").read_text(encoding="utf-8")
    example = json.loads(spec.split("## Example\n", 1)[1].split("```json\n", 1)[1].split("```", 1)[0])
    validator.validate(example)
    semantics(example)
    runs = sorted((HERE / "format-v4").rglob("*.xpupeak.json"))
    require(runs, "no conformance fixtures")
    for path in runs:
        try:
            fixture_privacy(load(path))
        except ValueError as error:
            raise SystemExit(f"{path}: {error}") from error
    for example in ({"log": []}, {"system": {"serial": "example"}},
                    {"ext": ["0000:01:00.0"]}, {"ext": "C:/Users/example/driver"}):
        try:
            fixture_privacy(example)
        except ValueError:
            continue
        raise AssertionError("Unsafe fixture accepted")
    runs.extend(sorted((ROOT / "results").glob("*/*.json")))
    runs.extend(map(Path, sys.argv[1:]))
    for path in runs:
        doc = load(path)
        try:
            validator.validate(doc)
            semantics(doc)
        except (ValidationError, ValueError) as error:
            raise SystemExit(f"{path}: {error}") from error
    negative_cases(validator)
    print(f"Validated {len(runs)} runs and rejected all invalid cases.")


if __name__ == "__main__":
    main()
