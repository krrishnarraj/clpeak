---
title: Result format v4
---

# XpuPeak result format v4

> From XpuPeak 4.0.0 on, format 4 changes only by adding (*Compatibility*).
> What changed from v3 is listed at the end.

`xpupeak -o run.xpupeak.json` writes one JSON document describing one run. It
is the only format XpuPeak writes and the only one it reads back (`--compare`,
`--resume`, and the GUI's run history).

The document is a tree — **run → devices → tests → metrics** — which is the
shape the CLI prints and the GUI renders, so nothing has to regroup a flat
table and guess at what belonged together. Beside the tree it describes the
**hardware** the run happened on: the system, its packages and the processors
in them, which every device names. A device is one backend's view of a
processor, so the GPU that Metal, Vulkan and OpenCL each measured is one
processor with three devices. And every test and reading says what it
measured in words all backends share — a **family** and **dims** — so that
readings from different backends, devices and runs can be compared.

It also carries the run's **diagnostic stream** (`log`), so a file from a
machine nobody can reach explains its own numbers: with `--verbose` it holds
everything the terminal would have shown, scoped and timed, plus the device
inventory.

Everything here is produced by `src/common/run_document_writer.cpp` and modelled by
`include/common/run_document.h`; the words come from
`include/common/vocabulary.h`. The Dart side mirrors them in
`app/lib/src/model/`.

Every key below is marked with its class (*Compatibility*): **C** contract,
**I** informational, **D** diagnostic.

---

## Example

Abbreviated with illustrative values. The conformance suite validates this example.

```json
{
  "schema": "xpupeak/run",
  "format_version": 4,
  "format_minor": 0,
  "run_id": "6f1c2e8a-0d4b-4a59-9a77-3b1f0c2d9e10",
  "generator": { "name": "XpuPeak", "version": "4.0.0-40-gabc1234" },
  "generated_at": "2026-11-09T14:03:11Z",
  "duration_s": 148.24,

  "build": {
    "backends": [
      {"name": "Metal", "kind": "gpu"},
      {"name": "Vulkan", "kind": "gpu", "portable": true},
      {"name": "CPU", "kind": "cpu"},
      {"name": "ONNX", "kind": "ai", "portable": true}
    ],
    "config": "release"
  },

  "invocation": {
    "argv": ["xpupeak", "-o", "run.xpupeak.json"],
    "target_time_us": 500000, "target_time_us_ml_gpu": 1000000,
    "target_time_us_cpu": 2000000, "warmup": 2,
    "categories": ["compute", "bandwidth", "latency", "ai"],
    "standard": true
  },

  "system": {
    "form_factor": "laptop", "form_factor_from": "battery",
    "manufacturer": "Apple", "model": "MacBookPro18,3",
    "name": "MacBook Pro (14-inch, 2021)", "soc": "Apple M1 Pro", "soc_from": "property",
    "os": { "name": "macOS", "version": "27.2" }, "arch": "arm64",
    "memory_bytes": 34359738368
  },
  "conditions": { "power_source": "ac", "low_power_mode": false },
  "annotations": { "cooling": "stock" },

  "packages": [ { "id": "pkg0", "kind": "soc", "kind_from": "platform", "vendor": "apple",
                  "name": "Apple M1 Pro", "name_from": "system_soc" } ],
  "processors": [
    { "id": "cpu0", "kind": "cpu", "package": "pkg0", "vendor": "apple", "name": "Apple M1 Pro",
      "name_from": "host_cpu", "isa": "arm64", "cores": 10, "threads": 10, "sockets": 1, "cores_per_socket": 10,
      "clusters": [ { "kind": "performance", "cores": 8, "max_mhz": 3228 },
                    { "kind": "efficiency", "cores": 2, "max_mhz": 2064 } ],
      "engines": [ {"kind": "matrix", "name": "AMX", "scope": "cluster", "reached_by": "library"} ],
      "features": [ "neon", "fp16", "dotprod", "fhm" ] },
    { "id": "gpu0", "kind": "gpu", "package": "pkg0", "vendor": "apple", "name": "Apple M1 Pro",
      "name_from": "backend", "name_backend": "Metal", "memory_kind": "shared",
      "arch": "Apple7", "integrated": true, "compute_units": 16, "compute_unit": "core" },
    { "id": "npu0", "kind": "npu", "package": "pkg0", "vendor": "apple",
      "name": "Apple Neural Engine", "compute_units": 16 }
  ],
  "dim_keys": { "dtype": "identity", "isa": "variant", "scope": "identity", "simd_bits": "variant",
                "cluster": "variant", "cluster_from": "variant" },

  "backends": [
    {"name": "Metal", "status": "ran", "duration_s": 41.07},
    {"name": "Vulkan", "status": "not_selected"},
    {"name": "CPU", "status": "ran", "duration_s": 58.63},
    {"name": "ONNX", "status": "ran", "duration_s": 48.31}
  ],
  "devices": [
    {
      "backend": "Metal", "name": "Apple M1 Pro", "type": "gpu", "device_index": 0,
      "processor": "gpu0", "link": "registry",
      "software": { "api_version": "4" },
      "facts": { "vendor_id": "106b", "arch": "Apple7", "integrated": true, "compute_units": 16 },
      "evidence": {"registry": "9f2c41d0a7e3b5c8"},
      "properties": [ { "key": "Working set", "value": "21.3 GB" } ],
      "tests": [
        {
          "id": "matrix-compute", "title": "Matrix engine", "variant": "simdgroup_matrix",
          "benchmark": "matrix-compute", "revision": 2,
          "category": "compute", "shape": "heterogeneous", "axis": "data type",
          "direction": "higher_is_better", "quantity": "flops", "unit": "FLOPS",
          "description": "Matrix-multiply speed through the GPU's simdgroup matrices.",
          "duration_s": 3.42,
          "metrics": [
            { "id": "fp16", "dims": {"dtype": "fp16"}, "value": 4.1e12 },
            { "id": "bf16", "dims": {"dtype": "bf16"}, "status": "unsupported",
              "reason": "bf16 simdgroup matrices need M3 or newer" }
          ]
        }
      ]
    },
    {
      "backend": "CPU", "name": "Apple M1 Pro", "type": "cpu",
      "device_index": 0, "processor": "cpu0", "link": "host", "evidence": {"host": true},
      "tests": [
        {
          "id": "single-precision-compute", "title": "Single-precision compute",
          "variant": "NEON", "benchmark": "single-precision-compute",
          "dims": {"isa": "neon", "simd_bits": 128},
          "direction": "higher_is_better", "quantity": "flops", "unit": "FLOPS",
          "metrics": [
            { "id": "ST", "dims": {"scope": "core", "cluster": 0, "cluster_from": "inferred"}, "value": 1.03e11 },
            { "id": "MT", "value": 8.6e11 }
          ]
        }
      ]
    },
    {
      "backend": "ONNX", "name": "Apple Neural Engine", "type": "npu",
      "device_index": 0, "processor": "npu0", "link": "soc",
      "software": { "provider": "CoreMLExecutionProvider", "version": "1.31.0" },
      "tests": [
        {
          "id": "global-memory-bandwidth", "title": "Global memory bandwidth",
          "benchmark": "global-memory-bandwidth",
          "category": "bandwidth", "shape": "heterogeneous", "axis": "operation",
          "direction": "higher_is_better", "quantity": "bytes_per_second", "unit": "B/s",
          "dims": {"op": "read", "form": "fp16 matmul"},
          "description": "Main memory, read by a resident matrix-vector product: 54.8 GB/s over 128 MB to 512 MB.",
          "metrics": [ { "id": "read", "value": 5.48e10 } ]
        }
      ]
    }
  ],

  "log": [
    {"elapsed_s": 0.31, "level": "warning", "backend": "ONNX", "message": "ONNX: this onnxruntime build exposes CPU providers only"},
    {"elapsed_s": 4.2, "level": "debug", "backend": "Metal", "device": "Apple M1 Pro", "device_index": 0, "test": "global-memory-bandwidth", "message": "global-memory-bandwidth: working set 1024 MB"}
  ]
}
```

---

## Run

| key | class | meaning |
|---|---|---|
| `schema` | C | always `"xpupeak/run"` |
| `format_version` | C | `4`. A reader rejects any other value outright rather than half-parsing it |
| `format_minor` | C | the additive revision of format 4 the file was written in; absent means `0`. A reader accepts every minor (*Compatibility*) |
| `run_id` | C | a random UUID per run, kept across `--resume`, so one run uploaded twice is recognised as one. It identifies the run, not who ran it |
| `generator` | C | what wrote the file: `name`, which is `XpuPeak` (under either command name, `xpupeak` or `clpeak`), and `version`, the git-describe of the build that produced it |
| `generated_at` | C | ISO-8601 UTC: the moment the run **started**; `log[].elapsed_s` counts from it |
| `duration_s` | I | seconds the run spent running, the time it was held or paused at a reading included; for a resumed run, its parts summed — the time between them is not the run's |
| `cancelled` | C | present and `true` only for a run stopped part-way. **A cancelled run is a partial one** — without this flag every test it never reached would read as hardware that lacks the feature |
| `build` | C | what the binary is made of (below) |
| `invocation` | C | how XpuPeak was asked to run (below). Every number is sensitive to it |
| `system` | C | the machine (*System*) |
| `conditions` | C | what the machine was doing (*Conditions*) |
| `annotations` | C | what only a person knows about the run (*Annotations*) |
| `resumed` | C | present only for a run continued after its process ended part-way: one entry per part after the first (*Resumed runs*) |
| `packages`, `processors` | C | the hardware (*Hardware*) |
| `dim_keys` | C | every dim key the file's tests and readings use, with its class: `{"dtype": "identity", "width": "variant"}`. A reader takes the class of a key it does not know from here (*Measure keys*) |
| `backends` | C | what became of every backend in the build (*What each backend did*) |
| `devices` | C | one entry per benchmarked device |
| `ext` | — | experimental fields (*Compatibility*) |
| `inventory` | D | `--verbose` only: what `--list-devices` would have shown (*Inventory*) |
| `log` | D | the diagnostic stream, in order (*Log*). The warnings in it are usually the only record of *why* something is absent |

**`build`** lists every backend compiled into the binary, in run order, as
objects: `name` (as `devices[].backend` names it), `kind` — `gpu`, `cpu` or
`ai` (*Vocabulary*) — and `portable: true` for the layers that run on more
than one vendor's silicon (Vulkan, OpenCL, ONNX Runtime, WebGPU), and `sdk`,
the SDK the backend was built with, its name and version (`CUDA 13.0`,
`ROCm 6.4.1`, `DPC++ 2026.1`), for one built against an SDK rather than headers
alone: what a binary was compiled with is a fact of the build, not of any
device. The first question on a "backend X is missing" report is whether it
was ever there.
`config` is the CMake configuration it was built in, in lower case
(`release`, `relwithdebinfo`, `minsizerel`, `debug`), when the build stamped
it: a debug build's host-side work runs unoptimised, and a slow run from one
is not the device's fault. The Android app's release build is a
`relwithdebinfo` one.

**`invocation`**: `argv` (I) is the command line, the program by its file name
and every path as *Never recorded* writes it. `target_time_us`,
`target_time_us_ml_gpu` and `target_time_us_cpu` are the `--max-time-gpu`,
`--max-time-ml-gpu` and `--max-time-cpu` budgets in microseconds, and
`warmup` the warm-up count. `categories` lists the categories enabled;
`tests` is written only when the run was narrowed to specific tests, by their
flag names; `iters` only when pinned with `-i` (absent means each test was
calibrated to a time budget, which is the normal and comparable mode);
`verbose` only when `--verbose` was on — so an empty debug log reads as "was
not asked", not "nothing happened". `standard` is `true` for a run that used
this build's default budgets, warm-up and iterations and ran every category
and test: the run a leaderboard ranks. Choosing backends and devices
(`--cuda`, `--devices`) leaves a run standard; absent means not standard.

### What each backend did

`backends` holds one object per entry of `build.backends`, in the same order:
`name` (C), `status` (C), a word of its list, `reason` (I), a person's
words for it, where there are any, and `duration_s` (I), below. It is why a
backend has no devices in this run, which the hardware alone does not say:

| `status` | what it says |
|---|---|
| `ran` | it opened at least one device, so it is in `devices`. A device none of the run's tests apply to is there without tests, and a Benchmark its process crashed in is an `error` row |
| `no_runtime` | the library or the driver it runs on is not installed, or did not load: no ONNX Runtime, no Vulkan or OpenCL driver, an OS too old for Core ML's. It says nothing of the hardware |
| `no_device` | its runtime loaded, and gives no device the backend can use. HIP and SYCL answer the same where a GPU is there and its driver is not |
| `not_selected` | the backend flags or `--devices` left it out |
| `not_reached` | the run was cancelled before the backend opened a device. In a checkpoint, every backend still to come |
| `failed` | its runtime gave an error as it started, no device of it would open, or its process crashed where it could not go on. Readings it took before that stand in `devices` |

A backend the build does not have is not listed, and the run says nothing of
what it reaches. A resumed run's entry is its latest part's, and one with
devices from an earlier part is `ran`, or `failed` where it could not go on.

`duration_s` is the wall-clock seconds the run spent on the backend: starting
its process, loading its runtime and finding its devices included, as is a
process started again after a crash, and the time it was held or paused. A
resumed run's parts are summed. It is there for every backend the run started,
whatever its `status` — a runtime that took a minute to say it has no device
shows it — and absent for one it never started. It is more than its devices'
`duration_s` together, by what it spent outside every device — its runtime
starting, finding its devices; a device's is more than its tests' by what it
spent between them; and the run's is more than its backends' by what it spent
between those.

## System

The machine, not its owner. Everything is optional: what the platform cannot
answer is absent, and what would identify the unit or its owner is never read
(*Never recorded*).

| key | class | meaning |
|---|---|---|
| `form_factor` | C | `mobile`, `laptop`, `desktop` or `server`. Absent or legacy `form_factor_from: default` means unclassified |
| `form_factor_detail` | C | finer, when known: `phone` or `tablet` under mobile, `tablet` under laptop (a Windows slate), `embedded` under desktop |
| `form_factor_from` | C | what it was read from (below): `model`, `os`, `characteristics`, `battery`, `platform_role`, `chassis`, `device_tree`, or `default` when nothing spoke for it |
| `chassis_type` | C | the chassis type in the firmware's SMBIOS table, its number (below): finer than any form factor, since a mini PC, an all-in-one and a tower are each a `desktop`. On Linux and Windows, whatever the form factor was read from. Absent where the firmware gives none, or `1` (other) or `2` (unknown), which say nothing |
| `virtual` | C | `true` when the hardware that ran is not the system named: a virtual machine, an emulator or a simulator. The processors are then what the guest was shown |
| `translated` | C | `true` for a binary run under a translator: an x86 build under Rosetta or Prism, an ARM build under Android's native bridge |
| `manufacturer` | C | the system's maker as the OS spells it: `Apple`, `samsung`, DMI `sys_vendor` (`Dell Inc.`, `LENOVO`; a Mac's `Apple Inc.`, under Linux or Windows, is `Apple`). Where the product name is a placeholder (below), the board's maker |
| `brand` | C | the brand it is sold under, where it is not the maker's own name: Android's `ro.product.brand` (`Redmi` and `POCO` under `Xiaomi`) |
| `model` | C | the model id: `MacBookPro18,3`, `iPhone16,1`, `SM-S921B`, DMI `product_name` (`XPS 15 9530`, or Lenovo's machine type, `21DD`), a device-tree board's model ("Raspberry Pi 5 Model B Rev 1.0") |
| `codename` | C | the maker's name for the device: Android's `ro.product.device` (`e1s`) |
| `name` | C | the marketing name, **only as the OS gives it** ("MacBook Pro (14-inch, 2021)"): Apple silicon's device tree (Linux's names the chip as well, "MacBook Pro (14-inch, M1 Pro, 2021)"), Android's `ro.product.marketname` where the OEM sets one, and the product version Lenovo keeps its name in ("ThinkPad X1 Carbon Gen 10"). No table in the tool maps a model id to a name. A display shows the `system.name` annotation, else `name`, else `model`, else `board`, else `soc` |
| `family` | C | DMI `product_family` / SMBIOS `SystemFamily`: `XPS`, `ThinkPad X1 Carbon Gen 10` |
| `board` | C | the board (DMI `board_name`, SMBIOS `BaseBoardProduct`), wherever the firmware names it. Beside `model` it tells a PC built from parts from a product (below) |
| `soc` | C | the SoC: "Apple M1 Pro", Android's `ro.soc.manufacturer` + `ro.soc.model` ("QTI SM8650"), a device tree's maker and chip (`rockchip rk3588`, below); the CPU brand where there is no SoC name |
| `soc_manufacturer` | C | Chip maker separately supplied by Android or the device tree, in its own spelling. Independent of the product manufacturer. |
| `soc_from` | C | Source of `soc` when present. `property` for platform chip properties, `device_tree` for a Linux tree, `cpu_brand` for the fallback and `gpu_name` for the Apple GPU fallback. A maker alone cannot name a chip. |
| `soc_model` | C | the SoC's model apart from its maker, where the OS gives it so: Android's `ro.soc.model` (`SM8650`, `MT6878`), a device tree's chip (`rk3588`). Absent everywhere else, and where the property is empty or `unknown`: no name is taken apart to find one |
| `os` | C | `name`: `macOS`, `iOS`, `Android`, `Linux`, `Windows`, `Windows Server`. `version`, the user-visible release: `27.2`, `16`, Linux's `VERSION_ID` (`24.04`), `11 24H2`. `build`: `26B123`, `BP2A.250605.031`, `26100.2314`. `kernel`, the kernel's release where it is not the version (Darwin's, Linux's, Android's). On Linux `distribution`, os-release's `PRETTY_NAME` ("Ubuntu 24.04.1 LTS"), and `distribution_id`, its `ID` (`ubuntu`), which every release of the distribution has: what a reader groups by |
| `arch` | C | the binary's architecture: `arm64`, `x86_64` |
| `memory_bytes` | C | physical memory reported to the OS, used for resource budgeting |
| `memory` | C | installed capacity and memory configuration (below), including `installed_bytes`, `installed_from`, `type`, `speed_mts`, `channels`, `modules`, `width_bits` |
| `ext` | — | experimental fields |

**Where it comes from**, per OS:

| OS | identity | `soc` | form factor, and `form_factor_from` | `virtual`, `translated` |
|---|---|---|---|---|
| macOS | `Apple`; `hw.model`; IORegistry `IODeviceTree:/product` `product-name` (Apple silicon) | `product-soc-name`, else the CPU brand, but never a VM's `Apple processor` | an internal battery among IOKit's power sources: laptop, else desktop (`battery`) | `kern.hv_vmm_present`; `sysctl.proc_translated` |
| iOS | `Apple`; `hw.machine`, or `SIMULATOR_MODEL_IDENTIFIER` in the simulator; no name | the CPU brand; where the kernel has only `Apple processor`, which is any of them, the chip in Metal's name for the GPU ("Apple A17 Pro" of "Apple A17 Pro GPU") | mobile; `iPhone…` phone, `iPad…` tablet (`model`) | the simulator, whose hardware and kernel are the Mac's |
| Android | `ro.product.manufacturer`, `.brand`, `.model`, `.device`; `ro.product.marketname`, its partition copies, `ro.config.marketing_name`, `ro.vendor.oplus.market.name` | `ro.soc.manufacturer` + `ro.soc.model`, which is `soc_model` too | mobile; tablet where `ro.build.characteristics` says `tablet`, else phone, and no detail for a TV, a watch or a car (`characteristics`; `os` where the property is empty) | the emulator (`ro.kernel.qemu`, `ro.boot.qemu`, `ro.hardware` `ranchu` or `goldfish`); a kernel of another ISA than the binary's |
| Linux | DMI `sys_vendor`, `product_name`, `product_family`, `product_version`, `board_vendor`, `board_name`; on a board with no DMI, `/proc/device-tree/model`, made by the vendor its first `compatible` names. A Mac with Apple silicon has DMI from its boot loader, with macOS's model id, and its `name` from the device tree's `model`, without the `Apple` it starts with | an ARM or RISC-V machine's, in its device tree's `compatible` (below), except a VM's; else the CPU brand | DMI `chassis_type` (`chassis`), then ACPI's `pm_profile` (`platform_role`), then a battery under `/sys/class/power_supply` (`battery`), then a device-tree board (`device_tree`) | DMI vendor and product strings, `/sys/hypervisor`, the x86 `hypervisor` CPU flag, a `linux,dummy-virt` device tree; a kernel of another ISA than the binary's |
| Windows | SMBIOS through `HKLM\HARDWARE\DESCRIPTION\System\BIOS`: `SystemManufacturer`, `SystemProductName`, `SystemFamily`, `SystemVersion`, `BaseBoardManufacturer`, `BaseBoardProduct`; `chassis_type` from `GetSystemFirmwareTable`'s SMBIOS table, of which nothing else but `memory` is read | the CPU brand | `PowerDeterminePlatformRoleEx` (`platform_role`), then a battery (`GetSystemPowerStatus`, `battery`) | SMBIOS vendor and product strings — not the CPUID hypervisor bit, which virtualization-based security sets on bare metal; `IsWow64Process2` |

- **Chassis types**: 8, 9, 10, 14, 31, 32 → laptop; 17, 23, 25, 28, 29 →
  server; 3–7, 13, 15, 35, 36 → desktop; 30 → mobile, tablet; 33, 34 →
  desktop, embedded. Any other is no evidence.
- **Their names**, for a reader that shows or filters by `chassis_type`
  (SMBIOS, DMTF DSP0134): 3 desktop, 4 low-profile desktop, 5 pizza box,
  6 mini tower, 7 tower, 8 portable, 9 laptop, 10 notebook, 11 handheld,
  12 docking station, 13 all-in-one, 14 sub-notebook, 15 space-saving,
  16 lunch box, 17 main server chassis, 23 rack mount, 24 sealed-case PC,
  28 blade, 30 tablet, 31 convertible, 32 detachable, 33 IoT gateway,
  34 embedded PC, 35 mini PC, 36 stick PC; the rest are enclosures and parts
  of larger machines, and a later SMBIOS adds more. It is the maker's word, and
  many a mini PC says 3: a type narrows a form factor, and never overrules
  one.
- **Platform roles** (Windows', and Linux's `pm_profile`, which is the same
  ACPI field): desktop, workstation and appliance PC → desktop; mobile →
  laptop; slate → laptop, tablet; the server roles → server.
- **A device-tree board** with a battery is a laptop (an ARM Chromebook,
  Linux on a MacBook); one without is an embedded desktop (a Raspberry Pi, a
  Jetson).
- **A device tree's SoC** is in the root's `compatible`, a list of
  `maker,part` that runs from the board to the chip: `radxa,rock-5b`,
  `rockchip,rk3588`. The last entry's maker is the chip's. The SoC is that
  maker's first entry after the board's, the list's first, whose part has a
  digit and no dash, else the last entry. So it is `amlogic,a311d` of
  `khadas,vim3`, `amlogic,a311d`, `amlogic,g12b` (the family),
  `nvidia,tegra234` of `nvidia,p3737-0000+p3701-0000`, `nvidia,p3701-0000`
  (the module), `nvidia,tegra234`. `soc` is its maker and part with a space
  between, `soc_model` the part, both as the tree has them. A list of one
  entry names the board alone.
- **A Mac's SoC under Linux** has the name macOS has for it, which the device
  tree's `model` holds, and no `soc_model`: `Apple M1 Pro` of "Apple MacBook
  Pro (14-inch, M1 Pro, 2021)", not `apple t6000`. It is `Apple` and, of the
  words the brackets hold between their commas, the first to begin with a
  capital letter and a number, whole. The CPU's `name` is the same. Where no
  word does ("Apple iPad 6 (Wi-Fi)") it is as any other device tree's.
- **A placeholder** is what firmware writes where the OEM wrote nothing —
  "System Product Name", "System manufacturer", "To Be Filled By O.E.M.",
  "Default string", "Not Applicable" and their kind, or a string with no
  letter or digit in it. It is never recorded as a maker, model, family or
  board.
- **A PC built from parts** has no `model`, or has its board's name for one.
  What firmware writes as the product differs by the board's maker: a
  placeholder, the board's own name (`B550M Pro4`), or a number that name
  holds (`MS-7C91`, of the board `MAG B550 TOMAHAWK (MS-7C91)`). So a reader
  that lists systems takes a `desktop` whose `model` is absent, or is found in
  its `board` whatever the case of either, as built from parts and names it by
  the board. A laptop's board can have its model's name too, and is a product.

- **Installed RAM** is independent of OS-visible memory. Optional
  `memory.installed_bytes` totals the system memory devices when every
  populated slot has a valid size. A module that gives a volatile size counts
  that much, a logical non-volatile device too; one that gives none counts
  whole, unless it gives a non-volatile size or is such a device. What holds
  no RAM (a ROM or flash chip, a module that is all storage) counts neither
  here nor below. `memory.installed_from` gives the source, `smbios` or
  `udev`. Missing slots, ambiguous or incomplete tables, and a module that is
  partly storage and does not say how much of it is RAM, suppress both fields.
  Mixed or unknown RAM types can still give a total.
  The total never changes resource budgets or matching keys.
- **`memory`** says what the chip does not: the bandwidth of a CPU, an
  integrated GPU or an NPU is that of the machine's memory, and one chip
  reads twice as fast in one machine as in another. `type` is the kind of
  DRAM (*Vocabulary*); `speed_mts` the transfer rate it runs at in MT/s, not
  the modules' rating; `modules` how many memory devices are in, a soldered
  package one of them; `width_bits` one module's data width, without ECC's;
  `channels` how many channels the modules are on. With both, the bus is as a
  rule `channels` × `width_bits` wide. Each is absent where the firmware does not
  say or its modules do not agree, and all of them where it lists two kinds
  of memory. This concerns the configuration fields only. A separately verified installed capacity survives. A list that comes to under 32 bits in all is not the whole
  memory, and gives `type` and `speed_mts` alone.
  - **Windows** has it from the SMBIOS table's memory devices, and so has
    **Linux** as root; any other Linux user from what udev read there at boot
    (systemd 248 and later). **macOS** gives the `type` alone, on Apple
    silicon. **Android and iOS** give nothing, nor does a board with no
    SMBIOS.
  - A **channel** is counted only where a slot's name has the word
    (`P0 CHANNEL A`, `ChannelA-DIMM0`), as many boards' do; `DIMM_A1` is a
    channel on one board and a CPU on another. So a reader that finds
    `modules` and no `channels` knows only that there are no more channels
    than modules.
  - SMBIOS has no number of its own for LPDDR4X and LPDDR5X, which read
    `lpddr4` and `lpddr5` there. A virtual machine's memory is its
    hypervisor's word, or absent.

## Conditions

What the machine was doing, which changes every number. All C; each absent
when not known.

| key | meaning |
|---|---|
| `power_source` | `ac` or `battery`, as the run starts. macOS: what IOKit says it draws from. Windows: `GetSystemPowerStatus`. Linux: `/sys/class/power_supply` — an adapter online, else the battery's charging state; a machine with no battery at all runs on `ac`, but not a VM. iOS and Android: what the app passes in (`xpupeak_set_host_facts`), which Android reads natively too where SELinux shows it the supplies |
| `low_power_mode` | `true` or `false`: Low Power Mode on macOS and iOS, energy saver on Windows, battery saver on Android (from the app) |
| `power_profile` | the OS's own name for it. Windows: the power plan (`balanced`, `high-performance`, `power-saver`, `ultimate-performance`) and, under Balanced, the power-mode overlay instead (`best-power-efficiency`, `balanced`, `better-performance`, `best-performance`); a plan a user made reads `custom`, since its GUID is the install's own. Linux: `/sys/firmware/acpi/platform_profile` (`low-power`, `balanced`, `performance`, …) |
| `cpu_governor` | Linux and Android: each cpufreq policy's `scaling_governor`, each distinct one once, in policy order and joined by `,` (`schedutil`, or `schedutil,performance` where the clusters differ) |
| `thermal_start`, `thermal_end` | the OS's thermal state at the start and the end of the run, in its own words: Apple's `nominal`, `fair`, `serious`, `critical` (`NSProcessInfo`), Android's `none`, `light`, `moderate`, `severe`, `critical`, `emergency`, `shutdown` (`AThermal`). A desktop OS keeps no such state |

A resumed run keeps the conditions its first part started in; `thermal_end`
is the last part's.

## Annotations

Facts only a person knows, as a flat map of strings (C). The tool never fills
it, and it never overwrites a measured fact: a display may prefer an
annotation, a reader keeps both. Its writers are `--annotate key=value`
(repeatable; a key's later value replaces an earlier one, and a blank key or
value is refused), the app's Details editor, and a site that collects
results, at upload. Recommended keys:

| key | for |
|---|---|
| `system.name` | the marketing name the OS won't give, or a name for a custom desktop |
| `cooling` | `stock`, a cooler's model, `passive`, … |
| `power_limit` | a power or TDP limit set by hand |
| `overclock` | an overclock or undervolt |
| `memory` | the memory configuration: channels, speed, timings |
| `gpu_board` | the maker of a discrete GPU's board |
| `notes` | anything else |

Any other key is allowed; a reader shows what it does not know as written.

## Hardware

A **package** is one chip or card: an SoC, a CPU package, a discrete GPU. A
**processor** is one CPU, GPU or NPU in a package. Both are the linker's
answer (*Linking*), written before the file is saved. Ids are run-local and
deterministic for an unchanged inventory: a processor's is its kind and its place among
that kind's — `cpu0`, `gpu1`, `npu0`, `accelerator0` — counted over the host
package's processors first, then the rest; among each, the GPUs the OS lists
(below) in that list's order, then the others in order of first appearance in
run order. A changed inventory can renumber the GPUs. Packages are `pkg0`, the host's,
then one per processor outside it, in the same order. The host CPU processor
is always there, and so is each GPU the OS lists, whether or not a device ran
on it. A device that nothing links to another gets a processor of its own,
unless it is a GPU that could be one of those already there: then which one is
not known, and it names none (*Linking*).

`packages[]`, all C:

| key | meaning |
|---|---|
| `id` | `pkg0`, `pkg1`, … |
| `kind` | `soc` (the host CPU and whatever shares its package: an integrated GPU, an on-die NPU), `cpu` (a host CPU with nothing known to share its package), `discrete` (a card). The host's is the machine's, not the run's, wherever the system itself says it is an SoC (below). Absent for a package of its own whose processor no API says is integrated or not |
| `vendor` | a vendor (*Vocabulary*), when known: the host package's from `system.soc`'s first word where that is a vendor or one of its brands, else its CPU's |
| `name` | "Apple M1 Pro", "NVIDIA GeForce RTX 5060": the host package's is `system.soc` where there is one, else its CPU's; another's, its processor's |
| `ext` | experimental fields |

Optional provenance fields (C) describe the winning source. A package's
`kind_from` is `platform` for a known SoC, else `integrated` for inferred
sharing, `host_cpu` for a standalone host or `discrete` for an explicitly
separate card. Its `name_from` is `system_soc` (follow `system.soc_from`),
`host_cpu` or `processor`. A processor's `name_from` is `host_cpu`, `os`,
`backend`, `unit` or `placeholder`. Only `backend` carries `name_backend`,
the first backend supplying the winning API name. Omit a source when the
corresponding value is absent. Unknown sources confer no identity.

`processors[]`, all C. The facts are written on the processor itself, merged
from the most native backend that ran, in registry order: each field from the
first device that gives it, `vendor_id` and `device_id` together from the
first whose vendor id is a known PCI one, `revision_id` from the first with
those two that has one, a count together with what it counts. The host CPU's name and facts are the host's own, read from the OS,
CPUID and MIDR in every run, so they are the same whichever backends ran, and
never a device's: a CPU driver reports its own vendor (Intel's OpenCL runtime
on an AMD CPU). The OS's own facts of a GPU come after every device's: they
fill what no API gave. Each device keeps its own API's (`devices[].facts`), so
a consumer can merge them differently.

| key | meaning |
|---|---|
| `id` | `cpu0`, `gpu0`, `npu0` |
| `kind` | `cpu`, `gpu`, `npu` or `accelerator` |
| `package` | its package's `id` |
| `vendor`, `vendor_name` | the vendor (*Vocabulary*), and the vendor's own string |
| `name` | what its devices call it (below). Absent where nothing names it: a GPU no device reached, on Linux. The host CPU's is the OS's brand string for it, else CPUID's, else the cores its MIDRs name (`4x Cortex-A55 + 4x Cortex-A78`) |
| GPU and NPU facts | `vendor_id` and `device_id` (the API ids, lower-case hex — a model's ids, not a unit's), `revision_id` (the PCI revision, the same way, `0` included: `a1`, `c8`), `arch` (`sm_120`, `gfx1201`, `Apple7`), `integrated`, `compute_units` and `compute_unit` (what one is called: `SM`, `CU`, `Xe-core`, `core`), `clock_mhz`, `power_limit_w`, the ID namespace and subsystem pair, and memory facts including `memory_bytes` (below) |
| CPU facts | `isa` (`arm64`, `x86_64`), `cores`, `threads`, `sockets`, `cores_per_socket`, `threads_available` (a multi-socket CPU is one processor); `cpuid` (x86: `vendor`, `family`, `model`, `stepping`); `clusters[]` (`kind`, `cores`, `threads_per_core`, `max_mhz`, `microarch`, `midr`, `caches[]`); `caches[]` the whole processor shares (`level` — `l1d`, `l1i`, `l2`, `l3`, `slc` — `size_bytes` of one, `instances`, `line_bytes`); `engines[]`; `features[]`, one normalised list (`neon`, `dotprod`, `i8mm`, `avx512_vnni`, `amx_tile`, …) |
| `evidence` | a GPU's, where the OS lists it: the listing's identifiers, as a device's `evidence` has them (*Linking*) |
| `ext` | experimental fields |

**Host CPU scope.** `pkg0` is the logical host container. The CPU spans
all OS-visible sockets. `cores_per_socket` is the physical core count when
the observed topology identifies every socket and they agree. Omit it for
unknown or unequal layouts. `threads_available` counts logical CPUs allowed
by the observed affinity mask when known. A worker's view may differ from
the host. Neither count establishes how many workers a test used. A device
result measures the participating configuration. Never divide it by the
socket count to infer one socket's speed.

**The GPUs the OS lists** are part of the machine whichever backends ran, so
every run has them, as it has its CPU: one no device reached is a processor
with its ids and no readings. It is what the OS says without any compute or
graphics API:

| OS | the list, in its order | what it gives |
|---|---|---|
| Linux | `/sys/bus/pci/devices` of the display class (`03`), and AMD's processing accelerators (`12`), by address; one per slot, and no SR-IOV function | the PCI bus address, the ids and the revision. `integrated`: Intel's at `0000:00:02.0` outside a VM, and AMD's on the root bus outside one or in a slot with functions of AMD's CPU vendor id, `1022`; not: Intel's on another bus outside a VM, AMD's behind a bridge of `1002`, NVIDIA's beside an x86 CPU. No name. After them, the GPU of a Mac with Apple silicon, on no PCI bus: the render node whose device-tree `compatible` begins `apple,agx-`, integrated, with Apple's id, the SoC's name, and the core count its driver gives |
| Windows | DXCore's hardware adapters for Direct3D 11 (Windows 10 2004 and later), by vendor and device id | the LUID, the ids and the revision (not a Qualcomm GPU's, whose ids are ACPI's), the driver's name for it, `integrated` as DXCore has it outside a VM; a Qualcomm GPU is |
| macOS | IOKit's `IOAccelerator` entries, outside a VM, by vendor and device id | the registry ID, the name; on Apple silicon the core count (`gpu-core-count`), and it is integrated; on an Intel Mac the PCI ids and the revision, and Intel's is |
| Android, iOS | nothing: an app is told of the SoC's one GPU only by the APIs the backends use | |

Only GPUs of `amd`, `apple`, `intel`, `nvidia` and `qualcomm` are listed: a
server's management controller, a VM's display and a software renderer are
not, nor is any other GPU on no PCI bus (an ARM board's, on Linux).
`integrated` is left out where the OS's word does not settle it, as for an older AMD card.

**ID namespaces.** `id_scheme` qualifies the vendor/device pair together.
`pci` means PCI, `acpi` an ACPI pair, `khronos` a Khronos vendor ID
with driver-specific device ID, and `arm_gpu` an Arm GPU register ID under
its vendor. Omit the scheme when the API cannot establish it. Compare
device IDs only under the same scheme and vendor. Only PCI pairs can
carry `subsystem_vendor_id` and `subsystem_device_id`, two lower-case
hex values supplied together by the same adapter. They describe a board
variant and never identify an occurrence or enter a model key. Keep the
first selected pair and its scheme together. An exact match from the OS
can supply a missing scheme, revision and board information.

**`revision_id`** comes from this list alone, since no compute API gives it: a
GPU the OS does not list has none. AMD sells the cards cut from one chip under
one device id and a revision each — `744c` is the RX 7900 XTX at `c8`, the XT
at `cc` and the GRE at `ce` — so with it the three ids name the card, as AMD's
own table of them does (libdrm's `amdgpu.ids`), and an AMD card's model key
has it (*Model keys*). For another vendor's GPU it is the chip's stepping.

**GPU memory.** Optional facts on a view or merged processor (C).
`memory_kind` is `dedicated`, `shared` or `mixed` where the arrangement is
known. `memory_bytes_from` qualifies the existing `memory_bytes` amount,
`api_global` for an API's global memory or provider capacity, `local_heap`
for Vulkan's largest device-local heap or `dedicated` for explicitly
dedicated bytes. Keep the amount and its source together when merging.
`dedicated_memory_bytes` is the adapter's explicitly reported dedicated
capacity (DXCore or discrete AMD VRAM). Shared RAM, heaps, budgets and
allocation limits cannot supply it. `memory_type` is the reported
technology, e.g. `lpddr5` for shared Apple silicon memory, `gddr6` or
`hbm3`. `memory_bus_width_bits` is the external memory interface width
in bits, independent of a system module's data width. Omit unknown facts.
Only merge memory facts from compatible views of the same adapter.
The current writer reports technology from shared Apple silicon memory.
It leaves discrete VRAM technology absent. A reader cannot infer the
technology from a model, interface width or clock rate.

**`power_limit_w`** is the power a discrete GPU may draw, in watts, as the
run finds it. One model is sold at many: a laptop's maker sets it by the
cooling, and an owner can lower or raise it, so two runs of one `device_id` far
apart in compute may differ in this alone. It is a fact of the machine and never
in a model key. NVIDIA's is what its driver enforces (NVML), on Windows and
Linux; AMD's and Intel's their Linux drivers' cap (`power1_cap`,
`power1_max`). Absent for any other GPU, an integrated one included, whose
limit is the whole chip's.

**The host package's kind** is `soc` on a machine that is built on one by the
system's own account — Apple silicon, iOS, Android, Windows on Arm (not
Windows Server), and an ARM or RISC-V Linux machine its device tree describes
(a Raspberry Pi, a Jetson, an ARM laptop; not a VM's virtual board) — and on
any other where a device, or the OS's list of GPUs, puts an integrated
processor in the package. It is `cpu` otherwise: no integrated processor is
known, which is not that there is none. An NPU that no backend in the run
reached is not known, nor an integrated GPU the OS does not list or does not
call one.

**A processor's name** is chosen among its devices': the names an API gave,
else an NPU's unit name, else the plain word for its kind (*Device*). Of
those, the one most devices give, and on a tie the first in run order. The
OS's name for a GPU stands only where no API gives one. A
Mesa driver appends the codename it knows the chip by — `Intel(R) UHD
Graphics 630 (CFL GT2)`, `AMD Radeon RX 7900 XTX (RADV NAVI31)`, `NVIDIA
GeForce RTX 4090 (NVK AD102)` — and no other driver of the part does, so
that last parenthesis is dropped first, for a device whose `software` says it
runs on one of them (Intel's, `radv`, `NVK`, `Honeykrisp`), Vulkan's or a
WebGPU adapter over it, and for any other device there with the same name. One
GPU then has one name on every OS. The device keeps the name as its API gave
it.

**Engines.** A CPU's matrix engine is an engine of the CPU processor, not a
processor of its own: `kind: matrix`, a `name` (`AMX`, `SME`), a `scope` —
one per `core` (Intel's AMX) or one per `cluster` (Apple's AMX and M4's SME)
— and `reached_by`, `instructions` or `library` (Apple's AMX only through
Accelerate). Its readings are the CPU's `matrix-compute` and `gemm` readings;
a per-cluster engine's all-core number does not scale with cores.

**CPU facts** are the OS's and CPUID's word, for every CPU the OS has online,
and never a cache size XpuPeak measured: a level the OS lists without a size
has no `size_bytes`.

- A **cluster** is one kind of core: a MIDR and the OS's capacity and clock on
  Arm (a faster bin of one core is a cluster of its own), the PMU that claims
  the CPU on x86 (Intel's P- and E-cores), and the caches it reads; Apple's
  are its performance levels. They are listed fastest first, and `kind` goes
  by rank: `performance` down to `efficiency`, with `prime` above them on Arm
  and `low_power` below them on x86. A CPU of one kind of core has one
  cluster and no `kind`. Its `max_mhz` is the fastest of its cores', absent
  where the OS gives none (Apple silicon, Windows).
- A cache is its cluster's, counted in the cluster's `instances`, unless more
  than one kind of core, or every CPU, reads an instance of it: then it is in
  the processor's `caches[]`. So a Threadripper's four CCX L3s are its one
  cluster's, and a desktop Core's ring L3 is the processor's.
- `microarch` is what the MIDR names. x86 has none: `cpuid` is kept as it is,
  and naming a family and model is a reader's table, like a model id's name.
- `features` are the words of the CPU feature list (*Vocabulary*), as the
  running CPU and OS allow them, in the list's order.

## Device

A device is one backend's view of a processor. The processor says what the
hardware is (*Hardware*); the device says how the backend reaches it: its
`software`, and the extras only that backend has.

| key | class | meaning |
|---|---|---|
| `backend`, `platform`, `name`, `device_index` | C | its identity within the run (below) |
| `platform_index` | C | the platform's index, for a backend with platforms (OpenCL) |
| `type` | C | what the device is: `gpu`, `cpu`, `npu`, `accelerator` or `unknown`. An ML runtime's NPU is `npu`; `accelerator` is for every other device that is neither, Android's NNAPI among them |
| `processor` | C | the `id` of the processor it is a view of. Absent where the run has more than one it could be and nothing says which (*Linking*) |
| `link` | C | what linked it there (*Linking*); absent with `processor` |
| `software` | C | the software path its backend reaches it by (below) |
| `facts` | C | what its API reported, typed: the processor facts above, as far as the API goes, with `vendor_name` the vendor's own string as the API gives it (`NVIDIA Corporation`), or for an NPU whose API gives none, whose runtime reaches only one vendor's, that vendor's name (`Qualcomm`), or for a GPU whose `vendor_id` is its driver's (*Vocabulary*), the maker its name begins with (`Apple`). Absent where the API answers the device's name for it (wgpu-native on a Mali). A vendor id is the API's: Apple's OpenCL answers `1027f00`, a CPU driver its own maker's |
| `evidence` | C | the identity evidence that links it, never an identifier itself (*Linking*) |
| `properties` | C / I | the backend's own extras (below), `key` and `value` strings. The shape is contract; the content informational |
| `duration_s` | I | wall-clock seconds the device was open: its tests, and what its backend did on it between them — opening it, probing what it can run, building what its tests share — the time it was held or paused included; summed over reopens, and over the parts of a resumed run whose readings of it are kept. Its backend's `duration_s` is more, by what the backend spent outside every device |
| `tests` | C | the tests |
| `ext` | — | experimental fields |

`backend` / `platform` / `name` / `device_index` identify a device within the
run. `platform` is written only for a backend with platforms -- OpenCL, whose
platforms tell its devices on one processor apart (`Intel(R) OpenCL` and
`Portable Computing Language` on one CPU) -- and absent means the backend's
name. `device_index` is the backend's own numbering -- the one
`--list-devices` prints and `--devices` takes -- and runs consecutively
across an OpenCL backend's platforms. All three strings are
whitespace-trimmed: drivers pad them (Intel's OpenCL runtime returns its CPU
name with five trailing spaces), and padding in an identity is two names for
one device the day a driver changes how much of it there is. The index is
part of that identity because a name is not unique — MoltenVK exposes one GPU
twice, and a multi-GPU box has N identical cards; without it their readings
fold into one block and every test ends up with two of everything.
`software.driver` is deliberately **not** identity, so a baseline stays
comparable across a driver update.

**A `name` is the hardware's**, never the runtime's, the provider's or the
accelerator's: those are `software`. It is what the device's API calls the
hardware (`Qualcomm(R) Adreno(TM) X1-45 GPU`, as ONNX Runtime's hardware
device and Windows describe it; `Apple M1 Pro`, the `MTLDevice` Core ML
names). An NPU its API does not name has its vendor's unit name, one whichever
runtime reached it: `Apple Neural Engine`, `Qualcomm Hexagon NPU`,
`MediaTek APU`, `Google Tensor TPU`, `Samsung Exynos NPU`, `Intel NPU`,
`AMD XDNA NPU`. Any other device its API does not name has the plain word for
its kind: `GPU`, `CPU`, `NPU`, `Accelerator` -- but a GPU that only the OS
could identify has the OS's name for it (*Linking*, LiteRT on Windows). Those four words are
**placeholders**, which name no hardware, and so are `NPU Compute Accelerator
Device`, AMD's Windows driver's name for every XDNA NPU, and `Apple CPU`,
`Linux CPU`, `Windows CPU` and `Unknown CPU`, the host CPU's where nothing
says what it is. So devices of one backend on
one processor share a name — every ONNX Runtime provider on one GPU has the
GPU's — and what tells them apart is `software` and the index.

**`software`**, all C and each key optional, is the path from the backend to
the hardware, in the order a device line reads it (*Showing a device*):

| key | meaning |
|---|---|
| `api_version` | the version of the backend's API the device is reached at: Vulkan's `apiVersion` (`1.4.351`), OpenCL's `CL_DEVICE_VERSION` number (`3.0`), CUDA's driver API (`13.0`), the HIP runtime's (`6.4`), the newest Metal GPU family the device supports (`4`) |
| `implementation` | the implementation of the API under the backend, where it names one: WebGPU's `wgpu-native` (absent where the API names none, as `webgpu.h` names Dawn), a Vulkan driver's name (`KosmicKrisp`, `MoltenVK`, `llvmpipe`, `NVIDIA`). Never OpenCL's platform, which `platform` holds |
| `version` | the implementation's version (wgpu-native's, where its build was stamped with one), or an ML runtime's own where the runtime is the implementation (ONNX Runtime's; LiteRT and Core ML report none) |
| `native_api` | the API a layered implementation runs on, a word of its list (*Vocabulary*): KosmicKrisp and MoltenVK on `metal`, Dozen on `d3d12`, wgpu-native on `vulkan`, `metal`, `d3d12` or `opengles`, a SYCL device on `level_zero`, `opencl`, `cuda`, `hip` or `native_cpu`, LiteRT's GPU accelerator on `opencl`, `metal` or `webgpu` |
| `provider` | ONNX Runtime's execution provider: `CoreMLExecutionProvider` |
| `accelerator` | where an ML runtime ran it: Core ML's compute device (`neural_engine`, `gpu`, `cpu`), LiteRT's accelerator (`npu`, `gpu`, `cpu`), OpenVINO's `device_type` |
| `driver` | the vendor software's version, in its own spelling: NVIDIA's `615.71.09`, Mesa's `26.0.8`, PoCL's `6.0+debian`, a plugin provider's own. Absent where the OS is the driver (Metal, Core ML: `system.os` holds the release), for LiteRT, and for a provider ONNX Runtime has built in |

**`properties`** are what only that backend has and what explains one of
its numbers: CPU's usable cores where fewer than all, Metal's working set,
ROCm's wave size, oneAPI's sub-group sizes, OpenCL's largest allocation,
Core ML's newest model spec. A property never holds what a typed field holds
(`type`, `facts`, `software`), a path or an identifier; its key is in
sentence case and its value carries its unit.

### Linking

Each backend passes, with each device, what its API says about who the
device is, and what it says about the hardware (`facts`). Before the file is
saved, the tool merges the devices that are views of one processor, by these
rules and no others. Each GPU the OS lists (*Hardware*) takes part as a view
no backend has, with its identifiers and facts; it is never a device.

- **Host.** Every device that executes on the CPU is the host CPU: the CPU
  backend, llvmpipe and lavapipe, PoCL, Intel's CPU runtime, oneAPI's CPU
  device, and the CPU paths of ONNX Runtime, LiteRT and Core ML — every
  device with `host: true` or of type `cpu`.
- **Strong.** An equal UUID, LUID, PCI bus address or Metal registry ID
  merges. UUIDs are compared verbatim and only ever add a link: NVIDIA's
  CUDA, Vulkan and OpenCL report one scheme, other vendors' APIs each their
  own, so two different UUIDs say nothing. The PCI bus address is what links
  a discrete part across vendors' APIs, the LUID a Windows adapter, the
  registry ID an Apple GPU (Metal, and Core ML's GPU device, which names the
  same `MTLDevice`).
- **SoC.** An ML runtime's NPU (the Neural Engine, Hexagon, XDNA, Intel's
  NPU, LiteRT's vendor dispatch libraries) is the SoC's NPU: all of them are
  one processor unless evidence distinguishes them, including two devices
  listed through the same backend, provider and native API. An Android GPU delegate,
  and the GPU Qualcomm's QNN provider runs on, is the SoC's GPU: it joins the
  sole compatible integrated GPU, stays unassigned when multiple candidates
  exist, or has its own processor when none is seen. If distinguishable
  delegates both claim the same sole adapter, neither takes it by order.
  For SoC NPUs and for GPU delegates without an adapter, a view without a
  universal identifier that could belong to any of several distinguishable
  peers remains unassigned. Android's NNAPI runs somewhere on the SoC and names no one unit: an
  `accelerator` of its own, on the SoC.
- **Sole.** The views of one vendor's GPU (NPU, accelerator) that nothing
  else links merge when the run shows only one: neither a backend nor the OS
  lists two of that
  kind and vendor (two of its devices the rules above joined are one), and nothing says two of them are different devices — two
  vendors, two device IDs under one vendor ID in the same namespace (one GPU can be numbered
  twice: Windows gives an Adreno DXGI's `4d4f4351` ids beside Vulkan's
  `5143` ones), one integrated and one not, two different LUIDs, PCI bus
  addresses or registry IDs, or one backend listing both over one API and provider. A backend that lists a GPU once per API under it (WebGPU's
  D3D12 and Vulkan adapters, oneAPI's Level Zero and OpenCL devices: their
  `software.native_api`), or once per provider (ONNX Runtime's:
  `software.provider`), says nothing of how many GPUs there are.
  LiteRT's WebGPU accelerator names no adapter but logs the vendor of the
  one it selected (`facts.vendor_name`), so it joins that vendor's one GPU
  this way. On Windows, where that leaves two GPUs or more, the tool gives the
  accelerator weights of a known size and asks the OS on which GPU this process
  then holds them: that GPU's LUID is the device's evidence, and the strong
  rule links it. A GPU whose vendor is unknown and that nothing identifies — the
  platform's default GPU (LiteRT's Metal accelerator), a runtime that names
  none — joins the one GPU the run and the OS's list show, on the same terms:
  where the OS lists two, it joins neither though the run reached only one.
  Never one of several.
- **Nothing else merges.** Apart from the ambiguous SoC views above, a device left alone is a processor of its own,
  except a GPU's that is not known to be another GPU: one with no LUID, PCI
  bus address or registry ID, and off the SoC, where some GPU that is better
  identified — by one of those or the OS's list before a vendor alone, and
  that before nothing — is not shown to be a different device by the terms
  above. It is a view of one of the machine's GPUs, and which is not known: it
  has no `processor` and no `link`, and no processor is added for it, since
  `processors[]` would then hold a GPU the machine does not have.

A processor is in the host package when it is the host CPU, is on the SoC by
the rules above, or is integrated (`facts.integrated`); otherwise it is a
package of its own, `discrete` when its API says it is not integrated.

`link` says how a device came to its processor: the first of `uuid`, `luid`,
`pci_bus` and `registry` it shares with another device there, or with the
OS's listing of the processor (`processors[].evidence`); `host` or `soc` for a
device with that evidence; `sole` for one the sole rule joined, to a device or
to a GPU the OS lists, and for the device it joined; `own` for a processor of
its own, which nothing says is one the OS lists.

`evidence` keeps what the linker saw, so that better rules can re-link an old
file: a token per strong identifier (`uuid`, `luid`, `pci_bus`, `registry`),
and the weaker evidence as it is — `host: true`, `soc: "npu"`, `"gpu"` or
`"accelerator"`, `default_gpu: true`. **The tokens are HMACs under a key made
per run**, which the result never holds (only the checkpoint does, for a
resume): the first 64 bits of HMAC-SHA256 over the evidence key's name, a zero
byte and the identifier in its one written form (a UUID as 32 lower-case hex
digits, a LUID and a registry ID as 16, a PCI bus address as `0000:01:00.0`),
as 16 hex digits. Two devices in one file can be seen to share an identifier;
nothing correlates across files, and the raw values never leave the process
— they are made into tokens as each device opens, so a checkpoint holds
tokens too. A key a newer build adds to `evidence` with a string value is a
token.

Every decision is a `debug` line on the log under `--verbose` — `hardware:
vulkan:0 (Apple M1 Pro) -> gpu0 by sole` — and so is every device a rule
left apart that it might have joined, with the reason (`litert:0 not linked:
its GPU is not named (Vulkan lists 2 GPUs)`), and every device on no processor,
with the GPUs it could be. Each GPU the OS lists has a line
too, by its ids or its name: `hardware: the OS's 8086:3e92 (integrated) ->
gpu0, which no device reached`. No line holds an identifier:
what a library relays has its identifiers replaced by their tokens (*Log*).

## Test

| key | class | meaning |
|---|---|---|
| `id` | C | the family's name, as its flag spells it (`gemm`, `half-precision-compute`), and a facet after a dot where one device has two tests of one family that measure different quantities (`transformer-block.decode`, *Families*). The same on every backend and machine |
| `title` | I | the family's title (*Families*), and a facet's word after a comma ("Transformer block, decode") |
| `variant` | C | how the family was reached, where it is reached through a mechanism: the CPU's ISA (`AVX2+FMA`), a matrix interface (`MFMA`, `cooperative matrix`), a library (`cuBLASLt`, `MPS`). A GPU's vector families and the ML runtimes have none. Two variants of one test are two tests; their key is `id@variant` |
| `benchmark` | C | the family the test measures, by its flag name (below) |
| `revision` | C | the test's methodology version; absent means `1` (below) |
| `dims` | C | the coordinates every reading of the test shares (below) |
| `category` | C | the family's (*Families*): `compute` \| `bandwidth` \| `latency` \| `ai` \| `unknown` |
| `shape` | C | `homogeneous` \| `heterogeneous` — see below |
| `axis` | I | what varies across the readings (see below). Optional |
| `direction` | C | `higher_is_better` \| `lower_is_better` |
| `quantity`, `unit` | C | see *Units* |
| `description` | I | what the test measures, in plain language |
| `duration_s` | I | wall-clock seconds the test was open, the time it was held or paused at a reading included; summed over reopens, and over the parts of a resumed run whose readings of it are kept. A test that took forty seconds against a half-second budget is its own diagnosis |
| `sessions` | I | the ML sessions built while the test was open, and the seconds building them took (below); only on a device that builds them |
| `metrics` | C | the readings |
| `ext` | — | experimental fields |

### `sessions` — what was not measuring

An ML runtime (ONNX Runtime, Core ML, LiteRT) builds a session before it
can time one: it writes the model, compiles it for the device and loads it.
On an NPU that can take longer than everything else in the test: a
transformer block's prompt on Snapdragon X's NPU was open 2831 s, 2716 s of
them in one compile. `sessions` says so on the test, summed over reopens
like `duration_s`, of which `build_s` is a part. Such a test might read:

```jsonc
"duration_s": 2831.2,
"sessions": {"build_s": 2744.0, "built": 9, "refused": 1, "overran": 1}
```

| key | meaning |
|---|---|
| `build_s` | seconds spent building while the test was open: every build made, a failed one included |
| `built` | builds a session came back from |
| `failed` | builds made that gave no session; absent means 0 |
| `refused` | builds predicted to take longer than the cap on one build, and not made: that size was not measured; absent means 0 |
| `overran` | builds made that took longer than the cap anyway (built or failed): a ladder keeps that size's reading and stops there; absent means 0 |

Only a device whose backend builds sessions writes it, and only on a test
that made or refused a build; it is absent everywhere else, never 0. A build
made while no test was open — a provider's probe of what it can run, before
its first test — is in no test's. It is not a measurement: no measure key,
best or comparison reads it.

### `benchmark` — the family

A test is named by what it measures, the same way on every backend: its
family. `benchmark` is the `--<test>` flag that selects it, and the test's
`id`, `title` and `category` are the family's (*Families*). The vendor
matmul is `gemm` on every backend — `gemm@cuBLASLt`, `gemm@hipBLASLt`,
`gemm@MPS` through a library, `gemm` through an ML runtime, whose runtime is
the device's `backend` — and the backend and the mechanism are the device's
and the `variant`, never the id. Every test has a family. It is stamped where
the backend admits the Benchmark, with no call site saying so
(`Peak::admit`, `include/common/peak.h`), and the family table under
*Vocabulary* gives each one's title, category, method and data type.

`benchmark` stays beside the `id`, though they are one string for most
tests: a measure key reads `benchmark`, and an id may carry a facet. A test
holds the readings of one family.

### `dims` — what a reading measured

A reading's coordinates, from a fixed vocabulary (*Vocabulary*):
`{"dtype": "fp16", "acc": "fp16"}`, `{"level": "l1", "scope": "core"}`. A
test's `dims` hold what all its readings share — a vector test's data type, a
CPU test's ISA — and a reading's own add to them and win over them. A value
is a string or a whole number, and stays so.

A result writes them in one form, so that a measure key can be read off the
file alone: **no dim is written at its default** (an absent key means its
default, and a present one never is), keys are in order, and a test holds
the dims every one of its readings has, each reading the rest. With the classes `dim_keys`
declares, that is all a reader needs (*Measure keys*). A checkpoint keeps
the dims as the backend authored them (*The checkpoint*).

Every key has one fixed class:

- **Identity** keys must match for two readings to be comparable: the data
  type, the accumulator, a cache level, a direction.
- **Variant** keys are implementation choices, and the best reading is taken
  over them: a vector width, an ISA, a library, a race's winner.

Where one word means both it is two keys: a GEMM's `problem_size` is variant,
a transformer block's `context` identity. An identity key's default is what
its absence means (`sparsity` dense, `scope` the whole device, `acc` the
usual accumulator); a key without one is not applicable where absent, and
keyed wherever present. A key a reader does not know is identity: it never
merges what it does not understand.

**The measure key** of a reading is its family, its quantity, and its
identity dims that differ from their defaults, sorted:
`matrix-compute|flops|dtype=fp16`. Two readings with the same key — and the
same test `revision`, where both come from one backend's test — are
comparable across backends, devices and runs, and the best of a key on one
processor is that processor's peak for it. Peaks, best-of-backend views and
headlines are derived from the readings by the consumer, never stored in the
file (*Compatibility*). The `shape` still says how to present a test; the
dims say how to compare its readings.

Readings carry their dims as they are emitted.

### `revision`

A test's methodology version, absent meaning `1`: every test is at 1 in
4.0.0. It goes up when a later release moves the test's numbers for a reason
other than the hardware: a kernel fix (a chain a compiler had folded, which
read 4× high), a counting rule, a different problem size, a new identity dim
on its readings. Readings of two revisions of one test are not compared, and
a ranking takes the newest.

### `shape` — the one thing that cannot be inferred

- **`homogeneous`** — the readings are interchangeable variants of one
  measurement: vector widths `x1` / `x2` / `x4`, int8 dot-product chain depths, a CPU
  kernel at one thread and at all of them, or a test with a single reading. The
  best of them *is* the test's answer, so a presenter may collapse the test to
  that number.

- **`heterogeneous`** — each reading is its own measurement: cuBLASLt's nine
  datatypes, `memory-latency`'s L1/L2/L3/DRAM, transfer's h2d vs d2h.
  There is no single answer, and picking the largest reading invents one.

Nothing else in the document determines it. `attention@MPSGraph` has one
reading and is homogeneous; `gemm@MPS` has three and is not; both are TFLOPS.
The same id even differs by backend — a GPU's `global-memory-bandwidth` is a
vector-width sweep, the CPU's is read/copy/triad. So it is authored in the backend, at the
`beginTest()` call site, next to the description.

`heterogeneous` is the default, which means an unclassified test is verbose
rather than wrong.

### `axis` — what varies

A short noun phrase, shown by the GUI as the header over a heterogeneous test's
readings and by `--describe` as "Readings vary by …". The vocabulary in use:

| | |
|---|---|
| what the instruction is fed | `data type` · `format` · `weight format` · `model format` · `pixel format` |
| how much work is in flight | `vector width` · `chains in flight` · `threads` · `contention` |
| where the data is | `cache level` · `memory level` · `direction` |
| what is being done | `operation` |

It is optional, and left empty where no single noun covers the readings —
kernel-launch latency measures a one-way cost and a full round trip, and an
invented word for that pair would read worse than none.

## Metric

| key | class | meaning |
|---|---|---|
| `id` | C | stable slug within the test (`fp8_e4m3`, `DRAM x8`); never reused for another measurement |
| `label` | I | display form; **omitted when it equals `id`**, which is the usual case |
| `dims` | C | the reading's coordinates, over its test's |
| `value` | C | the reading, in the test's `unit`: always a finite number. Present exactly when the reading succeeded; a measurement that came out NaN or infinite is an `error` reading instead. A reader takes a reading without one as not measured, whatever its `status` says: one it does not know, or none, reads as `error` |
| `status` | C | `unsupported` (the hardware, driver or runtime cannot, or its answer shows the reading would not be what it is named for) \| `skipped` (XpuPeak chose not to run it, past a time bound of its own) \| `error` (it ran and failed). **Omitted for a successful reading** — every row of a healthy file is `ok`, so spelling it out on each would be noise |
| `reason` | I | why, for a non-`ok` reading |
| `description` | I | what this one reading means |
| `unit`, `quantity` | C | present only when this reading overrides its test's |
| `direction` | C | present only when this reading overrides its test's |
| `ext` | — | experimental fields |

The unit override is what lets one heterogeneous test hold both TFLOPS and
TOPS readings, instead of being split into the `-fp` / `-int` twins that v2
emitted purely so the unit string could differ.  It is set on skipped
readings too: an unsupported int8 row still has to say it would have been ops
and not flops, or it reads as its test's unit and claims something false. So
are a skipped reading's dims: they say which measurement is missing.

## Vocabulary

The words the format uses, from `include/common/vocabulary.h`. Every list is
append-only (*Compatibility*): a value's string never changes and is never
reused, and a reader shows a value it does not know as written.

### Data types

| kind | values |
|---|---|
| float | `fp64`, `fp32`, `tf32`, `fp16`, `bf16`, `fp8_e4m3`, `fp8_e5m2`, `fp8_e4m3fnuz`, `fp8_e5m2fnuz`, `fp6_e3m2`, `fp6_e2m3`, `fp4_e2m1` |
| block-scaled | `mxfp8_e4m3`, `mxfp8_e5m2`, `mxfp6_e3m2`, `mxfp6_e2m3`, `mxfp4`, `nvfp4` |
| integer | `int64`, `int32`, `int24`, `int16`, `int8`, `int4`, `uint64`, `uint16`, `uint8`, `uint4`, `uint32` |

A block-scaled format is a value of its own: an MX or NV block carries its
scales, so `mxfp4` is not `fp4_e2m1` with a dim. A mixed format is described
with dims — `weights`, `acc`, `quant`, `sparsity` — never with a value
of its own. The **usual accumulator** of a type is `fp64` for fp64, `fp32`
for every other float, `int64` for the 64-bit integers and `int32` for the
rest.

**A rate's data type is a claim about its answer**: `int8` means the result
is what int8 arithmetic gives, never which circuit gave it. A kernel of
XpuPeak's own is named for the type it is written in. A vendor's library and
an ML runtime pick the kernel themselves, so XpuPeak has them multiply
operands whose product tells the arithmetics apart, and publishes by the
answer:

- **An integer type, and any format an ML runtime takes quantized on both
  sides** (`int8_qdq`, `int16x8`, its fp8 and fp4 rows, `nvfp4`), has a rate
  only where that answer is exactly the format's. Where it is not, or could
  not be checked, the reading is `unsupported` and its `reason` says which.
  A unit may round the parts of a deep sum on the way: where the answer is
  exact only up to a depth, the rate comes from layers no wider than that.
  An x86 CPU without VNNI adds pairs of int8 products in 16 bits, which
  saturates on full-range values: that is integer arithmetic, and its rate
  stays.
- **Any other float type** has a rate unless XpuPeak finds it refuted: by an
  answer that shows operands of another width, by a host CPU with no
  arithmetic in the type, or by the runtime's own profile saying the multiply
  ran wider. An ML runtime's fp32 multiplied in something narrower is kept,
  as `precision: reduced`.
- **What no answer shows is not claimed.** Under an fp32 total, operands in
  fp16 or bf16, and a library's in fp8 or `mxfp4`, give the same bits whether
  they were multiplied at their own width or widened first. Such a reading
  claims its operands and its running total (`acc`), and its description says
  no more.
- **A weight-only format** (`int8_weight`, `int4_weight`) asks for float
  arithmetic over narrow weights, and a kernel may run it in integers. The
  quantity of its `transformer-block.prefill` says which: `ops` where the
  kernel was shown to multiply integers, else `flops`.

Two readings make no such claim. A format's `numeric-error` is what asking
for the format costs, whatever ran, and stands where its rate was not proven. A
`transformer-block.decode` is named for the format its bytes are stored in,
whatever multiplied them.

A dot product's or a matrix multiply's 8-bit integer inputs are `int8`
whatever their signs, and so is their 32-bit accumulator: x86's VPDPBUSD
(unsigned × signed), Arm's SDOT (signed × signed), a GPU's DP4a and a matrix
engine's s8 × u8 tile are each processor's int8 path, so their rows share a
key and the faster is the peak; the reading's id says which signs ran. The
`uint` types are for an operation whose speed depends on the sign, such as
a 64-bit integer divide.

### Dim keys

| key | class | value | default | meaning |
|---|---|---|---|---|
| `dtype` | identity | a data type | the family's (below) | the type the operation computes on: its inputs' (*Data types* says what a reading claims by it) |
| `weights` | identity | a data type | the reading's `dtype` | the stored weights' type, where it is not the activations' |
| `acc` | identity | a data type | the family's rule (below) | the type the running total is carried in, not one a partial sum was rounded to on the way. Where a library or an ML runtime picks the kernel it is what the answer shows, a total kept in 16 bits being `fp16`, or `bf16` for bf16 operands; one that could not be read stays as it was asked for, and the description says so |
| `sparsity` | identity | `dense`, `2:4` | `dense` | structured sparsity |
| `scope` | identity | `core`, `device` | `device` | how much of the processor ran it: one thread on one core, or all of it |
| `level` | identity | `l1`, `l2`, `l3`, `slc`, `dram` | — | where the data lived |
| `pattern` | identity | `random`, `linear`, `page_stride`, `predictable` | `random` | the access pattern; `page_stride` puts every read on another page, `predictable` is a branch the CPU guesses right |
| `in_flight` | identity | a number | `1` | independent accesses in flight at once |
| `op` | identity | `read`, `write`, `copy`, `triad`, `fdiv`, `fsqrt`, `dispatch`, `roundtrip`, `mispredict` | — | the operation |
| `direction` | identity | `h2d`, `d2h`, `roundtrip` | — | which way the data moved between the host and the device |
| `memory` | identity | `pinned`, `pageable` | — | the host memory a transfer used |
| `pixel_format` | identity | `rgba32f`, `rgba16f`, `rgba8`, `r32f` | — | an image's texel format |
| `phase` | identity | `prefill`, `decode` | — | a transformer block's phase |
| `context` | identity | tokens | — | a prefill's sequence length, a decode's KV-cache length |
| `contention` | identity | `none`, `all` | `none` | whether every other thread competed for the same data |
| `precision` | identity | `full`, `reduced` | `full` | whether the arithmetic was as wide as `dtype` says. `reduced`: an ML runtime was given fp32 and multiplied it in a narrower type, which its answer shows (NVIDIA's TF32 through ONNX Runtime, an NPU that runs fp32 in 16 bits). It is no fp32 reading, so it has a key of its own |
| `quant` | variant | `none`, `qdq`, `lut`, `block`, `channel` | — | how quantized weights are scaled: quantize-dequantize pairs, a lookup table, a scale per block, a scale per output channel. Variant, so a format's readings compare across runtimes that scale it differently, and the best is taken over them |
| `width` | variant | a number | — | vector width, in elements |
| `chains` | variant | a number | — | independent dependency chains in flight |
| `isa` | variant | `scalar`, `sse2`, `ssse3`, `sse4_2`, `avx`, `avx2`, `avx512`, `avx10`, `amx`, `neon`, `sve`, `sve2`, `sme`, `sme2` | — | the instruction set a CPU kernel was written in |
| `simd_bits` | variant | a number | — | vector register width in bits: 128, 256, 512, or the SVE or SME vector length |
| `impl` | variant | `cublaslt`, `hipblaslt`, `rocblas`, `rocwmma`, `onemkl`, `mps`, `mpsgraph`, `accelerate`, `bnns` | — | the library that ran it |
| `form` | variant | text | — | a spelling of the same work: a race's winner, a layout, a graph form |
| `tile` | variant | text | — | a matrix tile or instruction shape |
| `problem_size` | variant | a number | — | a GEMM's edge, where a test sweeps sizes |
| `cluster_from` | variant | `pinned`, `inferred` | — | With a core reading's cluster only. A successful worker affinity request, or an inference from scheduling on Apple. Missing or inferred evidence cannot verify a core-specific score. After an affinity failure the CPU backend omits placement for that worker for the rest of the pool's lifetime. |
| `cluster` | variant | a number | — | the kind of core a `scope: core` reading ran on: its place in the CPU's `clusters[]`, from 0, the fastest. Absent on a CPU of one kind of core, and where the OS would not say or not keep the thread there. XpuPeak runs one-core readings on the fastest core it may use, which on a phone need not be the fastest there is. Apple silicon pins no thread, and a lone busy one gets a performance core: `0` |

How today's labels map, for example: a GPU's single-precision `x4` →
`{width: 4}`, its fp32 the family's; mixed precision's `x2` → `{width: 2}`,
with the family's fp16 and fp32 accumulator; the int8 dot product's `x4` →
`{chains: 4}` (independent chains, in Vulkan and OpenCL alike), but
OpenCL's integer-compute `x8` → `{width: 8}` on an int32 test;
`fp16 acc_fp16` → `{dtype: fp16, acc: fp16}`; `fp8_e4m3 2:4` →
`{dtype: fp8_e4m3, sparsity: "2:4"}`; `nvfp4` → `{dtype: nvfp4}`;
`int8_weight` → `{dtype: fp16, weights: int8, quant: block}` (ONNX's
blocks of 32; Core ML's is `quant: channel`, and LiteRT's, dynamic-range
quantization, `{dtype: fp32, weights: int8, quant: channel}`, or `dtype:
fp16` on a GPU it runs in fp16); `int8_weight acc_fp16` → the same with `acc:
fp16`, where the kernel multiplied floats and kept their total in 16 bits;
Core ML's
lookup-table weights → `int4_weight` `{dtype: fp16, weights: int4, quant:
lut}`, the same key as its blocked int4; `int8_qdq` → `{dtype: int8,
quant: qdq}`; `int16x8` → `{dtype: int16, weights: int8, quant: qdq}`;
the LiteRT GPU's `fp16 acc_fp16` → `{dtype: fp16, acc: fp16}`, against its
`fp16` with the usual fp32 accumulator; an ONNX `fp32` a CUDA provider multiplied in TF32 → `fp32 reduced`
`{dtype: fp32, precision: reduced}`; an ML convolution's `fp16`, won by
the 1×1 shape → `{dtype: fp16, form: conv1x1}`; `ST` → `{scope: core}`;
`fp64 fdiv MT` → `{dtype: fp64, op: fdiv}`; `DRAM x8` → `{level: dram,
in_flight: 8}`; the decode test's `fp16` → `{dtype: fp16, phase: decode,
context: 2048}`; an ML runtime's launch latency `roundtrip` → `{op:
roundtrip, form: trivial_op}`.

### Families

A family is a Benchmark, by its flag name. Its method is how it measures:
`vector` (ALU throughput in registers), `matrix` (a matrix engine through
intrinsics), `library` (a vendor's tuned library), `graph` (a model through
an ML runtime), `memory` or `latency`. A family of one
data type gives its readings' `dtype` default. `acc` defaults by the
family's rule: a vector family computes in its own type (an fp16 FMA
accumulates in fp16), and every other family accumulates in the type's usual
accumulator — except where the table says otherwise.

| family — the test id | title | category | method | dtype | acc |
|---|---|---|---|---|---|
| `single-precision-compute` | Single-precision compute | compute | vector | fp32 | its own type |
| `half-precision-compute` | Half-precision compute | compute | vector | fp16 | its own type |
| `double-precision-compute` | Double-precision compute | compute | vector | fp64 | its own type |
| `mixed-precision-compute` | Mixed-precision compute | compute | vector | fp16 | fp32 |
| `bfloat16-compute` | BF16 compute | compute | vector | bf16 | its own type |
| `fp8-dot-product-compute` | FP8 dot-product compute | compute | vector | — | usual |
| `integer-compute` | Integer compute | compute | vector | int32 | its own type |
| `integer-compute-fast` | 24-bit integer compute | compute | vector | int24 | its own type |
| `integer-compute-short` | 16-bit integer compute | compute | vector | int16 | its own type |
| `int16-dot-product-compute` | INT16 dot-product compute | compute | vector | int16 | usual |
| `integer-compute-char` | 8-bit integer compute | compute | vector | int8 | its own type |
| `int8-dot-product-compute` | INT8 dot-product compute | compute | vector | int8 | usual |
| `divide-sqrt-compute` | Divide and square-root compute | compute | vector | — | its own type |
| `integer-divide-compute` | Integer divide compute | compute | vector | uint64 | its own type |
| `matrix-compute` | Matrix engine | compute | matrix | — | usual |
| `gemm` | Matrix multiply | compute | library | — | usual |
| `attention` | Attention | compute | library | — | usual |
| `convolution` | Convolution | compute | graph | — | usual |
| `numeric-error` | Numeric error | compute | graph | — | usual |
| `global-memory-bandwidth` | Global memory bandwidth | bandwidth | memory | — | — |
| `local-memory-bandwidth` | Local memory bandwidth | bandwidth | memory | — | — |
| `image-memory-bandwidth` | Image memory bandwidth | bandwidth | memory | — | — |
| `transfer-bandwidth` | Transfer bandwidth | bandwidth | memory | — | — |
| `cache-bandwidth` | Cache bandwidth | bandwidth | memory | — | — |
| `texture-sample` | Texture sample rate | bandwidth | memory | — | — |
| `kernel-launch-latency` | Kernel launch latency | latency | latency | — | — |
| `memory-latency` | Memory latency | latency | latency | — | — |
| `atomics` | Atomic latency | latency | latency | — | — |
| `branch-penalty` | Branch mispredict penalty | latency | latency | — | — |
| `transformer-block` | Transformer block | ai | graph | — | usual |

Each family's category is the category its flag is listed under in
`xpupeak --help`. A title may be reworded; a family's name never changes
once 4.0.0 ships.

**Facets.** Where one device has two tests of one family that measure
different quantities, a facet sets them apart, after a dot in the id and
after a comma in the title. The transformer block is the one family with
facets: `transformer-block.prefill` (FLOPS and OPS) and `.decode` (B/s) —
"Transformer block, prefill" and "…, decode". A prefill pass and a decode
token are fixed work, which the test's description states, so a presenter
that wants a duration divides. A prefill row in FLOPS counts every matmul's
multiplies and adds; one in OPS counts its integer projections alone, since
attention stays in floating point in every format.
Two tests of one family that measure the same quantity through two
mechanisms are its variants instead: `gemm@rocBLAS` and `gemm@hipBLASLt`.

### Hardware and system

| list | values |
|---|---|
| processor kind, device `type` | `cpu`, `gpu`, `npu`, `accelerator` (and `unknown` for a device) |
| package kind | `soc`, `cpu`, `discrete` |
| `link` | `uuid`, `luid`, `pci_bus`, `registry`, `host`, `soc`, `sole`, `own` |
| cluster kind | `prime`, `performance`, `efficiency`, `low_power` |
| cache level | `l1d`, `l1i`, `l2`, `l3`, `slc` |
| engine | `kind`: `matrix`; `scope`: `core`, `cluster`; `reached_by`: `instructions`, `library` |
| CPU feature | x86: `sse2`, `ssse3`, `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `avx512f`, `avx512bw`, `avx512vl`, `avx512dq`, `avx512_vnni`, `avx512_bf16`, `avx512_fp16`, `avx_vnni`, `avx_vnni_int8`, `avx_vnni_int16`, `avx10`, `avx10_2`, `amx_tile`, `amx_int8`, `amx_bf16`, `amx_fp16`, `amx_fp8`; Arm: `neon`, `fp16`, `fhm`, `dotprod`, `bf16`, `i8mm`, `sve`, `sve2`, `sme`, `sme2`, `sme_f64f64`, `sme_i16i64`, `fp8dot4`. One word per capability on every OS; x86 words follow the Linux kernel's flags, Arm's are the FEAT_ names in lower case (`neon` for AdvSIMD) |
| form factor | `mobile`, `laptop`, `desktop`, `server` |
| form factor detail | `phone`, `tablet`, `embedded` |
| `memory.type` | `ddr`, `ddr2`, `ddr3`, `ddr4`, `ddr5`, `lpddr`, `lpddr2`, `lpddr3`, `lpddr4`, `lpddr4x`, `lpddr5`, `lpddr5x`, `hbm`, `hbm2`, `hbm3` |
| `form_factor_from` | `model`, `os`, `characteristics`, `battery`, `platform_role`, `chassis`, `device_tree`, `default` |
| power source | `ac`, `battery` |
| backend status | `ran`, `no_runtime`, `no_device`, `not_selected`, `not_reached`, `failed` |
| backend kind | `gpu` (CUDA, ROCm, Metal, oneAPI, Vulkan, OpenCL, WebGPU), `cpu` (CPU), `ai` (CoreML, LiteRT, ONNX); `portable`: Vulkan, OpenCL, ONNX, WebGPU |
| `software.native_api` | `vulkan`, `metal`, `d3d12`, `d3d11`, `opengl`, `opengles`, `opencl`, `level_zero`, `cuda`, `hip`, `webgpu`, `native_cpu` |

**Vendors**, with the ids an API's vendor id maps from — PCI ids, and the
ids Khronos assigns above 0xFFFF to vendors with none — and a CPU's CPUID
vendor string or ARM MIDR implementer. Mesa's and PoCL's say who wrote the
driver, which answers them for hardware with no PCI vendor (10005 for an
`Apple M1 Pro (G13S B1)`), so they count only where no string names a vendor.
Where there is no id, a vendor is read
from the first word of a vendor's string, a CPU's name or `system.soc`: the
vendor's own (`Intel(R) Core(TM) …`, `NVIDIA Corporation`), or a brand or
initials only it uses — `Snapdragon` and `QTI` are `qualcomm`, `Dimensity`
and `Helio` `mediatek`, `Exynos` `samsung`, `Tensor` `google`, `Kirin` and
`HiSilicon` `huawei`, `Spreadtrum` `unisoc` — or the prefix Linux's device
trees have for it: `brcm` `broadcom`, `qcom` `qualcomm`, `fsl` `nxp`, `sprd`
`unisoc`, `mrvl` `marvell`, `atmel` `microchip`, `xlnx` `amd`. The vendors
with neither an id nor a CPU's below are makers of SoCs, known by name alone.

| vendor | PCI / Khronos ids | CPU |
|---|---|---|
| `amd` | 1002, 1022 | `AuthenticAMD` |
| `apple` | 106b | MIDR 0x61 |
| `arm` | 13b5 | MIDR 0x41 |
| `google` | 1ae0 | |
| `imagination` | 1010 | |
| `intel` | 8086, 8087 | `GenuineIntel`, MIDR 0x69 |
| `mediatek` | 14c3 | |
| `nvidia` | 10de | MIDR 0x4e |
| `qualcomm` | 5143, 17cb, 4d4f4351 | MIDR 0x51 |
| `samsung` | 144d | MIDR 0x53 |
| `microsoft` | 1414 | MIDR 0x6d |
| `broadcom` | 14e4 | MIDR 0x42 |
| `huawei` | 19e5 | MIDR 0x48 |
| `mesa` | 10005 | |
| `pocl` | 10006 | |
| `ampere` | | MIDR 0xc0 |
| `hygon` | | `HygonGenuine` |
| `zhaoxin` | | `  Shanghai  `, `CentaurHauls` |
| `fujitsu` | | MIDR 0x46 |
| `marvell` | | MIDR 0x43, 0x56 |
| `allwinner`, `amlogic`, `cix`, `microchip`, `nxp`, `realtek`, `renesas`, `rockchip`, `sophgo`, `spacemit`, `st`, `starfive`, `thead`, `ti`, `unisoc`, `xiaomi` | | |

## Units

A reading is stored **in SI** — `FLOP/s`, `byte/s`, `s`, `Texel/s`, `ppm` —
with the unit that explains it:

```jsonc
"quantity": "flops",   // what is measured
"unit": "FLOPS"        // display symbol, ready to print
```

Values are already SI so the presenters pick `G/T/P` or `µ/n` via the SI
ladder. Units never change: a value stays SI, and `quantity` names what it
counts.

`quantity` is one of `flops`, `ops`, `bytes_per_second`, `seconds`,
`items_per_second`, `ratio`, `count`, `unknown`. The last three have no SI
ladder to slide along, so a presenter prints them exactly as measured.

The table mapping XpuPeak's internal unit tokens (`flops`, `bps`, `s`, `ppm`,
…) to these fields is `src/common/units.cpp`; a token missing from it passes
through as its own symbol with `quantity: "unknown"`, so a new unit
appears correctly in the output before anyone adds it there.

## Log

Everything XpuPeak had to say outside a reading, in emission order — the
terminal transcript, as data (D). One JSON object per line in the
pretty-printed file, so it reads and greps like a transcript while the rest
of the document keeps one key per line;
`jq -r '.log[] | "\(.elapsed_s) [\(.level)] \(.message)"' run.xpupeak.json`
reproduces what the CLI printed.

| key | meaning |
|---|---|
| `elapsed_s` | seconds since the run started (`generated_at`) — across the gap of a resumed run too. Where the run stalled is visible from the gaps |
| `level` | `error` \| `warning` \| `info` \| `debug` |
| `source` | the library a message was relayed from: `onnxruntime` (its logger), `vulkan` (a `VK_EXT_debug_utils` messenger), `opencl` (the context's error callback), `webgpu` (the device's uncaptured-error and device-lost callbacks), `console` (output captured off stdout/stderr around a call that prints), `app` (what the app running it says: that it left the screen or came back, that the run was paused or resumed -- a run holds at its next reading meanwhile), `android` (how the OS says the process ended; sidecar only, see below). **Absent for XpuPeak's own messages** |
| `backend`, `device`, `device_index`, `test` | the scope the line fired in — `test` is the test's key (`id@variant`), joinable to `tests[]`. Each is absent when no such scope was open: a message between two backends carries none |
| `message` | the text. Embedded newlines are kept — a compiler's build log is its line structure. A relayed message (one with a `source`) has every identifier in it — a PCI bus address, a UUID, a LUID or registry ID after its name — replaced by its token, `<pci_bus 7e05b9d1c2a84f36>`, the one the device's `evidence` holds (*Linking*): a runtime's own log names the devices it found. Every message, XpuPeak's own included, has its paths written as *Never recorded* says |

What each level means, and when it is in the file:

| level | what | recorded |
|---|---|---|
| `error` | something failed that was expected to work: a driver init, a kernel build (the build log is the message), a runtime call | always |
| `warning` | why something is absent or partial: a library not found, a device that would not init, a provider that declined a graph | always |
| `info` | a fact worth keeping, not worth printing | always |
| `debug` | the trace a maintainer reads when a number looks wrong: working-set sizes, calibration decisions, chain comparisons, tile choices, the runtimes' own narration | `--verbose` only |

Every run also records where it is: an `info` line as each backend, device
and test starts (`Backend: …`, `Device 0: …`, the test's title). Under
`--verbose` the readings join them, one line each as the terminal showed them,
so the log is the run's transcript. (The sidecar below always has them.)

The CLI prints its own warnings and errors inline with the results and
everything else to stderr under `--verbose`; the GUI shows warnings and errors
at the foot of a run's results and folds the rest beneath them. The file has
it all regardless.

Only `debug` is capped: past 64 MiB of debug text the log drops further
`debug` entries, with a `warning` where it starts and a final one saying how
many. `info`, `warning` and `error` are never dropped. Console captures record
the first 200 lines of a call and count the rest.

### The run-log sidecar

With `-o`, every entry is also appended — and flushed — to a sidecar as it
happens (D): the output path with `.json` swapped for `.log`
(`run.xpupeak.json` → `run.xpupeak.log`), one JSON object per line under a
header line naming the run:

```jsonc
{"schema": "xpupeak/run-log", "format_version": 4, "format_minor": 0, "run_id": "…", "generator": {"name": "XpuPeak", "version": "…"}, "generated_at": "…", "build": {…}, "invocation": {…}, "system": {…}}
{"elapsed_s": 0.31, "level": "warning", "backend": "ONNX", "message": "…"}
…
```

The document is written when the run ends. A native crash inside a driver —
the case `--verbose` exists for — means it never is, and the sidecar is then
the only record of the run; its last line is usually where. It is removed once
the document has been saved, so one that outlives its run is the record of a
run the process died in. The GUI adopts one it finds on its next launch and
offers it for export, and beside its checkpoint (below) to continue the run.
A resumed run goes on writing the same sidecar.

Being that record, the sidecar is not the document's `log` line for line. It
carries every reading as an `info` line with or without `--verbose`, since a
run that dies leaves no `devices` to hold them, and it caps `debug` on its own
at 128 MiB, again with a `warning` where it starts dropping, so the minutes
before a late crash are still in it.

On Android the app adds one line of its own to such a sidecar on its next
launch: an `error` with `source: "android"`, after everything the run
recorded, saying how Android recorded the process's end — `LOW_MEMORY`,
`SIGNALED`, `CRASH_NATIVE`, `ANR` and the rest of `ApplicationExitInfo`'s
reasons, with the signal, whether the app was in the foreground and its
memory at the time — followed, for a native crash, by the tombstone's
signal, abort message, crashing thread's backtrace and the process's last
log lines. Its `elapsed_s` is when the process ended.

### The checkpoint

With `-o`, a run also keeps what it has finished beside the output (D): the
path with `.json` swapped for `.partial.json` (`run.xpupeak.json` →
`run.xpupeak.partial.json`). It is this document as far as the run has got —
the meta, the hardware, and the devices with every Benchmark finished so far
(one `--<test>` flag's worth of tests on a device) — without `log` or
`inventory`, which the sidecar holds; on one line, with `"schema":
"xpupeak/run-partial"`, a `progress` object, and `evidence_key`, the run's key
for linking evidence, which a resumed run needs so that its devices' tokens
match the part before's, and which no result holds:

```jsonc
{"schema": "xpupeak/run-partial", "format_version": 4, …, "progress": {
  "backends_done": ["Vulkan", "OpenCL"],
  "devices": [{"backend": "CPU", "device_index": 0, "benchmarks_done": ["single-precision-compute", …],
               "held_tests": ["integer-compute@NEON"]}]},
 "evidence_key": "…", "devices": [ … ]}
```

`backends_done` names the backends finished whole, and `devices` the devices
of the one in flight: each `done`, or with the Benchmarks finished on it by
their flag names. It is rewritten whole, through a rename, as each Benchmark,
device and backend finishes, and when the run is about to wait between two
readings — held while the app is off screen or paused, or cooling — since a
phone may end an app it holds. Then the devices also carry the tests of the
Benchmark in flight with the readings they have, and `held_tests` names them
by key (`id` or `id@variant`). It is removed with the sidecar once the
document is saved, so one left behind is a run that did not finish — or one
that was cancelled, which keeps it beside the document it saved. It is not a
result — `--compare` refuses it — and `--resume` continues the run from it.

## Resumed runs

A run whose process ended part-way — a phone closed the app off screen, the
user swiped it away, a driver crashed it — or that was cancelled can be
continued: `xpupeak --resume run.xpupeak.json` (or `run.xpupeak.partial.json`)
runs, with the options the run started with, only what its checkpoint does
not hold. The Benchmark the run was in when it stopped runs again
from its start, or with `--skip-crashed`, for a crash that would repeat, is
recorded in its place as an `error` reading `crashed` instead. Where the run
stopped while held, the readings its `held_tests` had are kept, and the
Benchmark run again adds only the ones they lack. Only the build
that started a run continues it, on the OS it started on: every field of
`system.os` the same, so a kernel or OS build update between parts refuses
the resume.

The parts end in one document under the same name and the same `run_id`.
`generated_at` is the first part's start, `log[].elapsed_s` goes on counting
from it across the gap, and `duration_s` is the time spent running, the parts
summed, as are a backend's, a device's and a test's. The `log` holds the parts in order, each later one starting with an
`info` line `resumed the run started at …`. And `resumed` holds one entry per
part after the first (C):

| key | meaning |
|---|---|
| `at` | ISO-8601 UTC: when the part started |
| `elapsed_s` | the same moment on the log's clock |
| `after` | why the part before ended, when that is known: Android's record of the process's end, or `cancelled`; else that the system restarted before this part, where it did, which may be the cause or not |
| `from` | the first test the part measured: `backend`, `device`, `device_index`, and `test`, the test's key |
| `skipped` | `--skip-crashed` only: where the part before died, recorded and not run again |

Tests are in run order, so everything from `from` on was measured in that
part — at another time, and maybe at another temperature, than the tests
before it.

## Inventory

`--verbose` only (D). The `backends` array of the device catalog, exactly as
the GUI's run screen and `--list-devices` see it, taken before the run: every
backend compiled in (`name`, `flag`), whether it was `available` and if not
its `reason`, for one that lists no device the `status` a run would give it
(*What each backend did*), its `warnings` (what the listing says of an available backend
in any case: a plugin library that did not register, a runtime switch
waiting for the next launch), any `notes` from enumeration (a provider the
runtime names but nothing here can run), and in `devices` every device it
saw — including the ones a `--devices` list left out. It is the evidence for
"my NPU is not listed", which is a debugging question; in the CLI it costs an
enumeration pass, which is why it is not on by default.

**A listed device is a run's device without its tests**, written by the
one writer of a device (`include/common/run_document.h`,
`writeDeviceJson()`): `backend`, `name`, `type`, `device_index`, and
`platform` and `platform_index` for a backend with platforms; `processor`
and `link`; `software`, `facts` and `properties` -- the description the
backend gives the same device when it runs it. A backend's devices are
listed flat, each naming its own platform. A listed device has no
`evidence`: a listing's tokens are made under a key of its process's and are
never written.

**The listing's hardware.** `--list-devices` and the GUI's catalog link the
devices they list as a run links its own (*Linking*): each backend's
enumeration reports, for every device, the type, facts and identity its run
gives that device's `beginDevice()`, so a listing names the processors and
packages a run of the same backends, seeing the same devices, writes —
`gpu0` in the listing is the GPU `--devices gpu0` runs, and is `gpu0` in that
run's file. `--list-devices` prints the system, then the host CPU and each
processor a device reaches as *Showing a device* shows one -- its label and
facts line -- and under it the devices that reach it, each its
`backend:index` token, its line and its driver. The catalog holds the same
hardware beside `backends`, as `system`, `packages` and `processors` in the
shapes of *System* and *Hardware*, a GPU no device reaches included and none
with `evidence`, and each of its devices names its `processor`. A listing's
identity tokens are made under a key of the listing process's own and are
never written; the catalog holds
the linker's answer only. A run's `inventory` is the `backends` array as
enumerated, so its devices name no `processor`: the run's own devices name
theirs.

## Showing a device

How XpuPeak shows a processor and a device, in the CLI and in the app alike:
`include/common/device_text.h` and `app/lib/src/model/device_text.dart`,
which give the same words. A reader may show a run differently; these are
the views XpuPeak's own screens and listings hold to (I). They read typed
fields only, so every backend's devices read alike.

The processor says what the hardware is, once: its units, clock, memory,
integrated or discrete, arch, ISA, clusters and engines. A device row says
how a backend reaches it -- the API and its version, the implementation, the
API that runs on, the ML runtime's provider or accelerator, the driver --
and never repeats the hardware: an M1 Pro's twelve devices are three
processors.

**Numbers.** A clock in GHz to one decimal, a memory in GB (of 2^30 bytes) to
one decimal and in whole MB below 1 GB, each rounded half up in its last
place (2450 MHz is `2.5 GHz`); a count in words, `s` added for more than one
(`1 core`, `30 SMs`, `32 threads`).

### A processor

Its **label** is its kind (`CPU`, `GPU`, `NPU`, `Accelerator`, or a newer
build's word as written) and its units: a CPU's `cores`, any other's
`compute_units` by `compute_unit` (`unit` where none is named) -- `CPU · 10
cores`, `GPU · 30 SMs`, `NPU · 16 cores`. Its title is its `name`. Its
**facts line** holds each of these that is known, in order, joined by ` · `,
and never the units again:

| kind | facts line |
|---|---|
| `cpu` | its clusters as counts and letters -- `X` prime, `P` performance, `E` efficiency, `LP` low power, any other kind its word (`8P + 2E`), when more than one cluster has a kind; `threads` where not `cores`; `sockets` where more than one; the fastest cluster's `max_mhz`, else `clock_mhz`; `isa`; each engine's `name` (`AMX`); `system.memory_bytes` |
| `gpu` | `integrated` or `discrete`; `arch`; `clock_mhz`; `dedicated_memory_bytes` when known, else `memory_bytes` of a discrete GPU |
| any other | `arch`; `clock_mhz` |

then `in <package name>` where the package's name is not the processor's.
The M1 Pro's: `CPU · 10 cores`, `8P + 2E · arm64 · AMX · 32.0 GB`; `GPU · 16
cores`, `integrated · Apple7`; `NPU · 16 cores`, `in Apple M1 Pro`. An RTX
5060's: `GPU · 30 SMs`, `discrete · sm_120 · 2.5 GHz · 8.0 GB`.

### A device

Its **line** is what a list shows after its `backend:index` token or its
backend's name: these parts, each where it says something, joined by ` · `:

| part | from |
|---|---|
| API | the backend's API -- `Vulkan`, `OpenCL`, `CUDA`, `HIP` (ROCm), `Metal`, `SYCL` (oneAPI), `WebGPU`; none for the CPU backend and the ML runtimes -- and `software.api_version` |
| Platform | `platform`, for a backend with platforms |
| Implementation | `software.implementation`, else an ML runtime's own name (`ONNX Runtime`, `Core ML`, `LiteRT`) where `software.version` is its; then `software.version` |
| Provider | `software.provider`, its `ExecutionProvider` suffix dropped, and `provider`; for ONNX then `software.driver`, a plugin provider's own version (`QNN provider 2.8.0`) |
| Accelerator | `software.accelerator`: `Neural Engine`, `NPU`, `GPU`, `CPU`, else as written |

`software.native_api` follows what runs on it, as `on <API>`: the
implementation, else the accelerator, else the backend's API, which it then
shows even without a version (`SYCL on Level Zero`). Its names are `Vulkan`,
`Metal`, `Direct3D 12`, `Direct3D 11`, `OpenGL`, `OpenGL ES`, `OpenCL`, `Level
Zero`, `CUDA`, `HIP`, `WebGPU` and `native CPU`, and any other word as
written. A line never holds the name, the hardware, the driver -- but an
ONNX Runtime plugin provider's version, which its Provider part holds -- or
the extras. Devices of one backend on one processor whose lines read alike get
`#<device_index>` as one more part (MoltenVK's twin of one GPU). A list with
room adds the driver: the CLI listing as its last column.

A list of one backend's devices by name — the app's device chips — gives each
its `name`, and after it its line where another in the list has that name
(`GPU · ONNX Runtime 1.31.0 · CUDA provider`), then `#<device_index>` where
the lines read alike too.

| backend | a device's line | driver |
|---|---|---|
| CPU | *(none)* | |
| OpenCL | `OpenCL 3.0 · Portable Computing Language` | `6.0+debian` |
| Vulkan | `Vulkan 1.4.359 · KosmicKrisp on Metal` | `26.2.99` |
| WebGPU | `wgpu-native 29.0.1.1 on Vulkan` | `615.71.09` |
| CUDA | `CUDA 13.0` | `615.71.09` |
| ROCm | `HIP 6.4` | |
| Metal | `Metal 4` | |
| oneAPI | `SYCL on Level Zero` | `1.6.33578` |
| ONNX | `ONNX Runtime 1.31.0 · CoreML provider` | |
| ONNX, a plugin provider | `ONNX Runtime 1.30.1 · QNN provider 2.8.0` | |
| Core ML | `Neural Engine` | |
| LiteRT | `GPU on OpenCL` | |

**One device in focus** -- the app's device card, the CLI's run header --
shows these rows, each where known, in this order:

| row | from |
|---|---|
| Hardware | the processor's units and facts line; with no processor (the CLI's run header, before anything is linked), the device's own `facts` read the same way, by its `type` |
| Processor | `processor` |
| Name | `name`, where the title above the rows is not it (the processor's name, or with no processor the device's own) and it is more than the plain word for the device's `type` |
| API, Platform, Implementation, Provider, Accelerator | the parts of its line |
| Driver | `software.driver`, where the line does not hold it |
| *More from <backend>*, folded | each of `properties` |
| *Linked by*, folded | `link` |

The emulator's WebGPU device, under the processor `Goldfish GFXStream (Apple
M1 Pro)`: Hardware `integrated · in AOSP ranchu`, Processor `gpu1`, Name its
ANGLE string, Implementation `wgpu-native 29.0.1.1 on OpenGL ES`, Driver
`OpenGL ES 3.1 (…)`, and its architecture folded under *More from WebGPU*.

**Never shown**: a library's path; capability flags (an fp64 a device lacks is
a skipped reading with its reason); PCI bus addresses and UUIDs, which only
`evidence` holds, as tokens.

## Reading a run as hardware

The document keeps the order the run produced it in: backend by backend,
device by device. A reader that wants the hardware — a compare, a site that
collects results — turns it around by the processor every device names.
Nothing in this section or the next is stored in the file: a reader derives
it, so better rules reach old files for free (*Compatibility*).

### By processor

- **The machine** is `system`, one per file.
- **The hardware** is `packages[]` and `processors[]`: each processor names
  its `package`, and each device its `processor`. A processor's devices are
  the backends' views of it, and its readings are all of theirs, each keeping
  the backend, device and test it came from.
- **A device with no `processor`**, or one naming a processor the file does
  not list, is read on its own, as if it were a processor: its readings are of
  a GPU not known to be any of those listed, and are no other's. **A processor no device names** was
  not measured but is part of the machine: the host CPU, when no device ran on
  it, and a GPU only the OS lists (*Hardware*). Such a GPU has no readings, so
  a list of what a run measured, a compare and a ranking leave it out.
- **Occurrence boundaries.** Each processor ID names a separate observed
  occurrence, including separate integrated processors. The writer links
  views before saving. Never join two processors because they have the same
  package, model, or kind. An ambiguous view can remain unassigned.
- **Ids are local to one run.** A changed OS inventory can renumber them.
  Across files pair candidates by kind and model.

- **`link` and `evidence`** are the linker's answer and what it saw. A reader
  with rules of its own can re-link a file from them and the devices'
  `facts`; a token means something only beside the tokens of its own file.

An M1 Pro's eleven devices make one package, `pkg0` (`soc`), and three
processors: `cpu0` (the CPU backend, and the CPU paths of Core ML, LiteRT and
ONNX Runtime), `gpu0` (Metal, Vulkan, OpenCL, and Core ML's and LiteRT's GPU
paths) and `npu0` (Core ML's Neural Engine and ONNX Runtime's CoreML
provider). This lists each processor's devices:

```console
jq '.devices | group_by(.processor) | map({processor: .[0].processor, devices: map("\(.backend):\(.device_index)")})' run.xpupeak.json
```

A table of readings flattens the same tree: one row per reading, with the
run's `run_id`, the processor and its package, the processor's model key
(below), the backend, the device's `name` and `device_index`, the test's key
(`id@variant`) and `revision`, and the reading's family, quantity, unit,
direction, effective dims (*Comparing runs*), and value or status.

### Model keys

Equal **model keys** are matching candidates at the specified granularity:
a site groups runs by the key, and a compare pairs processors by kind and then
by it. The key is derived from the file and never stored, like a peak, and
this section fixes it as *Measure keys* fixes a measure's, so that every
reader gives one part the same key — whichever OS, backends and runtimes a
run reached it through.

**Fields.** A key is the processor's `kind`, then fields in the order given
below, each written `field=text`, all joined by `|`. A field's **text** is its
value with every run of `|` and ASCII whitespace made one space, none at
either end, and `A`–`Z` in lower case; nothing else is changed. A number is in
decimal. A field whose value is absent, or whose text is empty, is left out
whole.

**Package model keys.** Use the same field normalization. For `pkg0` start
with `package|vendor=…` using its vendor. Append `soc` for an explicit
`soc_model`, else the chip name from `property`, `device_tree` or
`gpu_name` (also an Apple SoC brand). Otherwise use the single host CPU's
vendor, `cpu` name and `cpuid` only when both family and model are known.
The CPU fallback needs no system chip label. Exclude placeholders, names
whose normalized text starts with a decimal count followed by `x `, and
names equal to a normalized cluster microarchitecture. A phone name alone
or a missing vendor gives no host key.
For a discrete package containing exactly one identified processor, prefix
its own card key with `package|`. Otherwise there is no key. Examples are
`package|vendor=google|soc=gs201` and `package|gpu|pci=10de:2882`.

Keep enabled CPU clusters and typed GPU counts as variant evidence.
Missing counts cannot prove an exact bin. A system key can name a board.
Neither it nor a package key guarantees a configuration or a physical unit.
For reusable core designs retain the MIDR implementer and part alongside
microarchitecture. For integrated graphics and NPUs consult their own
vendor, scoped IDs, name, architecture and typed count independently of
the package key. A unit name or architecture alone cannot identify a model.

**What names the host package** (`pkg0`) is the first of these that holds, as
fields:

1. `system.soc_model` is present: `vendor`, the package's, and `soc`, that
   model.
2. The package's `kind` is `soc`, `system.arch` is neither `x86_64` nor `x86`,
   and `system.soc` is present: `vendor`, the package's, and `soc`,
   `system.soc`.
3. `system.os.name` is `Android` or `iOS`, and the system has a key (below):
   that key's fields. The device's model says which SoC it has.

Otherwise nothing does: an x86 package (whose `kind` depends on whether its
integrated GPU is known), a server's, or a board whose device tree names no
chip.

**A CPU** in `pkg0`, where something names the package: the package's fields.
Its own name and counts stay out, since a phone parks cores and the OS shows
only those online. For `vendor` `apple`, whose one name covers parts binned to
fewer cores, then `cores`: each of `clusters[]`'s `cores`, in the file's order
— fastest first — joined by `+`. For any other where `system.os.name` is
`Linux`, whose device tree has one name for such parts too (a Jetson Orin of
6, 8 or 12 cores is `tegra234`), then `cores`, the processor's.

**Any other CPU**:

1. `vendor`;
2. `name`, unless it is a placeholder (*Device*);
3. `cores`, the processor's;
4. `cpuid`, its `family` and `model` joined by `:`, where the file has them;
   else `midr`: from each cluster's `midr` of eight digits, the first two,
   `:`, and the fifth to the seventh — the implementer and the part, without
   the stepping — each distinct one once, in order by code unit, joined by
   `+`.

With no `name` and neither id, it has no key.

**A GPU, an NPU or any other kind in `pkg0`**: the package's fields, where
something names it; else, where `system.arch` is `x86_64` or `x86`, the host
CPU's: its `vendor`, and `cpu`, its `name`, unless that is a placeholder.
This key groups host implementations by family. Neither its own name nor
its ids, which differ from one API to another, are in the key. For a `gpu`
whose key has `vendor=apple` or `vendor=nvidia`, then `units`, its
`compute_units`, where known: an M1 Pro's has 14 or 16, a Jetson Orin's 4 to
16. No other GPU's count is in its key, since only some APIs give one. Where
neither names it, it is keyed as the next.

**Any other processor** — a card, or one on a package nothing names:

1. Only for `id_scheme: pci` or an absent scheme (legacy heuristic), `pci`, its `vendor_id` and `device_id` joined by `:`, each without leading
   zeros, where both then have one to four hex digits. Wider ids are not PCI's
   but another scheme's (ACPI's `4d4f4351`, an Arm GPU's id register), which
   one OS or API gives and another does not. Where the vendor is `1002` (AMD),
   whose device ids each cover the cards cut from one chip (`744c` is the
   RX 7900 XTX, XT and GRE), then `rev`: its `revision_id` without leading
   zeros, or `0` where it is all zeros, where that has one or two hex digits.
   Without one, `name` in its place, unless that is a placeholder.
2. Without those: `vendor` and `name`. With a name that is a placeholder or an
   NPU's unit name (*Device*), it has no key.

An AMD card's `rev` never joins two products of AMD's table, but it can part
one: the RX 6700 XT is `73df` at `c1` and at `c5`. The table (libdrm's
`amdgpu.ids`) names both, so a reader that wants one page a product joins
their keys by it. A card has two keys as well where one run's OS lists it and
another's does not, the second being by `name`.

A device with no processor (*By processor*) is keyed as a processor in no
package: its `type`, its `facts` and its `name`, with no `vendor`.

**No key is no known part.** It equals no other, another without a key
included: two GPUs each called "GPU" in two runs are not known to be one part.
A pair of them is never one model.

**The system's key** is `system`, then `maker`, its `manufacturer`, then
`model`, or where that is absent `board`. With neither of the two it has none.

```
Apple M1 Pro, 8+2 cores, a GPU of 16 (macOS and Linux)
  cpu|vendor=apple|soc=apple m1 pro|cores=8+2
  gpu|vendor=apple|soc=apple m1 pro|units=16
  npu|vendor=apple|soc=apple m1 pro
iPhone 15 Pro, whose OS gives an app no count of its GPU's cores
  cpu|vendor=apple|soc=apple a17 pro|cores=2+4
  gpu|vendor=apple|soc=apple a17 pro
Snapdragon 8 Gen 3 (Android)
  cpu|vendor=qualcomm|soc=sm8650
  gpu|vendor=qualcomm|soc=sm8650
Snapdragon X (Windows)
  gpu|vendor=qualcomm|soc=snapdragon(r) x - x126100 - qualcomm(r) oryon(tm) cpu
Core i5-8500T and its UHD Graphics 630 (Windows and Linux)
  cpu|vendor=intel|name=intel(r) core(tm) i5-8500t cpu @ 2.10ghz|cores=6|cpuid=6:158
  gpu|vendor=intel|cpu=intel(r) core(tm) i5-8500t cpu @ 2.10ghz
Raspberry Pi 5 (Linux)
  cpu|vendor=broadcom|soc=bcm2712|cores=4
  gpu|vendor=broadcom|soc=bcm2712
Jetson AGX Orin 64GB (Linux)
  cpu|vendor=nvidia|soc=tegra234|cores=12
  gpu|vendor=nvidia|soc=tegra234|units=16
GeForce RTX 5060
  gpu|pci=10de:2d05
Radeon RX 7900 XTX
  gpu|pci=1002:744c|rev=c8
Radeon RX 7900 XTX, in a run whose OS did not list it
  gpu|pci=1002:744c|name=amd radeon rx 7900 xtx
An OptiPlex, and a PC built from parts
  system|maker=dell inc.|model=optiplex 7060
  system|maker=asus|board=pro ws wrx80e-sage se wifi
```

A key says what the run was shown, and nothing in it says a run was virtual or
translated. A virtual machine's CPU (`system.virtual`) has the cores its guest
was given, and a translated binary's (`system.translated`) is the one the
translator presents, so a reader that groups by model sets both apart, as a
ranking does (*Which runs rank*).

A model key is for matching. A display calls a processor by its `name`, and a
system by the `system.name` annotation, else `name`, else `model`, `board` or
`soc` (*System*). Naming a model — `SM-S921B` is a Galaxy S24, `sm8650` a
Snapdragon 8 Gen 3 — is the reader's job, never the tool's, and so is joining
the two keys of a chip two systems name differently: Windows has the whole
`snapdragon(r) x elite - x1e80100 - …`, and Linux `x1e80100`, for a laptop
whose own key is one under both.

## Comparing runs

What compares in a file is its readings, by what they measured. Peaks, the
best of backends, headlines and rankings are all derived from the readings by
the rules below, which this document fixes so that every reader — the app,
the CLI's `--compare`, a site — derives the same.

### Measure keys

A reading's **measure key** is what it measured, in words every backend
shares. For each reading that has a `value`:

1. **Family**: its test's `benchmark`.
2. **Quantity**: the reading's `quantity`, else its test's, as written.
3. **Dims**: the test's `dims` with the reading's over them — a key in both
   takes the reading's value. These are its **effective dims**.
4. **Data type**: the effective `dtype`, else the family's (*Families*), else
   none.
5. **Identity dims**: each effective dim whose key is identity — by *Dim
   keys*, or for a key the reader does not know by the file's `dim_keys`,
   and identity where that is silent — except where the value is the key's
   default for this family and data type. Variant dims (`quant`, `width`,
   `chains`, `isa`, `simd_bits`, `impl`, `form`, `tile`, `problem_size`, `cluster`) never count:
   the best is taken over them.
6. **Text**: a string as written, a whole number in decimal (`2048`, also
   where the file says `2048.0`).
7. **Key**: the family, the quantity, then `key=value` for each identity dim
   in order of key by code unit, joined by `|`.

Each key's default is in the *Dim keys* table: `dtype` is the family's own
data type, for a family of one; `acc` follows the family's rule; `weights`
is the reading's data type; the others that have one are a fixed
word or number (`sparsity: dense`, `scope: device`, `in_flight: 1`,
`precision: full`). A key
with no default — `level`, `op`, `direction`, `context`, … — counts
wherever it is present. A family or a
data type the reader does not know gives what it can: no `dtype` default; for
`acc`, the usual accumulator of a known data type, and no default for an
unknown one.

A result never writes a dim at its default (*`dims`*), so steps 4 and 5's
defaults change nothing in one: a reader with no tables — or one older than
the file, meeting a family or a key added since — reaches the same key from
the family, the quantity and every effective dim that `dim_keys` calls
identity. The defaults matter only for a file edited by hand.

- Metal's `matrix-compute@simdgroup_matrix` → `fp16` `{dtype: fp16}`:
  `matrix-compute|flops|dtype=fp16`.
- `fp16 acc_fp16` `{dtype: fp16, acc: fp16}`:
  `matrix-compute|flops|acc=fp16|dtype=fp16`. With `acc: fp32`, the usual
  accumulator, the same reading is `matrix-compute|flops|dtype=fp16`.
- `fp8_e4m3 2:4` `{dtype: fp8_e4m3, sparsity: "2:4"}`:
  `matrix-compute|flops|dtype=fp8_e4m3|sparsity=2:4`.
- The CPU's `single-precision-compute@NEON`, whose test has `{isa: neon,
  simd_bits: 128}` (fp32 is its family's): `ST` `{scope: core}` is
  `single-precision-compute|flops|scope=core`, and `MT` is
  `single-precision-compute|flops`. The ISA is variant, so a CPU's NEON and
  SVE variants reach the same keys, and the better is the CPU's.
- Mixed precision's `x1` `{width: 1}`: `mixed-precision-compute|flops` (its
  fp16 data type and fp32 accumulator are the family's, and the width is
  variant).
- The CPU's `memory-latency`, a pointer chase on one core whose test has
  `{scope: core}`: `DRAM x8` `{level: dram, in_flight: 8}` is
  `memory-latency|seconds|in_flight=8|level=dram|scope=core`.
- `int8_qdq`, in OPS, `{dtype: int8, quant: qdq}`: `gemm|ops|dtype=int8` —
  the key of a native int8 gemm, which is the same arithmetic: the reading
  is there only where its answer showed it (*Data types*).
- The decode test's `fp16` `{dtype: fp16, phase: decode, context: 2048}`:
  `transformer-block|bytes_per_second|context=2048|dtype=fp16|phase=decode`.
- An ML runtime's main-memory reading `read` `{op: read, form: fp16
  matmul}`: `global-memory-bandwidth|bytes_per_second|op=read`, the key of
  the CPU's and a GPU backend's `read`.

Two readings with one key measured the same thing, whatever backend, device
or run they come from — unless they are readings of one backend's test at
two revisions (below).

### The best of a key

On a processor, the **best** of a key is its best reading over every device
of that processor, by the reading's `direction`: the largest value where
higher is better, the smallest where lower is. It is that processor's peak
for the key, and the best of each backend beside it is that backend's. The
headline catalog (below) selects among these bests.

- **Ties** go to the first reading in this order: backend name, device index,
  test key (`id@variant`), reading id; names and ids by code unit, the index
  as a number. Never the order the file lists them in.
- **Provenance.** A best is a reading: it names its backend, device, test and
  reading, and a view shows them with the value.
- **Contradictions.** Readings of one key that disagree on `direction` — only
  a file that contradicts itself has them — take the direction of the first
  in the order above.

### Two runs side by side

A compare sets two runs' processors side by side in pairs, and in each pair
the measure keys both have.

- **Pairing.** Processors (*By processor*) pair by kind, then by model key
  (*Model keys*). One key can be several processors', so of the pairs of one
  kind and key the one with the most in common is made first: the most
  measure keys that some backend measured on both, each key counted once;
  then the most backends that did, added up over those keys; then the most
  keys both have; then the first run's order, then the second's. Then the
  rest of each kind pair in order, first with first. What is left is
  unpaired, and listed. The host CPU takes part though no device ran
  on it, and so does a device with no processor; a GPU no device
  reached does not. A person may re-pair them,
  whatever their kinds.
- **The keys both have.** For each, each side's best (*The best of a key*),
  with the backend that reached it, and their ratio, turned by the key's
  direction so that above 1 means the first run is better: the first's value
  over the second's where higher is better, the second's over the first's
  where lower is. Equal values are exactly 1. Where a value is not above
  zero there is no ratio, only the better side. Where the two disagree on
  direction — only a file that contradicts itself has them — the first of
  them in the order that breaks ties says. The keys of one side alone
  follow.
- **Headlines** compare the same way, each side's value being the best of
  the keys the headline selects there (*The headline catalog*): the two may
  be readings of different keys.
- **Method changed.** Where the two values set side by side are readings of
  one backend's test at two revisions, a compare says "method changed"
  instead of a ratio (*Revisions*).
- **By backend.** A pair also compares the same way through each backend
  both its processors were seen through, each side's value being that
  backend's best (*The best of a key*), so its test at two revisions says
  "method changed" there. A device of a backend both runs have, on a
  processor with no partner through it, is listed.
- **Reading by reading.** Where a pair's processors are one model — one key,
  however they were paired — the
  devices both runs saw on them compare reading by reading as well: one
  machine before and after a driver update, a rebuild or another operating
  system. Of the devices on the pair's processors, two are one device when
  they are **described alike** — one `backend`, `platform` and `name`, and in
  `software` one `implementation`, `native_api`, `provider` and
  `accelerator`, whatever their versions — each of the first run's, in its
  order, taking the first of the second's still free. Of those left, two are
  one device when each is **the only one left** on its side of its
  `backend`, `provider` and `accelerator`, whatever its driver calls it:
  Mesa's `Intel(R) UHD Graphics 630 (CFL GT2)` is the Vulkan device Intel's
  driver calls `Intel(R) UHD Graphics 630`. The rest are listed. Never by
  index or place, which another card or platform shifts — under oneAPI's
  environment, Intel's OpenCL runtime is listed ahead of PoCL on the same
  CPU — and order decides only between two described alike. A reading is
  named by its test key (`id@variant`) and its id. Nothing in a
  file says two runs are of one machine (*One run, one record*), so one
  model is what a reader goes by.

### Revisions

A test's `revision` (absent, `1`) is its method's version. Readings of one
backend's test — the same `backend` and test `id`, whatever the `variant` —
at two revisions are not compared: a compare says "method changed" instead of
a ratio. It takes each side's best as it would for that run alone, and looks
only at the two values it sets side by side: readings of two backends' tests,
or of two tests of one backend, compare whatever their revisions. A ranking
keeps, for each backend's test, the newest revision it has seen, and ranks
the readings at it alone: the others were measured another way, before a
kernel fix or under another counting rule, and may be off by a factor. The
best of a key on one processor can still draw on several tests, each at its
own revision.

### Coverage

Count inventory by processor occurrence, reach by linked device, attempts
by recorded tests and successful measurements by numeric readings. Keep
status-only results separate. Restrict views and eligible revisions before
selecting winners for a filtered comparison. Preserve the run ID, backend,
platform and device index, test ID, variant, revision and metric ID for each
winner. Inventory alone cannot contribute a score. Resolve a core index
against the linked CPU's saved clusters. Ignore an invalid index for core
attribution without discarding the processor's measurement.

### Which runs rank

A file says how it was made. A ranking that lists runs from many machines
takes only runs made the same way:

| | what it says | in a ranking |
|---|---|---|
| `invocation.standard` absent | the budgets, warm-up or iterations were changed (`iters` is set), or the tests narrowed (`tests`) | out |
| `cancelled: true` | stopped part-way: a test it never reached is not missing from the hardware | out |
| `build.config` not an optimised build's: `release`, `relwithdebinfo` or `minsizerel` | a `debug` build's host-side work runs unoptimised; absent, the build did not say | out |
| `system.translated: true` | an x86 binary under Rosetta or Prism, an ARM one under Android's native bridge | out, at least for its CPU's readings |
| `system.virtual: true` | the processors are what a VM, an emulator or a simulator showed: features may be masked, a topology made up | apart |
| `resumed` | complete, but measured in parts, at other times and maybe other temperatures; a part with `skipped` recorded a crash instead of a reading | in, marked |
| `conditions` | battery power, low-power mode, a thermal state that rose | in, shown; low-power runs may be set apart |

What a run did not measure is not missing from the machine. A run has no NPU
readings because the machine has no NPU, or because nothing in the run could
reach one, and `backends` tells the two apart only in part: where any of the
build's backends of kind `ai` is `no_runtime`, `not_selected`, `not_reached`
or `failed`, or the build has none, the run says nothing of an NPU. Only where
each of them is `ran` or `no_device` did every runtime look and find none --
and a runtime reaches only what it was built for, as a stock ONNX Runtime
reaches the CPU alone. So a site says "not measured", never "none", and counts
a machine as covered for a kind of processor by the runs that reached one. The
same goes for a GPU and the backends of kind `gpu`, except that `processors`
lists the GPUs the OS does.

A ranking may also want a released `generator.version` (`4.0.0`): a
development build (`4.0.0-40-gabc1234`, `-dirty`, `unknown`) runs code no
release has.

### One run, one record

`run_id` names the run: files with one `run_id` are one run, and a site keeps
one record of it. A run's file changes after it is first saved in two ways
only — `--resume` continues it (more readings, another `resumed` part,
`cancelled` gone), and a person edits its `annotations` — so a site keeps the
latest state: the file that holds every reading of the other and more, and
the annotations of the latest upload. Two files of one `run_id` whose
readings differ where both have one are not two states of one run: one of
them was edited (*Trust*, below). A `run_id` is random per run and names no
machine and no person: two runs of one machine have two, and nothing in a
file joins them, by design.

### Runs from many people

**Annotations** are what a person said about a run (*Annotations*), never a
measurement. A display may call a system by its `system.name` annotation, but
grouping, filtering and ranking go by what the tool read. Annotations are
text someone typed: a site escapes them, bounds their length, and shows them
as that person's words. Its upload form may write the recommended keys and
keys of its own; a reader shows a key it does not know as written.

**Privacy.** What a file never holds is the *Never recorded* list: its paths
come without the home directory's name, the user's temporary folder or an
app's install id. A path can still hold a name a person chose, a folder's or
a volume's, in `invocation.argv` (an output or library path given on the
command line) and in a log line. So a site publishes less than it keeps:

- `log` and `inventory` are for maintainers (D): a site drops them, or keeps
  them for the uploader alone.
- `invocation.argv` (I): a site keeps the flags and drops the paths.
- `evidence` tokens join devices within one file, and nothing else.
- `annotations` hold whatever a person typed, a name included.

**Trust.** A file is JSON anyone can edit. Nothing in it is signed, and the
schema checks only its shape, so a site checks what it receives:

- **Against its peers.** A reading far above the same key's on the same model
  is suspect, and so is any reading above what the hardware can do: the tool
  counts only arithmetic that ran, so a rate above the hardware's peak is a
  bug or an edit.
- **Against itself.** Each backend's best of a key on one processor checks
  the others: one far above the rest is suspect, and the best of backends
  would carry it to the top. A file whose readings repeat another `run_id`'s
  is a copy.
- **Provenance, always.** Every number a site shows names the run, backend,
  test and reading it came from, and the `generator` version that measured
  it; and what the tool read stays apart from what a person typed.

## The headline catalog

Headlines are the measures worth a summary row or a leaderboard: a
processor's peak floating-point and integer compute, its memory bandwidth.
They are not in the run document. They are data of their own,
`app/assets/measures.json` (`"schema": "xpupeak/measures"`), with a
`catalog_version` of its own, read by the app and embedded in the CLI when
it is built, where `--summary` and `--compare` read it. Each headline has an
`id`, a `title` and the `quantity`
it selects, and may narrow that by the processor kinds it applies to
(`processors`), the `families` it selects from, and `dims`: a list of
identity-dim objects, defaults filled in, of which a selected key must equal
one. Each of the three, absent, means any. Its value on a processor is the
best reading of the selected keys there, over every backend, named with the
backend and the reading it came from: a raw measurement, never a score. The
catalog the app ships holds the flagship numbers its results summary shows
for every processor: `peak-float` (`flops`, any family and dims, so a 2:4
sparse NVFP4 reading counts), `peak-integer` (`ops`) and
`peak-memory-bandwidth` (`global-memory-bandwidth`, whose readings include
the ML runtimes' main-memory `read` rows: an NPU's memory bandwidth is
the one its runtime reaches).

## Compatibility

The format will keep changing as needs arrive. The aim is that it changes by
adding, and that the parts most likely to change are not stored at all.

**The promise, from the 4.0.0 release on.** A file any 4.x build wrote stays
readable by every later 4.x reader — the app, the CLI, a site that collects
results — and means the same thing. Files that development builds wrote before
4.0.0 are not covered, and are not migrated.

**Versioning.**

- `format_version` stays `4` for the life of the promise. `format_minor`
  counts additive revisions (4.0, 4.1, …); absent means 0.
- **A minor may add**: optional keys anywhere, enum values, dim keys,
  families, quantities, sections.
- **A minor may not**: remove, rename or retype a key; change a key's or a
  value's meaning; change a default; or make an optional key required.
- **Words keep their form.** Every value of a list here — a data type, a dim
  key or word, a family, a kind, a vendor, a quantity, a status, a feature —
  is lowercase ASCII letters and digits joined by `_`, `-`, `.` or `:`
  (`fp8_e4m3`, `2:4`, `single-precision-compute`), and so is every word a
  minor adds. A dim's value is a string or a whole number. So a reader, and
  the schema, can take a word they have never seen.
- **Readers** accept any minor of their major, and say when a file comes from
  a newer one ("written by a newer XpuPeak; some details aren't shown"). They
  treat what they don't know as opaque and never fail on it: an unknown key
  is ignored; an unknown enum value is shown as written; an unknown dim key
  takes the class the file's `dim_keys` gives it, and is identity where that
  is silent, so it never merges what it doesn't understand.
- **A major bump (5)** would get a new schema string and a converter, never a
  silent change. The rules here exist so that it never has to happen.

**Three classes of field**, marked on every key above.

- **Contract (C)**: identity, structure, measurements and their coordinates
  — everything compare, history and a site rely on. Stable under the
  promise.
- **Informational (I)**: prose and display aids — titles, descriptions,
  reasons, `axis`, the content of `properties`, log messages. The shape is
  stable; the words may change in any release.
- **Diagnostic (D)**: `log`, `inventory`, and the internal files (the
  sidecar, the checkpoint, the app's history index). For maintainers. They
  may change in any release, and a site may drop them on ingest.

**Meaning stays put** — the part JSON can't enforce.

- **Ids.** Test and reading ids never change meaning and are never reused.
- **`revision`** on a test goes up when a release moves its numbers for a
  reason other than the hardware, once however many changes led to it. It is
  authored at the test's `beginTest()`, beside the code that changed, and the
  commit says why.
- **Dims.** A dim key's class and default never change; a correction
  becomes a new key. Giving an existing test's readings a new identity dim
  bumps its revision.
- **Units** never change.

**Store facts, derive views.**

- **Stored:** measurements; each API's own device facts; the linking
  evidence, salted per run; and the linking result (`processors`,
  `packages`), since only the tool sees the evidence. A consumer with better
  rules can re-link old files from the facts and evidence.
- **Derived, never stored:** peaks, best of backends, headlines, scores and
  rankings. Improving them never touches the format, and old files get the
  new rules for free. The headline catalog is data with a version of its
  own, outside the format; the measure key is fixed by this document and
  changes only by gaining dim keys.

**Room to grow without a minor.**

- **`ext`.** An `ext` object may sit on any contract object — the run,
  `system`, `conditions`, a package, a processor, a device, a test, a
  reading — and holds experimental data. Readers ignore it, and a tool that
  rewrites a document keeps it. Keys inside may change in any release; a
  field graduates out of `ext` in a minor.
- **New schemas.** A new kind of document gets a schema string of its own
  (`xpupeak/…`) rather than changing the run document: a collection of
  repeated runs, say, or a container that holds this document beside large
  optional data.

**What every file has.** `schema`, `format_version`, `run_id`, `generator`
(its `name` and `version`), `generated_at` and `devices`; every device its
`backend`, `name`, `type` and `tests`; every test its `id`, `benchmark`,
`quantity`, `unit`, `direction` and `metrics`; every reading its `id`, and a
`value` or else a `status`, never both; every package its `id`, and every
processor its `id` and `kind`. Everything else is optional, and stays so.

**Checked by machine.** [`format-v4.schema.json`](format-v4.schema.json),
beside this document, is the run document's JSON Schema (draft 2020-12). It
checks the keys' types, what every file has, and the form of a word, a
timestamp, a `run_id`, a hex id and a token. It is open: a key it does not
know passes anywhere, and so does any word of the right form, so every file
of format 4 validates against the schema of every minor, and each minor
revises it only by adding. A file that fails it was written wrong, not by a
newer build. What JSON cannot say stays in this document's words: that a
device's `processor` is in `processors[]`, what a reading means. It leaves
`log` and `inventory` unchecked (D). **Golden files**: one real document from each released minor, read by both loaders,
with its expected measure keys and best of backends.

**Rewriting keeps the unknown.** A tool that edits a document — the app
adding annotations — edits the JSON in place and keeps every key it does not
know; otherwise an older app would strip a newer file.

**Privacy is part of the contract.** No minor may add anything on the
never-recorded list below.

## Never recorded

A result file is made to be shared, so nothing in one may identify the unit
it ran on or the person who ran it, and no minor may add:

- serial numbers, DMI `product_uuid`, IORegistry `product-id`;
- hostnames, user names, MAC addresses;
- names the user gave the device (Android's `device_name`, iOS's
  `UIDevice.name`) — a name the user chooses to give goes in `annotations`;
- a GPU's UUID or LUID, a PCI bus address, a Metal registry ID — only their
  per-run tokens (*Linking*);
- the key those tokens are made under, which only the checkpoint holds;
- the parts of a path that name the user or the install. A `backends[].reason`
  names a library by its file name alone. Any other path is written
  with the home directory as `~` and the user's own temporary directory as
  `$TMPDIR`; any other home's name as `<user>` (`/Users/<user>`,
  `/home/<user>`, `C:\Users\<user>`) and macOS's per-user folder as
  `/var/folders/<user>`; an app install's random directory as `<install>`
  (Android's `/data/app/<install>`, iOS's `Application/<install>`).
  `invocation.argv[0]` is the program's file name alone. A checkpoint keeps
  argv as given, since `--resume` parses it again;
- a power plan's GUID, which is unique to the install, and who and where an
  OS build was made (Android's `ro.build.user` and `ro.build.host`, a local
  build's `eng.<user>` id).

The log is held to the same rule, a vendor runtime's relayed words included
(*Log*).

## Conventions

- **Absent means default.** Optional fields are omitted rather than written
  empty, so a file carries only facts. `status` absent ⇒ `ok`; `label` absent ⇒
  `id`; metric unit fields absent ⇒ the test's; `revision` absent ⇒ 1; a dim
  absent ⇒ its default.
- **Numbers use the classic locale**, always `.` — the GUI hosts the writer
  inside toolkits that call `setlocale(LC_ALL, "")`, and a comma decimal
  separator would produce a file that is not JSON at all.
- **Seven significant digits** on every value: enough to round-trip a float's
  precision, enough to keep a six-digit GFLOPS reading whole, and — unlike the
  fixed four decimals v2 used — it does not flatten the parts-per-million
  numeric-error readings to `0.0000`. Counts, bytes and dim numbers are whole
  numbers, written as such.

## What changed from v3

v4 is v3 under the program's new name, XpuPeak, and the hardware and
vocabulary that make results comparable.

There is no migration path and no compatibility shim: 4.0 reads no file that
clpeak 3.x wrote. `--compare`, `--resume` and the app's *Import run* refuse one
by its schema, saying it "was written by clpeak 3.x, which this version does
not read", and the app does not look for 3.x history. Run it again with
XpuPeak.

| v3 | v4 |
|---|---|
| `"schema": "clpeak/run"`, `"clpeak/run-log"`, `"clpeak/run-partial"` | `"xpupeak/run"`, `"xpupeak/run-log"`, `"xpupeak/run-partial"` |
| `"format_version": 3` | `"format_version": 4`, and `format_minor` |
| `"clpeak_version": "…"` | `"generator": {"name": "XpuPeak", "version": "…"}` |
| `.clpeak.json` for a result (the app's files and these examples), with its `.clpeak.log` sidecar and `.clpeak.partial.json` checkpoint | `.xpupeak.json`, `.xpupeak.log`, `.xpupeak.partial.json` |
| the app's history in `~/.clpeak` (`%USERPROFILE%\.clpeak`), or `<app documents>/clpeak` on a phone | `~/.xpupeak` (`%USERPROFILE%\.xpupeak`), or `<app documents>/xpupeak` |
| `host`: `os`, `os_version`, `arch`, `cpu`, `logical_cores`, `memory_bytes` | `system`: the maker, model and marketing name, the SoC, the board, the form factor and chassis type, `virtual` and `translated`, the OS in detail, `arch`, `memory_bytes`, how the `memory` is set up. The CPU's cores go to its processor |
| `build.backends`: names | objects with `kind`, `portable` and `sdk` |
| why a backend has no devices: the log's words only | `backends[]`, a `status` for each |
| — | `run_id`, `conditions`, `annotations`, `invocation.standard` |
| — | `packages[]`, `processors[]`; on devices `processor`, `link`, `facts`, `evidence`, `software` |
| a device's `driver`, whatever each backend put there (the OS release on Apple, the CUDA version CUDA's driver supports) | `software.driver`, with one meaning: the vendor software's version; absent where the OS is the driver |
| `platform` on every device, the backend's name for a backend without platforms | `platform` only for a backend with platforms (OpenCL) |
| `properties`: whatever a backend chose | the backend's extras only: never a fact a typed field holds, a path or an identifier |
| `inventory`: each backend's devices under platforms, with the listing's own fields (`arch`, `api`, `compute_units`, `fp16`, …) and a backend `info` line | each backend's devices flat, as a run's device without its tests; `warnings` |
| device `type`: `gpu`, `cpu`, `accelerator`, `unknown` | `npu` too |
| — | on tests `benchmark`, `dims`, `revision`; on readings `dims` |
| a test's `id` and `title` typed by each backend: 80 ids for 40 families, an implementation's (`cublas_gemm`, `coopmat`) or the backend's (`onnx_gemm`) in many, and up to ten titles for one family | the family's name and title, with the mechanism in `variant` (`gemm@cuBLASLt`, `matrix-compute@cooperative matrix`) and the transformer block's two tests told apart by a facet (`transformer-block.decode`); a test's `category` is its family's |
| the ML runtimes' tests: size and context ladders as rows, every weight format in GEMM, one row per attention form, tensor bandwidth, activation throughput, the block's latency rows, model compile time | one row per peak: GEMM and convolution per arithmetic type, the block at a 512-token prompt and a 2048-token context per format, spellings of the same work raced and the winner named in `form`; main memory as `global-memory-bandwidth`; one `roundtrip` launch latency; transfer bandwidth through the runtime |
| — | `ext` on the contract objects |
| — | the checkpoint's `evidence_key` |
| the CPU's `string` category: families `string-scan` and `utf8-validate`, under the `string` method, and its `--string` flag | gone |
