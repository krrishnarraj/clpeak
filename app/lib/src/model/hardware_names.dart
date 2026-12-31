/// How much a name says of its hardware (docs/format-v4.md, Device), mirrored
/// from include/common/hardware_names.h: an NPU's unit name and the word for
/// a kind stand where an API names nothing.
library;

enum NameWorth {
  /// Empty, or a placeholder: names nothing.
  kind,

  /// An NPU's unit name: its vendor's unit, not which one.
  unit,

  /// What an API calls the hardware.
  api,
}

const _placeholders = {
  '', 'GPU', 'CPU', 'NPU', 'Accelerator', 'NPU Compute Accelerator Device',
  'Apple CPU', 'Linux CPU', 'Windows CPU', 'Unknown CPU',
};

const _npuUnits = {
  'AMD XDNA NPU', 'Apple Neural Engine', 'Google Tensor TPU', 'Intel NPU',
  'MediaTek APU', 'Qualcomm Hexagon NPU', 'Samsung Exynos NPU',
};

NameWorth nameWorth(String name) => _placeholders.contains(name)
    ? NameWorth.kind
    : _npuUnits.contains(name)
        ? NameWorth.unit
        : NameWorth.api;
