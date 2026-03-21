"""
fetch_instance_types.py
=======================
Fetches all Lambda Cloud instance types and writes a normalized JSON file
matching the schema:

{
  "Lambda": {
    "la-b200-8": {
      "instance_name": "NVIDIA B200 8-GPU",
      "vcpu": 128,
      "cpu_arch": "ARM",
      "memory_gb": 2048,
      "gpu_count": 8,
      "gpu_model": "B200",
      "gpu_memory": 64,
      "hourly_price": 18.80,
      "availability_zone": "US-EAST-04A"
    },
    ...
  }
}

Usage:
    export LAMBDA_API_KEY=<your-key>
    python fetch_instance_types.py              # prints to stdout
    python fetch_instance_types.py out.json     # writes to file
"""

import json
import re
import sys

from lambda_cloud_client import LambdaCloudClient


# ---------------------------------------------------------------------------
# Static knowledge tables
# (The /instance-types endpoint does not expose GPU VRAM or CPU architecture,
# so we derive them from the GPU model name.)
# ---------------------------------------------------------------------------

# GPU model (uppercase, as it appears in the Lambda description) →
#   (vram_per_gpu_gib, cpu_arch)
#
# Architecture notes:
#   GH200 = Grace Hopper: ARM Neoverse CPU + H100 GPU on one die
#   Everything else Lambda offers currently ships with x86 CPUs
GPU_META: dict[str, tuple[int, str]] = {
    "A10":         (24,  "x86_64"),
    "A100":        (40,  "x86_64"),   # PCIe variant; SXM variants also 40 GB raw
    "A100_80GB":   (80,  "x86_64"),
    "H100":        (80,  "x86_64"),
    "H100_PCIE":   (80,  "x86_64"),
    "H100_SXM5":   (80,  "x86_64"),
    "GH200":       (96,  "ARM"),       # Grace Hopper
    "B200":        (192, "x86_64"),
    "RTX6000":     (24,  "x86_64"),
    "A6000":       (48,  "x86_64"),
    "V100":        (16,  "x86_64"),
}

# Region name → canonical availability-zone label used in output.
# Lambda's /instance-types endpoint returns region *names* (e.g. "us-west-1").
# The schema wants something like "US-EAST-04A".  We map the known regions and
# fall back to a generic derivation for any new ones.
REGION_TO_AZ: dict[str, str] = {
    "us-west-1":    "US-WEST-01A",
    "us-west-2":    "US-WEST-02A",
    "us-west-3":    "US-WEST-03A",
    "us-east-1":    "US-EAST-01A",
    "us-east-2":    "US-EAST-02A",
    "us-east-3":    "US-EAST-03A",
    "us-east-4":    "US-EAST-04A",
    "us-south-1":   "US-SOUTH-01A",
    "us-midwest-1": "US-MIDWEST-01A",
    "eu-west-1":    "EU-WEST-01A",
    "eu-central-1": "EU-CENTRAL-01A",
    "ap-northeast-1": "AP-NORTHEAST-01A",
    "me-west-1":    "ME-WEST-01A",
    "australia-southeast-1": "AU-SOUTHEAST-01A",
}


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_instance_type_name(name: str) -> tuple[int, str, bool]:
    """
    Extract (gpu_count, model_key, is_gpu) from a Lambda instance-type name.

    Examples:
      "gpu_1x_a10"          → (1, "A10", True)
      "gpu_8x_h100_sxm5"    → (8, "H100_SXM5", True)
      "gpu_1x_a100_80gb"    → (1, "A100_80GB", True)
      "cpu_4x_general"      → (0, "CPU_4X_GENERAL", False)
    """
    # CPU-only instances don't start with "gpu_"
    if not name.lower().startswith("gpu_"):
        return 0, name.upper(), False
    # Strip leading "gpu_" prefix
    rest = name[4:]
    # First token is "<count>x"
    m = re.match(r"(\d+)x_(.+)", rest, re.IGNORECASE)
    if not m:
        return 1, rest.upper(), True
    count = int(m.group(1))
    model_raw = m.group(2).upper()          # e.g. "H100_SXM5", "A100_80GB"
    return count, model_raw, True


def _gpu_meta(model_key: str) -> tuple[int, str]:
    """
    Return (vram_gib, cpu_arch) for a parsed GPU model key.
    Falls back to (0, "x86_64") for unknown models.

    Tries progressively shorter prefixes so that "A100_80GB_SXM4" matches
    "A100_80GB" before falling back to "A100".
    """
    if model_key in GPU_META:
        return GPU_META[model_key]
    # Try progressively shorter prefixes: A100_80GB_SXM4 → A100_80GB → A100
    parts = model_key.split("_")
    for i in range(len(parts) - 1, 0, -1):
        prefix = "_".join(parts[:i])
        if prefix in GPU_META:
            return GPU_META[prefix]
    return 0, "x86_64"


def _short_key(gpu_count: int, model_key: str) -> str:
    """
    Build the short dict key, e.g. "la-b200-8" or "la-h100-sxm5-1".
    """
    slug = model_key.replace("_", "-").lower()
    return f"la-{slug}-{gpu_count}"


def _pretty_instance_name(gpu_count: int, model_key: str) -> str:
    """
    Build a human-readable name, e.g. "NVIDIA B200 8-GPU".
    """
    display = model_key.replace("_", " ")
    return f"NVIDIA {display} {gpu_count}-GPU"


def _region_to_az(region_name: str) -> str:
    if region_name in REGION_TO_AZ:
        return REGION_TO_AZ[region_name]
    # Derive from closest known region to preserve shortened prefixes
    # (e.g. "australia-southeast-2" should use "AU-" like "australia-southeast-1")
    base = re.sub(r"-\d+$", "", region_name)   # strip trailing number
    for known, az in REGION_TO_AZ.items():
        if re.sub(r"-\d+$", "", known) == base:
            # Replace the number suffix in the known AZ
            return re.sub(r"\d+([A-Z])$", lambda m: region_name.rsplit("-", 1)[-1].zfill(2) + m.group(1), az)
    # Generic fallback: "us-foo-2" → "US-FOO-02A"
    parts = region_name.upper().split("-")
    if parts and parts[-1].isdigit():
        parts[-1] = parts[-1].zfill(2) + "A"
    return "-".join(parts)


# ---------------------------------------------------------------------------
# Main transform
# ---------------------------------------------------------------------------

def build_catalog(raw_data: dict) -> dict:
    """
    Transform the /instance-types response payload into the target schema.

    raw_data is the value of response["data"]:
      {
        "gpu_1x_a10": {
          "instance_type": {
            "name": "gpu_1x_a10",
            "price_cents_per_hour": 60,
            "description": "1x A10 (24 GB PCIe)",
            "specs": {"vcpus": 30, "memory_gib": 200, "storage_gib": 1400}
          },
          "regions_with_capacity_available": [
            {"name": "us-west-1", "description": "California, USA"}
          ]
        },
        ...
      }
    """
    catalog: dict[str, dict] = {}

    if not isinstance(raw_data, dict):
        raise ValueError("Expected response['data'] to be a dict")

    for type_name, entry in raw_data.items():
        it = entry.get("instance_type", {})
        specs = it.get("specs", {})
        regions = entry.get("regions_with_capacity_available", [])

        price_cents = it.get("price_cents_per_hour", 0)
        hourly_price = round(price_cents / 100, 4)

        gpu_count, model_key, is_gpu = _parse_instance_type_name(type_name)

        # Use the first available region; if none, leave blank
        first_region = regions[0]["name"] if regions else ""
        az = _region_to_az(first_region) if first_region else "UNAVAILABLE"

        short = _short_key(gpu_count, model_key) if is_gpu else f"la-{model_key.replace('_', '-').lower()}"
        # Handle collisions (same GPU in multiple regions → pick first)
        if short in catalog:
            continue

        if is_gpu:
            gpu_vram, cpu_arch = _gpu_meta(model_key)
            catalog[short] = {
                "instance_name": _pretty_instance_name(gpu_count, model_key),
                "vcpu":          specs.get("vcpus", 0),
                "cpu_arch":      cpu_arch,
                "memory_gb":     specs.get("memory_gib", 0),
                "gpu_count":     gpu_count,
                "gpu_model":     model_key.split("_")[0],   # base model, e.g. "H100"
                "gpu_memory":    gpu_vram,
                "hourly_price":  hourly_price,
                "availability_zone": az,
            }
        else:
            catalog[short] = {
                "instance_name": it.get("description", type_name),
                "vcpu":          specs.get("vcpus", 0),
                "cpu_arch":      "x86_64",
                "memory_gb":     specs.get("memory_gib", 0),
                "gpu_count":     0,
                "gpu_model":     None,
                "gpu_memory":    0,
                "hourly_price":  hourly_price,
                "availability_zone": az,
            }

    return dict(sorted(catalog.items()))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    try:
        client = LambdaCloudClient()
        response = client.list_instance_types()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    raw_data = response.get("data")
    if raw_data is None:
        print("Error: API response missing 'data' field", file=sys.stderr)
        sys.exit(1)

    output = {"Lambda": build_catalog(raw_data)}

    text = json.dumps(output, indent=2)
    if len(sys.argv) > 1:
        path = sys.argv[1]
        with open(path, "w") as fh:
            fh.write(text + "\n")
        print(f"Wrote {len(output['Lambda'])} instance types to {path}")
    else:
        print(text)


if __name__ == "__main__":
    main()
