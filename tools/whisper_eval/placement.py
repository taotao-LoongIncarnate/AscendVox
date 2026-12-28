"""Record software-visible placement. This cannot establish physical exclusivity."""
from .plan import require


def cuda_inventory(backend):
    """Query only the single visible ordinal in the isolated Linux CT2 worker."""
    import ctypes as c

    require(backend.get_cuda_device_count() == 1, "expose one CUDA device")
    driver = c.CDLL("libcuda.so.1")

    def call(name, *args):
        function = getattr(driver, name, None)
        require(function is not None, "missing CUDA driver entry point " + name)
        status = function(*args)
        require(status == 0, f"CUDA inventory failed at {name} ({status})")

    count, device, api, major, minor = (c.c_int() for _ in range(5))
    name = c.create_string_buffer(256)
    total = c.c_size_t()
    call("cuInit", 0)
    call("cuDeviceGetCount", c.byref(count))
    require(count.value == 1, "CUDA driver and CTranslate2 disagree on the visible device count")
    call("cuDeviceGet", c.byref(device), 0)
    call("cuDeviceGetName", name, len(name), device)
    call("cuDeviceTotalMem_v2", c.byref(total), device)
    call("cuDriverGetVersion", c.byref(api))
    # CUDA Driver API CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_{MAJOR,MINOR}.
    call("cuDeviceGetAttribute", c.byref(major), 75, device)
    call("cuDeviceGetAttribute", c.byref(minor), 76, device)
    return dict(visible=count.value, ordinal=0, name=name.value.decode("utf8"), total_bytes=total.value,
                driver_api=api.value, compute_capability=[major.value, minor.value],
                supported_compute_types=sorted(backend.get_supported_compute_types("cuda", 0)))


def validate(evidence):
    device = evidence["device"]
    if device == "cuda":
        card = evidence.get("cuda")
        require(isinstance(card, dict) and type(card.get("ordinal")) is int and card["ordinal"] == 0
                and type(card.get("visible")) is int and card["visible"] == 1
                and isinstance(card.get("name"), str) and card["name"].strip()
                and type(card.get("total_bytes")) is int and card["total_bytes"] > 0
                and type(card.get("driver_api")) is int and card["driver_api"] > 0,
                "missing single-device CUDA driver report")
        cc = card["compute_capability"]
        modes = card["supported_compute_types"]
        require(isinstance(cc, list) and len(cc) == 2 and all(type(v) is int for v in cc)
                and cc[0] > 0 and cc[1] >= 0 and isinstance(modes, list)
                and all(isinstance(m, str) for m in modes) and sorted(set(modes)) == modes
                and evidence["compute_type"] in modes and evidence["arithmetic"] == evidence["compute_type"],
                "unsupported or changed CUDA compute type")
    else:
        require("cuda" not in evidence, "CUDA details on a non-CUDA arm")
        if device == "npu":
            if evidence.get("compute_type") == "float32":
                flags=evidence.get("runtime",{}).get("npu_hf32")
                require(evidence.get("arithmetic")=="fp16_storage_float32_compute"
                        and isinstance(flags,dict) and set(flags)=={"conv","matmul"}
                        and all(v is False for v in flags.values()),
                        "missing NPU FP32 evidence or HF32 enabled")
            host = evidence["host"]
            require(host["device"] == "npu" and all(isinstance(host[k], str)
                    and host[k].strip().lower() not in ("", "cpu", "simulation") for k in ("name", "card"))
                    and host["torch_npu"]
                    and type(host["total_bytes"]) is int and host["total_bytes"] > 0,
                    "missing Ascend runtime report")
        else:
            require(device == "cpu", "unsupported device")


def stable_binding(evidence):
    """Keep initial free memory in each record but exclude it from the method fingerprint."""
    if evidence["device"] == "npu" and "host" in evidence:
        host = {k: v for k, v in evidence["host"].items() if k != "free_bytes"}
        return dict(evidence, host=host)
    return evidence
