"""Read the percussion example's final successful WAV record from stderr."""
import json
import math

PREFIX = "percussion_wav_receipt "
WAV_COMMANDS = {
    f"{piece}-{output}"
    for piece in ("splash", "drum", "drum-modal", "drum-stretch", "snare", "snare-off", "hihat")
    for output in ("wav", "mic")
}


def read_receipt(stderr: str) -> dict:
    records = [line[len(PREFIX):] for line in stderr.splitlines() if line.startswith(PREFIX)]
    if len(records) != 1:
        raise ValueError(f"expected one percussion WAV receipt, found {len(records)}")
    receipt = json.loads(records[0])
    if (not isinstance(receipt, dict)
            or receipt.get("schema") != "frankensim-percussion-wav-receipt-v1"
            or receipt.get("bench_verdict") != "not_run"):
        raise ValueError("unsupported percussion WAV receipt or invalid initial verdict")
    command = receipt.get("command")
    if not isinstance(command, str) or command not in WAV_COMMANDS:
        raise ValueError("invalid percussion WAV command")
    if (type(receipt.get("sample_rate_hz")) is not int or receipt["sample_rate_hz"] != 48000
            or type(receipt.get("frames")) is not int or not 1 <= receipt["frames"] <= 480000
            or type(receipt.get("structural_mode_count")) is not int or receipt["structural_mode_count"] < 0):
        raise ValueError("invalid percussion WAV frame, rate or structural mode count")
    band = receipt.get("fitted_acoustic_band_hz")
    if (not isinstance(band, list) or len(band) != 2
            or any(type(hz) not in (int, float) or not math.isfinite(hz) for hz in band)
            or not 0 < band[0] < band[1] < receipt["sample_rate_hz"] / 2):
        raise ValueError("invalid fitted acoustic band")
    return receipt
