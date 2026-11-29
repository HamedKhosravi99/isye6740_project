"""Build a reproducibility table using recorded training metadata."""

from pathlib import Path
from collections import defaultdict
import re

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "Catherine_Task_E"
TABLE = TASK / "tables/table8_compute_cost.md"

# Training log filename prefixes.
FAMILIES = {
    "ConvLSTM 3x3": r"^convlstm-k3-H\d+-seed\d+-e20\.log$",
    "ConvLSTM 1x1": r"^convlstm-k1-H\d+-seed\d+-e20\.log$",
    "U-Net 3x3": r"^unet-k3-H\d+-seed\d+\.log$",
    "U-Net 1x1": r"^unet-k1-H\d+-seed\d+\.log$",
    "LSTM": r"^temporal-lstm-H\d+-seed\d+\.log$",
    "TCN": r"^temporal-tcn-H\d+-seed\d+\.log$",
}

log_files = list(ROOT.glob("*.log"))
if (TASK / "logs").exists():
    log_files += list((TASK / "logs").rglob("*.log"))

parameter_pattern = re.compile(
    r"\b(?:Parameters|Trainable parameters|Num params)"
    r"\s*[:=]\s*([\d,]+)",
    re.IGNORECASE,
)

gpu_pattern = re.compile(
    r"\bGPU\s*:\s*(.+)",
    re.IGNORECASE,
)

results = {}

for model, filename_pattern in FAMILIES.items():
    params = set()
    hardware = set()
    matched = []

    for path in log_files:
        if not re.match(filename_pattern, path.name):
            continue

        matched.append(path)

        content = path.read_text(errors="replace")

        for value in parameter_pattern.findall(content):
            params.add(int(value.replace(",", "")))

        for value in gpu_pattern.findall(content):
            hardware.add(value.strip())

    # Do not silently select a parameter count if logs disagree.
    if len(params) == 1:
        param_text = f"{next(iter(params)):,}"
    elif len(params) > 1:
        param_text = "CONFLICT: " + ", ".join(
            str(x) for x in sorted(params)
        )
    else:
        param_text = "Not recorded"

    if len(hardware) == 1:
        hardware_text = next(iter(hardware))
    elif len(hardware) > 1:
        hardware_text = "; ".join(sorted(hardware))
    else:
        hardware_text = "GPU model not recorded"

    results[model] = {
        "parameters": param_text,
        "hardware": hardware_text,
        "logs": len(matched),
    }

    print(
        f"{model:17s} | "
        f"params={param_text:15s} | "
        f"logs={len(matched):2d} | "
        f"hardware={hardware_text}"
    )

# Preserve the previous version before rewriting.
if TABLE.exists():
    backup = TABLE.with_suffix(".md.bak")
    backup.write_text(TABLE.read_text())
    print("\nBackup:", backup)

lines = [
    "# Table 8. Model Compute and Reproducibility",
    "",
    "| Model | Trainable parameters (logged) | Training budget | Hardware (logged) | Training time |",
    "|---|---:|---|---|---|",
]

for model in FAMILIES:
    item = results[model]

    lines.append(
        f"| {model} "
        f"| {item['parameters']} "
        f"| 20 epochs × 3 seeds × 5 horizons "
        f"| {item['hardware']} "
        f"| Not recorded |"
    )

lines += [
    "| Bayesian county IND/BYM | Not directly comparable "
    "| 500 SVI steps per component | CPU | Not recorded |",
    "| Bayesian region IND/BYM | Not directly comparable "
    "| 500 SVI steps per component | CPU | Not recorded |",
    "",
    "**Spatial hold-out:** ConvLSTM 3x3 and 1x1, "
    "5 geographic folds, seed 42, up to 20 epochs per fold, "
    "NVIDIA RTX A4000.",
    "",
    "**Notes:**",
    "",
    "- Neural network parameter counts are extracted from training logs.",
    "- Hardware is reported only when supported by logs or the documented execution setup.",
    "- The Bayesian hurdle models were fitted separately for occurrence and positive rainfall amount.",
    "- Bayesian latent dimensions are not directly comparable to neural network trainable parameter counts.",
    "- No reliable elapsed training times were found in the initial log audit.",
    "- Epoch counts describe the maximum training budget, not necessarily the best checkpoint epoch.",
    "",
]

TABLE.write_text("\n".join(lines))

print("\nUpdated:", TABLE)
print("\n=== FINAL TABLE 8 ===")
print(TABLE.read_text())
