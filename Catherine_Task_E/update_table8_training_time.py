"""Update ConvLSTM training times in Table 8 from measured runs."""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
table = ROOT / "Catherine_Task_E/tables/table8_compute_cost.md"
timing = ROOT / "Catherine_Task_E/evaluation/convlstm_h6_training_times.csv"
backup = table.with_suffix(".before_timing_update.md")

if not table.is_file():
    raise FileNotFoundError(table)
if not timing.is_file():
    raise FileNotFoundError(timing)

df = pd.read_csv(timing)
expected = {(3, s) for s in (42, 123, 456)}
expected |= {(1, s) for s in (42, 123, 456)}
found = set(zip(df["kernel_size"], df["seed"]))

if found != expected or len(df) != 6:
    raise ValueError("Expected exactly six H6 training-time records.")

stats = df.groupby("kernel_size")["elapsed_seconds"].agg(
    ["mean", "std", "count"]
)

lines = table.read_text().splitlines()
updated = []
header_index = None
changed = {1: 0, 3: 0}

for line in lines:
    if line.strip().startswith("|"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]

        if any("training time" in c.lower() for c in cells):
            header_index = next(
                i for i, c in enumerate(cells)
                if "training time" in c.lower()
            )

        if header_index is not None and len(cells) > header_index:
            name = cells[0].lower().replace("×", "x")

            if "convlstm" in name:
                kernel = None
                if re.search(r"(?<!\d)3\s*x\s*3(?!\d)", name):
                    kernel = 3
                elif re.search(r"(?<!\d)1\s*x\s*1(?!\d)", name):
                    kernel = 1

                if kernel is not None:
                    avg = stats.loc[kernel, "mean"]
                    sd = stats.loc[kernel, "std"]
                    cells[header_index] = f"{avg:.2f} ± {sd:.2f} s"
                    line = "| " + " | ".join(cells) + " |"
                    changed[kernel] += 1

    updated.append(line)

if changed != {1: 1, 3: 1}:
    raise RuntimeError(
        f"Table format not recognized; no changes saved: {changed}"
    )

if not backup.exists():
    backup.write_text(table.read_text())

note = (
    "\n\n**Training-time measurement:** ConvLSTM wall-clock times "
    "were measured during an independent H6 rerun using 20 epochs "
    "and seeds 42, 123, and 456. Values are mean ± sample SD. "
    "Other models' historical training times were not recorded. "
    "These timings are not directly comparable with models "
    "trained under different workloads or environments.\n"
)

content = "\n".join(updated).rstrip() + "\n"

if "**Training-time measurement:**" not in content:
    content += note

table.write_text(content)

print("Updated:", table)
print("Backup:", backup)
print("\nConvLSTM training times:")
print(stats.to_string(float_format=lambda x: f"{x:.2f}"))
