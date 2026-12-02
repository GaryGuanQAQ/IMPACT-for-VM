"""Select IMPACT image, annotation and output folders using Windows dialogs."""
from pathlib import Path
from tkinter import Tk, filedialog, simpledialog
import subprocess
import sys


def choose(title: str) -> str:
    selected = filedialog.askdirectory(title=title, mustexist=True)
    if not selected:
        raise SystemExit("Selection cancelled")
    return selected


root = Tk()
root.withdraw()
root.attributes("-topmost", True)
images = choose("Select the folder containing original 3D CT images")
labels = choose("Select the folder containing matching 3D annotations")
output = filedialog.askdirectory(title="Select a folder for prepared data and split")
if not output:
    raise SystemExit("Selection cancelled")
patient_regex = simpledialog.askstring(
    "Patient grouping",
    "Optional patient-ID regex. Leave blank if one scan equals one patient.\n"
    "If a patient has several scans, use a capture group, e.g. ^(P\\d+)_",
    parent=root,
) or ""
root.destroy()
command = [
    sys.executable,
    str(Path(__file__).with_name("train_swinunetr.py")),
    "prepare",
    "--images", images,
    "--labels", labels,
    "--output", output,
]
if patient_regex:
    command.extend(["--patient-regex", patient_regex])
raise SystemExit(subprocess.call(command))
