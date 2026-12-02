"""
execute_notebook_cells.py - Sequentially executes code cells of notebooks/LSTM_GWO.ipynb
and records stdout/stderr as cell outputs with proper execution counts.
"""

import os
import sys
import io
import json
import traceback

# Setup stdout redirection
nb_path = "notebooks/LSTM_GWO.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Global execution context
global_scope = {"__file__": os.path.abspath(nb_path)}

execution_count = 1

for cell_idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue

    source = "".join(cell["source"])
    print(f"Executing Cell {cell_idx} ...")

    # Capture stdout
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    sys.stdout = captured_stdout
    sys.stderr = captured_stderr

    try:
        exec(source, global_scope)
        success = True
    except Exception as e:
        traceback.print_exc(file=captured_stderr)
        success = False
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

    stdout_text = captured_stdout.getvalue()
    stderr_text = captured_stderr.getvalue()

    outputs = []
    if stdout_text:
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": [line + "\n" for line in stdout_text.splitlines()]
        })
    if stderr_text:
        outputs.append({
            "name": "stderr",
            "output_type": "stream",
            "text": [line + "\n" for line in stderr_text.splitlines()]
        })

    cell["execution_count"] = execution_count
    cell["outputs"] = outputs
    execution_count += 1

    if not success:
        print(f"Error in Cell {cell_idx}: {stderr_text}")
        break

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook successfully executed and populated with outputs!")
