"""Run every example in sequence:  python examples/run_all_examples.py"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name in ["grayscale_example", "rgb_example", "folder_input_example",
             "csv_input_example", "json_input_example", "array_input_example"]:
    print(f"\n\n################ {name} ################")
    runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")
