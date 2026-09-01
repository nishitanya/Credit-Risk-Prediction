"""Run the complete project in order."""
import subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
for script in ["part1_data_preparation.py", "model_development.py", "validation.py", "sql_analysis.py", "build_report.py"]:
    print(f"\n=== Running {script} ===")
    subprocess.run([sys.executable, str(root / "src" / script)], check=True, cwd=root)
print("\nComplete project run finished successfully.")
