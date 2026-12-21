from pathlib import Path

from datasets import historical
from experiment import run_all, save

if __name__ == "__main__":
    folder = Path("history")
    rows = run_all(historical(), folder, True, True)
    save(rows, folder)
