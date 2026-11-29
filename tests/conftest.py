import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # tests use dataset paths relative to the project root

LOW_IMAGE = os.path.join("dataset", "lol_dataset", "eval15", "low", "1.png")
HIGH_IMAGE = os.path.join("dataset", "lol_dataset", "eval15", "high", "1.png")
