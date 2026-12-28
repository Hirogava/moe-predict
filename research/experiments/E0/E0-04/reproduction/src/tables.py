"""Generate the numerical appendix from the analytical tables."""
from pathlib import Path
import csv,json
a=Path('analysis')
def read(name):
    with open(a/(name+'.csv'),encoding='utf8')as f:return list(csv.DictReader(f))
