"""Launch a declared block range, recording background hardware status at 5-second intervals."""
import subprocess as sp,sys,json
from pathlib import Path
assert json.loads(Path('analysis/settings.json').read_text())['eligible']
tag=sys.argv[1]
with Path('logs',tag+'-gpu.csv').open('x') as out:
    telemetry=sp.Popen(['nvidia-smi','--query-gpu=timestamp,temperature.gpu,clocks.current.sm,clocks.current.memory,pcie.link.gen.current,pcie.link.width.current,memory.free,power.draw,utilization.gpu','--format=csv,nounits','-l','5'],stdout=out,creationflags=sp.CREATE_NO_WINDOW)
    try:
        rc=sp.call([sys.executable,'-u','src/work.py','pilot',*sys.argv[1:]])
    finally:
        if telemetry.poll() is None:telemetry.terminate()
        telemetry.wait()
sys.exit(rc)
