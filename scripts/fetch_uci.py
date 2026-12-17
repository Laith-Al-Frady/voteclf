"""Download HAR and HAPT without training. Optional: the other commands do it too.

    python scripts/fetch_uci.py            # both
    python scripts/fetch_uci.py har
"""

import os
import sys
from pathlib import Path

from voteclf.fetch import main

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    main(sys.argv[1:])
