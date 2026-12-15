"""A drafter pack with its q8_0 matrices as iq4_nl: pack_iq4nl.py IN.pack OUT.pack"""

import sys

from dflash2 import Pack

if len(sys.argv) != 3:
    sys.exit("usage: pack_iq4nl.py IN.pack OUT.pack")
Pack(sys.argv[1]).to_iq4nl(sys.argv[2])
