"""A drafter pack with its q8_0 matrices as iq4_nl: pack_iq4nl.py IN.pack OUT.pack [REGEX] (only the matrices whose
name matches REGEX, if given)"""

import sys

from dflash2 import Pack

if len(sys.argv) not in (3, 4):
    sys.exit("usage: pack_iq4nl.py IN.pack OUT.pack [REGEX]")
Pack(sys.argv[1]).to_iq4nl(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None)
