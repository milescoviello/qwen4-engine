# m5vocab.py - a draft vocabulary for Mistral 5 Nano's MTP head: the token ids of the model's own greedy picks in
# m5taps data (PREFIX.ids: int32 pairs of token, pick; a separator row has token -1), most frequent first, as int32.
# usage: python m5vocab.py OUT.i32 PREFIX [PREFIX ...]
import sys

import numpy as np

V = 262144


def main():
    if len(sys.argv) < 3:
        sys.exit('usage: m5vocab.py OUT.i32 PREFIX [PREFIX ...]')
    counts = np.zeros(V, np.int64)
    for prefix in sys.argv[2:]:
        pairs = np.fromfile(prefix + '.ids', dtype=np.int32).reshape(-1, 2)
        picks = pairs[pairs[:, 0] >= 0, 1]
        counts += np.bincount(picks, minlength=V)
    seen = np.nonzero(counts)[0]
    order = seen[np.lexsort((seen, -counts[seen]))]
    order.astype(np.int32).tofile(sys.argv[1])
    print(f'{len(order)} tokens from {int(counts.sum())} picks; the first 16384 cover '
          f'{counts[order[:16384]].sum() / counts.sum():.4f}', file=sys.stderr)


if __name__ == '__main__':
    main()
