# The hard benchmark

What a change does to the served model's results, time and speed, on work it cannot ace. `tools/check.sh` holds the
engine to the reference token by token; this holds the whole stack (engine, sampling, loop guard, server, client) to
what it gets done. Results, wall time and the server's own speed counters come from the same run, so a change that is
faster but answers worse, loops or runs on fails here.

## Parts

All answers are computed by code, from a seed; nothing is hand-graded or hand-written.

| part | items | what | graded by |
|---|---|---|---|
| math | 24 | logic grids (6 houses, 5 attributes, a minimal clue set), constrained string counts, random-walk hitting times, dice spreads, gcd/lcm pair counts, toll roads with discount tickets, modular power towers, stone games with splits | the last `ANSWER:` line, exact (`hardmath.py`) |
| code | 8 | contest problems in Python: distinct palindromes, fewest changes to increase, bounded-spread subarrays, grid paths through walls, digit sums, far-apart tree vertices, longest common substring, spanning trees mod a prime | 25 small hidden tests against a brute force, 3 large ones under a 10 s limit, in a sandbox (`hardcode.py`) |
| long | 16 | four generated operation logs (about 108k and 230k tokens), questions that combine many scattered facts: balances after transfers, reversals and corrections; who led a team on a day; counts in a window | exact answer (`hardlong.py`) |
| agent | 4 | Claude Code against the server on small repositories with a README spec and code that meets it in part (bugs, a missing feature) | hidden unit tests, all must pass (`hardagent.py`) |

Each generator is checked by `hard.py selftest`: every family's truth against a second method (DP against brute
force, the grid solver against enumeration, a closed form against counting, the ledger replayed from its own text),
each fast reference against a brute force, each agent task's hidden tests passing on its reference and failing on the
code it ships. `tools/check.sh` runs it.

## Running

Serve the model as it is used (four sessions sharing the context budget, the loop guard on), then:

    python3 bench/hard.py run --url http://127.0.0.1:PORT --out run.json
    python3 bench/hard.py report run.json --base base.json

`run` sends four items at a time (four sessions busy, so the multi-session path is what is measured), writes the run
after each part, and prints the report. A full run takes about an hour. `--parts` picks parts, `--seed` another set of
items (keep the seed to compare runs). Model code runs under `bwrap` (read-only system, no network, no home); the
agent part runs Claude Code in temporary directories with its permission prompts skipped.

## Report and gates

Per part: items solved with a 95% interval, minutes, solved per hour, output tokens, decode and prompt reading tok/s
and tokens a round (from the server's totals over the part), replies cut at max_tokens (or agent timeouts), and the
share of filler words in the reasoning. The headline is items solved per hour of wall time.

With `--base`, the run is compared with a saved baseline run of the same seed (for a release, the installed build's
run), and fails (exit 1) if:

- it lost items beyond chance: a one-sided exact test on the items one run solved and the other did not, at 5%;
- it gained no items beyond chance (the same test the other way) and still did the same work slower: wall time over
  105% of the baseline's (a runaway or a loop costs time for nothing), or a part's decode speed below 97% of it.

A run that gains items beyond chance passes whatever its speed: the owner's rule is that a better benchmark is worth
the time.

A part's prompt-reading rate is reported but not gated: it moves with the decode work beside its prompts in the same
steps. The merge gate's replays ([AGENTS.md](../AGENTS.md)) gate prompt reading.

## Real Claude Code runs

`gate.py` runs Claude Code against a q4serve it starts with the served settings (four sessions of up to 1M sharing the
budget, VRAM fitted, the loop guard on, a park folder), its window the server's less 48k:

    python3 bench/gate.py four Q4SERVE TOTAL four.json    # four agents at once, sharing TOTAL cells
    python3 bench/gate.py one Q4SERVE TOTAL one.json      # one agent, the 1M window
    python3 bench/gate.py upgrade OLD NEW upgrade.json    # a conversation OLD parked when stopped goes on in NEW

Each agent reads every listed source file of a llama.cpp checkout (`LLAMA_CPP_DIR`) in full (about 250k tokens each for
`four`, 500k for `one`) and writes notes; then `/compact`, and a question it can answer only from the compacted session.
A run fails unless every agent finishes and both steps after it work. It reports tokens read again, compactions,
conversations refused or parked for room, loops closed, replies cut at max_tokens, decode speed, and the engine's RAM:
its peak, and with the budget full (every cell's 5,760 bytes of host K/V, file and shared pages at their peak, other
memory as after loading), and the least RAM the system had available during the run. `upgrade` passes when NEW serves
the next turn from OLD's file. A run's folder, with the park files, is made under `TMPDIR`: it must be on disk with room
(below the free-disk floor nothing parks).
