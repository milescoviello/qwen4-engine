"""Long-context items: a long dated ledger (transfers between accounts, reversals and corrections of them, team
leads changing, and many unrelated records), and questions that need many of its facts combined. The answers come
from replaying the generator's own events. Each document goes in the system prompt, so its questions share the read."""

import random

TAIL = "\n\nEnd your reply with one final line of the form `ANSWER: <answer>` and nothing after it."
MAX_TOKENS = 16000
CHARS_PER_TOKEN = 3.31  # the generated prose under the model's tokenizer (measured with q4serve render)
START = 1000

FIRST = ["Ada", "Bram", "Cleo", "Dov", "Esme", "Finn", "Greta", "Hugo", "Ines", "Jory", "Kaia", "Lev", "Mira",
         "Nils", "Oona", "Pavel", "Quin", "Rosa", "Sven", "Tilde", "Ugo", "Vera", "Wim", "Xena", "Yuri", "Zora"]
LAST = ["Abara", "Bexley", "Corvo", "Dunmore", "Eskel", "Faro", "Gallo", "Hask", "Ilves", "Jandl", "Kovar", "Lusk",
        "Marrow", "Nedd", "Ostrom", "Pell", "Quarry", "Roan", "Sallow", "Tarn"]
TEAMS = ["Atlas", "Beacon", "Cinder", "Delta", "Ember", "Fjord", "Garnet", "Harbor", "Iris", "Juniper", "Kestrel",
         "Lumen"]
NOISE = [
    "The {team} team met in room {n} to go over the quarterly plan; no decisions were recorded.",
    "{person} filed a facilities request: the lights on floor {n} flicker in the afternoon.",
    "Inventory count for warehouse {n}: {m} crates of fasteners, {k} pallets of cable, all as expected.",
    "{person} gave a short talk on keeping notes tidy; about {m} people attended.",
    "The shuttle between sites ran {k} minutes late in the morning because of road works.",
    "{person} reviewed the safety checklist for the {team} lab and found nothing to change.",
    "Weather: light rain, {m} millimetres, wind from the {d}. Outdoor work went ahead.",
    "The cafeteria menu changed: soup of the day is now lentil, and the {team} team asked for more bread.",
    "{person} renewed a software licence for {m} seats; the vendor sent the invoice to procurement.",
    "A visitor group of {k} people toured the {team} workshop and asked about the old printing press.",
]


def names(rng, k):
    out = set()
    while len(out) < k:
        out.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    return sorted(out)


def ledger(rng, tokens):
    """events (day, text) and the state to answer from: transfers by ref, reversals, corrections, leads by day"""
    accounts = [f"{a}-{rng.randint(100, 999)}" for a in ["ACC"] * 30]
    accounts = sorted(set(accounts))
    people = names(rng, 40)
    days = 360
    lines, transfers, leads = [], {}, []
    ref = 1000
    target_chars = int(tokens * CHARS_PER_TOKEN)
    size, day = 0, 1
    while size < target_chars:
        day = min(days, day + (1 if rng.random() < 0.08 else 0))
        r = rng.random()
        if r < 0.10:
            a, b = rng.sample(accounts, 2)
            amt = rng.choice([rng.randint(10, 400), rng.randint(400, 2000)])
            ref += rng.randint(1, 9)
            transfers[ref] = dict(day=day, src=a, dst=b, amt=amt, reversed=False)
            text = f"Day {day}: transfer ref {ref}, {amt} credits from account {a} to account {b}."
        elif r < 0.115 and transfers:
            k = rng.choice(list(transfers))
            if transfers[k]["reversed"]:
                continue
            transfers[k]["reversed"] = True
            text = f"Day {day}: the transfer with ref {k} was reversed in full; treat it as never made."
        elif r < 0.13 and transfers:
            k = rng.choice(list(transfers))
            amt = rng.randint(10, 2000)
            transfers[k]["amt"] = amt
            text = f"Day {day}: correction to ref {k}: the amount should read {amt} credits."
        elif r < 0.16:
            team, who = rng.choice(TEAMS), rng.choice(people)
            leads.append((day, team, who))
            text = f"Day {day}: {who} takes over as lead of the {team} team."
        else:
            text = f"Day {day}: " + rng.choice(NOISE).format(
                team=rng.choice(TEAMS), person=rng.choice(people), n=rng.randint(1, 40), m=rng.randint(2, 300),
                k=rng.randint(2, 30), d=rng.choice(["north", "south", "east", "west"]))
        lines.append(text)
        size += len(text) + 1
    return accounts, lines, transfers, leads, day


def balance(acc, transfers):
    b = START
    for t in transfers.values():
        if not t["reversed"]:
            b += t["amt"] * ((t["dst"] == acc) - (t["src"] == acc))
    return b


def lead_on(team, day, leads):
    who = [w for d, t, w in leads if t == team and d <= day]
    return who[-1] if who else "nobody"


def big_sent(acc, d1, d2, transfers, cut):
    return sum(1 for t in transfers.values()
               if not t["reversed"] and t["src"] == acc and d1 <= t["day"] <= d2 and t["amt"] > cut)


def document(rng, tokens, k):
    accounts, lines, transfers, leads, last = ledger(rng, tokens)
    doc = ("Below is the operations log of a company for one year, one line per record, in order. Every account "
           f"starts the year with {START} credits. Transfers move credits between accounts; a reversed transfer counts "
           "as never made; a correction replaces a transfer's amount.\n\n" + "\n".join(lines))
    qs = []
    used = [a for a in accounts if any(t["src"] == a or t["dst"] == a for t in transfers.values())]
    for a in rng.sample(used, min(2, len(used))):
        qs.append((f"What is the balance of account {a} at the end of the log?", str(balance(a, transfers))))
    team = rng.choice(sorted({t for _, t, _ in leads}) or TEAMS)
    day = rng.randint(last // 3, last)
    qs.append((f"Who was the lead of the {team} team at the end of day {day}? Give the full name, or `nobody` if "
               f"the team had no lead by then.", lead_on(team, day, leads)))
    a = rng.choice(used)
    d1 = rng.randint(1, max(1, last // 2))
    d2 = rng.randint(d1, last)
    qs.append((f"How many transfers of more than 500 credits did account {a} send from day {d1} to day {d2}, "
               f"inclusive? Count each transfer with its corrected amount, and leave out reversed ones.",
               str(big_sent(a, d1, d2, transfers, 500))))
    return doc, qs[:k]


def items(seed, sizes=(100000, 100000, 230000, 230000), per_doc=4):
    rng = random.Random(f"long-{seed}")
    out = []
    for n, tokens in enumerate(sizes):
        doc, qs = document(rng, tokens, per_doc)
        for j, (q, a) in enumerate(qs):
            out.append(dict(id=f"long-{tokens // 1000}k-{n}-{j}", part="long", system=doc, prompt=q + TAIL,
                            answer=a, max_tokens=MAX_TOKENS))
    return out


def selftest():
    """the answers against a second replay that walks the log text itself; returns the failures"""
    import re
    rng = random.Random(3)
    bad = []
    for _ in range(3):
        accounts, lines, transfers, leads, last = ledger(rng, 20000)
        amt, src, dst, gone = {}, {}, {}, set()
        lead = {}
        for ln in lines:
            m = re.match(r"Day (\d+): transfer ref (\d+), (\d+) credits from account (\S+) to account (\S+)\.", ln)
            if m:
                amt[m[2]], src[m[2]], dst[m[2]] = int(m[3]), m[4], m[5]
            m = re.match(r"Day \d+: the transfer with ref (\d+) was reversed", ln)
            if m:
                gone.add(m[1])
            m = re.match(r"Day \d+: correction to ref (\d+): the amount should read (\d+)", ln)
            if m:
                amt[m[1]] = int(m[2])
            m = re.match(r"Day \d+: (.+) takes over as lead of the (\w+) team\.", ln)
            if m:
                lead[m[2]] = m[1]
        for a in accounts:
            b = START + sum(amt[k] * ((dst[k] == a) - (src[k] == a)) for k in amt if k not in gone)
            if b != balance(a, transfers):
                bad.append(f"balance {a}")
        for team, who in lead.items():
            if lead_on(team, last, leads) != who:
                bad.append(f"lead {team}")
    return bad
