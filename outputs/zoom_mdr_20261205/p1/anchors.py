"""Single public-stem parser and full-timeline anchor substitution."""
import re
import numpy as np

TIME = re.compile(r'(?<![\w:.])(?:\d{1,3}:[0-5]\d:[0-5]\d|\d{1,3}:[0-5]\d)(?![\w:]|\.\d)')
OPTIONS = re.compile(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*')
CLOCK = re.compile(r'(?<![A-Za-z])[ap]\.?m\.?\b|\b(?:o.clock|clock (?:on the wall )?(?:reads|shows|strikes)|wall.clock|local time|time of day|military time|noon|midnight|(?-i:[A-Z]{1,2}[DS]T)|GMT|UTC)\b|\bwatch\s+(?:reads|shows)\b',re.I)

def parse(stem):
    stem=OPTIONS.split(stem,maxsplit=1)[0]
    if CLOCK.search(stem):
        return None
    times=list(TIME.finditer(stem))
    if any(re.match(r'\s+(?:on (?:the|a) (?:clock|watch)|in the (?:morning|evening|afternoon)|at night)\b',
                    stem[m.end():],re.I) for m in times):
        return None
    def seconds(m):
        v=0
        for part in m.group().split(':'):
            v=60*v+int(part)
        return v
    if len(times)==1:
        # A malformed second endpoint makes a range ambiguous.
        if re.search(r'\d:\d',TIME.sub('',stem)):
            return None
        return seconds(times[0])
    if len(times)==2:
        first,last=times
        sep=stem[first.end():last.start()].strip()
        if not (re.fullmatch(r'[-–—~]|to|through|until',sep,re.I) or
                sep==',' and stem[:first.start()].rstrip().endswith('[') or
                sep.lower()=='and' and re.search(r'\bbetween\s*\[*$',stem[:first.start()],re.I)):
            return None
        a,b=seconds(first),seconds(last)
        return (a+b)/2 if a<=b else None
    return None

def select(stem,timeline,pool,scores,z):
    t=parse(stem)
    if t is None:
        return None,None,z
    matches=[c['clip_id'] for c in timeline if c['start_time']<=t<c['end_time']]
    if t==timeline[-1]['end_time']:
        matches=[timeline[-1]['clip_id']]
    if len(matches)!=1:
        return t,None,z
    anchor=matches[0]
    if anchor in z:
        return t,anchor,z
    rank={c:i for i,c in enumerate(pool)}
    keep=max(z,key=lambda c:(scores[rank[c]],-rank[c]))
    return t,anchor,sorted([anchor,keep],key=lambda c:rank.get(c,len(pool)))
