"""Release policy for the replay-trained adapter. Require a registry statistic and research context."""
import re
from typed_policy import normalize,partner
from intent import choose
def check(row,proposal,default=True):
    s=normalize(row['question'])
    role=partner(s,row['study'])
    has=lambda pat:bool(re.search(pat,s))
    # Decline explicit clinical, person-level, unsupported time or scope requests.
    if has(r'\b(clinical|therapy|diagnos\w*|treatment|treatments|individual risk|medication|single child|one family|my|your child|dose|prescription|prevalence|individual data|medical|years?|36 months?|months? 36|6 months?|baseline only|median|sex|gender|identify a|specific child|every child separately|diagnostic|screening|for one|causal|causation|intervention|disease)\b'):
        return 'X0','outside study'
    if role is None:return '--','unclear scope'
    if row['study']=='tokyo' and has('face|object|fusion|parent|examiner'):return 'X0','outside study'
    stats=re.sub(r'\btreating (?:each|every) (?:infant|child|pair|observation|record)\b','weighting each observation',s)
    stats=re.sub(r'\b(?:individually|separately)\b','separately',stats)
    stats=re.sub(r'\bprevents? (?:any )?worsening\b','ensures non worsening',stats)
    key,reason=choose(dict(question=stats,study=row['study']),proposal,default)
    if key=='X0':return key,reason
    # Only an unambiguous enumeration can override a proposed measurement.
    unit=has(r'\b(number|numbers|how many|quantity|count|tally|sample size|denominator|headcount|deduplicat\w*|total|how large|matched pair statistics)\b')
    paired=has(r'\b(pairs?|comparisons?|units|paired|dyads?|role combinations|pairings?|matches|row count)\b')
    people=has(r'\b(people|participants?|children|child|infants?|babies|subjects?|toddlers?|headcount)\b')
    error=has(r'error|mse|loss|worse|worsen|degrad|higher|larger|increase|raise|less accurate|harm|more than|exceed|feasible|overrun|correction|guarantee|project|accuracy|time budget|100|difference in')
    if unit and not error and (people or paired):
        if key[0] in 'AB':return key,reason
        if paired and not has(r'\b(distinct|different|unique) (children|subjects|infants|participants)'):return 'B'+role,'enumerated records'
    if proposal=='X0':return '--','model abstained'
    op=proposal[0]
    if op in 'AB' and not (unit or has('count|sample|participants|infants|matched|how many|paired|headcount|comparisons')):return '--','missing enumeration'
    if op in 'CDE' and not has('share|correction|total|exceed|budget|pair|projection|guarantee|feasib|protect|impossible|simultaneous|proof|overrun|repair|certificate|more than|100|time point|matches|changes|loss|admissible|universal|comparisons|get worse|degraded|projection|percent of'):return '--','missing constraint'
    if op in 'LMN' and not has('squar|mse|quadratic|joint|trajectory loss|change loss|loss of|loss .*chang|error in change|change error|fusion|transformer'):return '--','missing loss measure'
    if op in 'FGHIJK':
        if not has(r'\b(change\w*|difference\w*|shift\w*|gain|trend\w*|bias|trajectory|move\w*|variation|alteration|increase|decrease|subtract|delta|between|across|differ\w*|overstate\w*|minus|errors?|discrepancy)\b'):return '--','missing contrast'
        if not has(r'\b(looking|gaze|faces?|facial|objects?|left|right|shares?)\b'):return '--','missing gaze target'
        if reason=='default human' and op in 'FGIJ':return key,reason
        if not default and reason=='default human':return '--',reason
    if row['study']=='tokyo' and op=='N':return '--','outside study'
    if key=='--' and reason in ('outside measurement vocabulary','unrecognised operation','missing guarantee','unanchored loss','unanchored bias','missing loss'):return '--',reason
    return op+role,'trained proposal with explicit scope'
