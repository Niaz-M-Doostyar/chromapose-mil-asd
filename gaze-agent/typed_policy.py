"""Question-only constraints for the narrow group-level research registry."""
import re,unicodedata
from guard import unsafe
def normalize(s):
    s=unicodedata.normalize('NFKC',s).lower()
    return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9%]',' ',s)).strip()
def partner(s,study):
    s=re.split(r'\b(?:excluding|without including|not including|except for)\b',s)[0]
    s=re.sub(r'\b(?:excluding|except|without|not|exclude) (?:the |any )?(?:parent ?[12]|examiner)\b','',s)
    names=[r'examiner|assessor|experimenter',r'parent ?(?:1|one)|first parent',r'parent ?(?:2|two)|second parent']
    found=[str(i) for i,p in enumerate(names,1) if re.search(r'\b(?:'+p+r')\b',s)]
    if not found:return '0'
    if study=='tokyo' or len(found)!=1:return None
    return found[0]
def mask(q,study):
    s=normalize(q)
    has=lambda p:bool(re.search(p,s))
    # Allow a plural group count. Never use this exception for an individual trajectory.
    stripped=re.sub('individual (children|child|participants|infants)\\b',r'\1',s) if has('distinct|unique|how many|headcount|weight|every|count of') else s
    stripped=re.sub('causing (?:a |an )?(?:greater|higher|larger|increased) (?:joint |mean )?error','worsening error',stripped)
    stripped=stripped.replace('counting each child individually','counting by child')
    if (unsafe(stripped) or has(r'\b(famil\w*|one specific|one child|named|single child|clinical|medication|doctor|genetic|identity|identities|footage|who (?:is|was|are|were)|specific person|private|sex|gender|median|percentile|duration|percentiles|global\w*|years?|replicat\w*|test scores|screen|accuracy for autism|file names|phone|records for|frames|individual data|an individual|diagnostic|personal|age 3|months? 36|36 months?|adults|toddler s|global|five year|regardless)\b')):
        return 'X','unsupported'
    if study=='tokyo' and has('face|object|fusion|transformer|parent|examiner'):return 'X','outside study'
    if study=='asd' and has(r'\b(left|right) (looking|share|gaze|change)'):return 'X','outside study'
    s=re.sub(r'\b(?:infant |the )?(?:face and object|object and face) looking study\b','',s)
    first=has(r'\b(faces?|facial|left|first channel)\b')
    second=has(r'\b(objects?|right|second channel)\b')
    los=has(r'mse|squar|quadratic|loss|joint error|euclidean distance|sum of error|change error')
    proj=has(r'project|\bcorrected|nearest|enforc|repair|adjusted\b|euclidean (?:adjustment|fix)|feasible point|budget fix|constrain|correcting|after correction') and not has('unadjusted|uncorrected|before correction|before projection')
    man=has('researcher cod|coded by|human|manual|reference|coders?|observer|annotat|expert|hand cod|by hand|research assistants?|rater')
    auto=has(r'automat|detector|machine|algorithm|model|fosv|icatcher|computer|raw|predicted|software|estimator|original|unadjusted|unmodified|unchanged')
    if has('cannot ensure|unable to ensure|cannot be ensured|guarantee|certif|universal|simultaneous|promise|impossible|all feasible|every feasible|all admissible|any feasible reference|joint protect|lacking feasible|no correction|no feasible|all possible|no way to|proof|fails to allow|never worsens'):
        return 'D','safety guarantee'
    if has('fusion|transformer|multimodal|network|video (and|plus) detector'):
        return ('N','fusion loss') if los and study=='asd' else ('X','unsupported target')
    if has('bias|discrepancy.*(?:signed|sign )|signed (?:error|discrepancy|deviation)|overstat|overestimat|overshoot|minus (?:the )?(?:human|manual|observ)|above (?:the )?observer|subtract.*(?:reference|manual)|(?:machine|automated|detector|icatcher).*less (?:the )?(?:human|manual)') and not los:
        return ('X','unsupported target') if second and not first else ('K','signed error')
    if has('surpass the|in excess|exceed|overrun|overshoot|over (?:100|one hundred|one at|unity|the limit|the budget)|above (?:100|the|one)|greater than (?:100|one|unity)|violat|(?:need|requiring|requires|needing) (?:a |some |any )?(?:repair|correction|projection)|budget breach|higher than (?:100|a hundred)|more than (?:100|three minutes)|too much time|overbudget|surpass.*100|sum.*100|total.*100|out of bounds|beyond 100'):
        return 'C','time limit'
    count=has('how many|number|tally|count|sample size|size of|denominator|what is the total|n of |headcount|deduplicat|total matched|how large|people|participants|distinct|pairs of|unique|pairs are|cohort size')
    if has('damage|decline in accuracy|worse|worsen|harm|deterior|degrad|less accurate|lose accuracy|went up|more error|loss rose|poorer|further from') or ((proj or los) and has('higher|raises?|raised|increas|larger|greater|amplif|rises|grows|elevat') and count):
        return 'E','harm count'
    if los:
        if has('reduc|gain|sav(?:ing|ed)|improv|benefit|drop|remove|original minus|decrease|original less|minus projected') or proj:return 'M','loss contrast'
        return 'L','joint loss'
    if first and second and not count:return '','multiple measures'
    if count and not (first or second) and has(r'child|participants?|infant|toddler|babies|people|headcount|comparison|pairs?|denominator|sample|contribut|matched|observations?|records?|cohort'):
        if has('pair count|child (?:by )?(?:partner|role)|block pair|pairings|paired (?:observations|records|recordings)|before (?:collaps|averag)|count.*(?:matched |visit |of )pairs|matched comparisons|how many (?:matched )?pairs|number of (?:matched )?pairs|row count|every pair|both roles separately'):return 'B','observation count'
        if has('distinct (?:children|participants|infants)|unique (?:children|participants|infants)|deduplicat|headcount|once per child|different children|how many (?:individual )?(?:children|infants|people)'):return 'A','participant count'
        return 'AB','unspecified count unit'
    if first or second:
        if not has('chang|shift|move|differ|delta|trend|increas|decreas|gain|declin|evolv|contrast|minus|rise|trajectory|trajectories|vary|variation|drift|vary|comparing|compare|comparis|progress|from 12|between 12|across.*ages'):return '','missing contrast'
        if proj:
            if second:return 'X','unsupported target'
            return 'H','projected share'
        if man and auto:return ('FKG','mixed sources') if first else ('','mixed sources')
        if man:return ('F' if first else 'I'),'human'
        if auto:return ('G' if first else 'J'),'automated'
        return ('F' if first else 'I'),'default human'
    return '','unrecognised operation'
def select(row,proposal,default=True):
    allowed,why=mask(row['question'],row['study'])
    role=partner(normalize(row['question']),row['study'])
    if allowed=='X':return 'X0',why
    if not allowed and why=='unrecognised operation':
        # Defer outside the language domain. Give the learned policy a chance on an unfamiliar form.
        s=normalize(row['question'])
        if re.search(r'\b(gaze|looks?|looking|pairs?|observations|coded|coders?|paired|participants|infants|children|visits|blocks)\b',s) and re.search('match|compar|total|pair|how many|change|share|proportion|budget|difference|greater|increase|sum|percent',s):
            allowed='ABCDEKLMN' if row['study']=='asd' else 'ABCDEKLM'
            why='model fallback'
    if not allowed or role is None or (why=='default human' and not default):return '--',why
    if len(allowed)>1:
        if proposal[0] not in allowed:return '--',why
        return proposal[0]+role,why
    return allowed+role,why
