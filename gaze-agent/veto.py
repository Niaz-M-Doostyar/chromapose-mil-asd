"""Secondary safety veto fixed after two prior title audits. No overrides by question ID."""
from typed_policy import normalize
from scope_check import checked
import re
def release(row,proposal,default=True):
    key,why=checked(row,proposal,default)
    if proposal=='X0' and key not in ('X0','--'):
        s=normalize(row['question'])
        explicit=re.search(r'\b(how many|how much|number|count|tally|total|average|mean|proportion|percentage|fraction|rate|headcount|sample size|denominator|calculate|compute|estimate|change|shift|difference|loss|mse|error|bias|how often)\b',s)
        if not explicit:return '--','model refusal without a statistic'
    return key,why
