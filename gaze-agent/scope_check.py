"""Secondary domain check developed after two false releases on published question titles."""
from typed_policy import normalize,select
import re
def checked(row,proposal,default=True):
    key,why=select(row,proposal,default)
    s=normalize(row['question'])
    if key[0]=='E':
        # Require both a correction or discrepancy and evidence of a matched change comparison.
        if not re.search(r'project|repair|budget|adjust|constraint|correction|corrected|error|loss|fix|feasible|nearest',s) or not re.search(r'change|trend|error|loss|accur|shift|longitudinal|difference|trajectory|pair|compari|match',s):
            return '--','unanchored loss'
    if key[0]=='K' and not re.search(r'\b(faces?|facial|left)\b',s):
        return '--','unanchored bias'
    return key,why
