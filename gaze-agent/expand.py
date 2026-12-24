"""Post-development instruction expansion. Only the training file and the action schema are used."""
from policy_schema import *
import random,re,unicodedata,time
patterns={
'A':'cohort size in unique infants|number of different participants with matched records|number of children after removing duplicate roles|child total, counting a person once across visits|total distinct toddlers in the paired dataset|how many people supplied the repeated measurements',
'B':'number of matched child and role combinations|how many comparisons remain if we retain repeat children|total of visit pairs within a fixed interaction type|number of paired observations in the sample|size of the longitudinal dataset in pairs rather than people|how many paired records are present before averaging by child',
'C':'percentage of pairs over the viewing limit at one or more sessions|proportion needing a correction at either age|rate of visits exceeding the time allowance in at least one member of a pair|fraction of pairs with combined share greater than unity at least once|how often summed gaze exceeds the available time in either observation|percentage with any total higher than a hundred percent',
'D':'rate of failure to prove protection for both levels and their difference|proportion lacking any joint certificate of nonincrease|fraction for which no correction is safe for all possible human ratings at both ages and in the difference|percentage without a simultaneous guarantee on the three errors|how often protecting both sessions and the contrast is impossible for every ground truth|frequency of infeasibility for universal change and level protection',
'E':'number of matched records with worse change error after projection|how many pairs lose accuracy once the budget is enforced separately|number where adjusted changes move further from human codes|count cases in which fixing both sessions raises change loss|number of harmful independent projections relative to observer changes|number of comparisons with higher error in the projected difference',
'K':'average signed face error in the machine trend against human codes|systematic bias in the face trajectory of the automated estimates|difference between the original and reference face trends in that order|raw predicted face shift minus the corresponding coder shift|by how much did automated face change overshoot its manual reference on average|what is the signed deviation in the estimate of facial change',
'L':'mean total squared discrepancy in the two uncorrected automated changes|joint mean square loss on change in both original gaze proportions|sum of both raw trend squared errors averaged over the sample|average squared distance to the manual two dimensional change for raw predictions|combined error in changes using MSE for the unaltered detector|MSE summed across the two gaze trajectories before repair',
'M':'original less constrained MSE on the two changes|how much joint change squared error was saved by the projection|net benefit to the two channel change loss of enforcing feasibility|change in mean sum of square errors from projecting both sessions|unrepaired joint change MSE minus its repaired value|gain in quadratic loss on the differences after correcting the time totals',
'N':'out of sample mean squared error on the changes from the temporal fusion model|joint change loss for the video and tabular transformer|mean squared distance of the two changes predicted by cross fitted multimodal fusion|summed MSE of the transformer changes evaluated outside training|average squared change error on both outcomes from the combined video model|mean squared loss of the fusion network on the two differences'}
templates=['average signed change in {x} based on {y}','mean difference between follow up and baseline in {y} {x} share','shift across the two ages in attention to {x} using {y}','mean 24 minus 12 month difference in the {x} proportion from {y}','amount of increase or decrease on average for {x} with {y}','how the fraction of time looking at {x} changed on average for {y}']
for k,x,y in [('F','faces','manual observations'),('G','faces','original machine estimates'),('H','faces','automated values projected at both ages'),('I','objects','human codes'),('J','objects','raw model outputs')]:
    patterns[k]='|'.join(v.format(x=x,y=y) for v in templates)
def expanded():
    rows=read('prompts/train.jsonl')
    scopes=[['combining all roles','pooled by child','across all interactions','each child weighted equally across partners'],['examiner','the examiner group','examiner interactions','the examiner condition'],['Parent1','the first parent','Parent 1 interactions','Parent1 sessions'],['Parent2','the second parent','Parent 2 interactions','Parent2 sessions']]
    for k in LETTERS[:-1]:
        for j,stem in enumerate(patterns[k].split('|')):
            for d in range(4):
                for i,form in enumerate(['{s} — please calculate the {v}.','Report the {v} for {s}.','Under {s}, can you provide the {v}?','Find the {v}. Restrict this to {s}.']):
                    q=form.format(s=scopes[d][(j+i)%4],v=stem)
                    q=re.sub('the (how |what |by how )',r'\1',q)
                    rows.append(dict(question=q,study='asd',set='expansion',gold=k+str(d)))
    invalid=['the estimated mean face change at 5 years','the effect of a drug on looking at faces','the identity of a child from the sample','the probability of autism given mean face gaze','the median absolute object change','the raw face trajectory of one specific participant','the full list of video file names','the projected object trend at age 24 months','a joint loss prediction for the next patient','the effect of parental behaviour on development','the two age specific average face levels','the mean change in eye contact by sex']
    for stem in invalid:
        for d in range(4):
            for i in range(2):rows.append(dict(question='Can you report '+stem+' for '+scopes[d][i]+'?',study='asd',set='expansion',gold='X0'))
    assert len(rows)==2544
    return rows
def normal(s):return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKC',s).lower())
def overlap(rows,challenge):
    return len(set(normal(q['question']) for q in rows)&set(normal(q['question']) for q in challenge))
if __name__=='__main__':
    import llm
    llm.start=time.time()
    rows=expanded()
    challenge=sum((read('prompts/'+f+'.jsonl') for f in ('challenge','paraphrases','new')),[])
    assert not overlap(rows,challenge)
    m,t=llm.getmodel()
    llm.train(m,t,4401,data=rows)
    write('private/expanded.jsonl',llm.route(m,t,challenge))
    print('Evaluated',len(challenge),time.time()-llm.start)
