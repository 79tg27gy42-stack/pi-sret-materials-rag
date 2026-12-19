"""Compute diagnostic plots from the public response and reference tables."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pathlib import Path
import re,sys
import subprocess
scripts = Path(__file__).resolve().parent
root = scripts.parent
def compute(script):
    return subprocess.check_output([sys.executable, "-B", str(scripts / "audit" / script), str(root)], text=True)

(root/'figures/generated').mkdir(parents=True, exist_ok=True)
raw=compute("check_public.py")
ink='#193651'; sea='#006C72'; rust='#9F421A'; pale='#E8F0F4'
def start(name,h):
 global c
 c=Canvas(str(root/'figures/generated'/name),pagesize=(480,h),invariant=True)
def label(x,y,t,size=9,color=ink,align='c',bold=False):
 c.setFillColor(HexColor(color));c.setFont('Helvetica'+('-Bold' if bold else ''),size)
 {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[align](x,y,str(t))
def rect(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,y,w,h,stroke=0,fill=1)
n,h,a,d=map(int,re.search(r'^All +([0-9]+) +(\d+) +(\d+) +(\d+)',raw,re.M).groups())
vals=dict((k.replace('_',' ').capitalize(),int(v)) for k,v in re.findall(r'(\w+)=(\d+)',re.search('Assigned families in D: (.*)',raw)[1]))
assert sum(vals.values())==d==54
import json
data=json.loads(compute("analyze_v11.py"))
tn,fp,fn,tp=data['high']['auto']['tn_fp_fn_tp']
negative,positive=tn+fp,fn+tp
total=negative+positive
white='#FFFFFF'
start('fig3_joint_outcomes.pdf',152)
for x,t in [(1,'(a)  Diagnostic pool'),(164,'(b)  Reference decisions'),(328,'(c)  Alerts by task family')]:
 label(x,141,t,10,ink,'l',True)
for x in [155,318]:rect(x,6,.65,124,'#CFDDE5')
label(74,122,f'All {n} responses',9)
for j,t in enumerate(['No alert','Alert']):label(65+54*j,104,t,8.8,ink,bold=True)
for i,(tot,m,t) in enumerate([(h,d,'F ≥ 0.8'),(n-h,a-d,'F < 0.8')]):
 y=61-42*i;label(35,y+16,t,8.8,ink,'r')
 for j,v in enumerate([tot-m,m]):
  x=65+j*54;sel=i==0 and j==1;fg=white if sel else ink
  rect(x-26,y,52,40,rust if sel else pale)
  label(x,y+22,v,13,fg,bold=True);label(x,y+7,f'{v/tot:.1%}',9,fg)
label(76,4,'Counts and row percentages',8.5)
label(237,122,'Labeled high-support responses',9)
rect(165,90,144,21,ink)
label(237,97,f'F = 1 for all {total} responses',9.5,white,bold=True)
for i,(name,num,col) in enumerate([('Violation',positive,rust),('No violation',negative,sea)]):
 y=58-i*38
 label(165,y+13,name,9,col,'l',True);label(309,y+13,f'{num}  ({num/total:.1%})',9,col,'r',True)
 rect(165,y,144,8,pale);rect(165,y,144*num/total,8,col)
label(237,4,'Share of labeled responses',8.5)
label(404,122,f'All {d} high-support alerts',9)
for i,(k,v) in enumerate(sorted(vals.items(),key=lambda p:-p[1])):
 y=101-i*13.8;label(406,y,k,8.7,ink,'r');rect(411,y,2.45*v,7,ink);label(415+2.45*v,y,v,8.5,ink,'l',True)
label(405,4,'Number of responses',8.5)
c.save()
start('fig4_internal_reference.pdf',216)
for j,(key,title) in enumerate([('all','Full reference set'),('high','High-support subset')]):
 group=data[key];tn,fp,fn,tp=group['auto']['tn_fp_fn_tp']
 x=247*j
 label(x+2,205,'('+('ab'[j])+')  '+title+f", n = {group['n']}",10,ink,'l',True)
 for k,t in enumerate(['No alert','Alert']):label(x+108+81*k,187,t,9,ink,bold=True)
 for k,t in enumerate(['No violation','Violation']):label(x+62,166-26*k,t,9,ink,'r')
 for i,(name,v) in enumerate(zip(['TN','FP','FN','TP'],[tn,fp,fn,tp])):
  u=x+108+81*(i%2);y=157-26*(i//2)
  # The same count always receives the same shade in either matrix.
  color='#'+''.join('%02x'%round(b+(e-b)*v/100) for b,e in zip([233,242,246],[17,75,105]))
  rect(u-39,y,78,24,color);fg=white if v>=60 else ink
  label(u-4,y+8,v,12,fg,'r',True);label(u+4,y+8,name,9,fg,'l')
rect(0,120,480,.6,'#C8D8E0')
label(2,104,'(c)  PI-SRET performance',10,ink,'l',True)
label(164,104,'Score (%)',9,ink,bold=True)
for x,s,col in [(304,'Full set',ink),(362,'Subset',sea),(441,'Change (pp)',rust)]:
 label(x,104,s,9,col,bold=True)
for i in range(6):
 x=65+42*i;rect(x,19,.55,74,'#D5E1E7');label(x,5,50+10*i,8.5)
c.setFillColor(HexColor(ink));c.circle(279,107,3.4,fill=1,stroke=0)
rect(338,104,6,6,sea)
for i,(t,key) in enumerate([('Precision','precision'),('Recall','recall'),('F1 score','f1')]):
 y=83-i*27
 label(53,y-3,t,9.5,ink,'r')
 v,w=[100*data[k]['auto']['values'][key] for k in ('all','high')]
 p,q=[65+(z-50)*4.2 for z in (v,w)]
 offset=3 if p-q<7 else 0
 c.setStrokeColor(HexColor('#8DA5B4'));c.setLineWidth(1.5)
 c.line(q,y-offset,p,y+offset)
 c.setFillColor(HexColor(ink));c.circle(p,y+offset,3.2,fill=1,stroke=0)
 rect(q-2.8,y-offset-2.8,5.6,5.6,sea)
 for x,val,col in [(304,v,ink),(362,w,sea),(441,w-v,rust)]:
  label(x,y-3,f'{val:.1f}'.replace('-', '−'),10,col,bold=True)
c.save()
