"""Rebuild the HARUSPEX presentation using python-pptx, Pillow and NumPy."""
from pathlib import Path
import hashlib,json
from statistics import mean
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches as U,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR,MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
D=Path(__file__).resolve().parent
root=D.parent
R= root/'outputs/reports/phishing/v2'
read=lambda n:json.loads((R/(n+'.json')).read_text())
cv=read('cv')
met=read('metrics')
a=read('audit')
F='Inter Tight'; B='Inter'; I='Playfair Display'; M='JetBrains Mono'
ink='15140F'; soft='2A2620'; mute='5A5448'; faint='8B8676'; coral='ED6F5C'; bone='F7F1DE'; paper='EFE7D2'; tint='DDD2B6'
rgb=RGBColor.from_string
prs=Presentation()
W=40/3
prs.slide_width=U(W);prs.slide_height=U(7.5)
prs.core_properties.title='HARUSPEX | Malware analysis and phishing detection'
prs.core_properties.author='HARUSPEX'
prs.core_properties.subject='Information security project'
Y,X=np.mgrid[0:900,0:1600]
noise=np.random.default_rng(17).normal(0,2.25,X.shape)-3.3*np.exp(-((X-90)**2+(Y-130)**2)/245000)-3*np.exp(-((X-1430)**2+(Y-800)**2)/160000)
Image.fromarray(np.clip(noise[:,:,None]+[239,231,210],0,255).astype('uint8')).save(D/'paper.png')
def box(x,y,w,h,c):
 q=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,U(x),U(y),U(w),U(h));q.fill.solid();q.fill.fore_color.rgb=rgb(c);q.line.fill.background();q.shadow.inherit=False
def line(x,y,x2,y2,c=faint,t=.65):
 q=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,U(x),U(y),U(x2),U(y2));q.line.color.rgb=rgb(c);q.line.width=Pt(t);q.shadow.inherit=False
def tx(x,y,w,h,z,size=18,f=B,c=ink,align='l'):
 sh=s.shapes.add_textbox(U(x),U(y),U(w),U(h));sh.name=z[:65]
 t=sh.text_frame;t.margin_left=t.margin_top=t.margin_bottom=t.margin_right=0
 t.auto_size=MSO_AUTO_SIZE.NONE;t.word_wrap=True;t.vertical_anchor=MSO_ANCHOR.MIDDLE
 for j,txt in enumerate(z.split('\n')):
  p=t.paragraphs[0] if not j else t.add_paragraph()
  p.space_before=p.space_after=Pt(0);p.line_spacing=1.03
  p.alignment={'l':PP_ALIGN.LEFT,'r':PP_ALIGN.RIGHT,'c':PP_ALIGN.CENTER}[align]
  for k,item in enumerate(txt.split('*')):
   if not item:continue
   r=p.add_run();r.text=item;ft=I if k%2 else f;r.font.name=ft;r.font.size=Pt(size);r.font.italic=ft==I;r.font.bold=ft==F;r.font.color.rgb=rgb(c)
   if ft==F and size>30:r._r.get_or_add_rPr().set('spc',str(int(-2.5*size)))
 return sh
def label(x,y,w,z):tx(x,y,w,.26,z.upper(),11,M,mute)
def page(section,title,notes,source,sz=39):
 global s
 s=prs.slides.add_slide(prs.slide_layouts[6]);n=len(prs.slides)
 s.shapes.add_picture(str(D/'paper.png'),0,0,U(W),U(7.5))
 for x in [.29,W-.29]:line(x,.2,x,7.3,tint)
 tx(.62,.16,3.6,.28,'HARUSPEX    /    MMXXVI',11,M)
 tx(4.65,.16,4,.28,'INFORMATION SECURITY',10.5,M,mute,'c')
 tx(9.5,.16,3.16,.28,'PROJECT  /  2026',10.5,M,mute,'r')
 line(.61,.56,12.72,.56,ink,.8)
 roman='I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI'.split()[n-1]
 tx(.62,.63,.97,.4,roman+'.',19,I,coral)
 label(1.65,.72,9,section)
 tx(10.8,.7,1.9,.28,f'{n:02} / 14',11,M,mute,'r')
 if title:tx(.61,1.08,12.12,.85,title,sz,F)
 line(.62,6.97,12.7,6.97)
 tx(.62,7.02,12,.28,source,10,M,mute)
 s.notes_slide.notes_text_frame.text=notes+'\n\nSource — '+source
def picture(name,x,y,w,h,num):
 path=D/name
 pic=s.shapes.add_picture(str(path),U(x),U(y),U(w),U(h))
 if name=='demo.png':
  pic.crop_left=.248
  pic.crop_right=.033
  pic.crop_top=.277
  pic.crop_bottom=.196
 for i,dx in [(x,1),(x+w,-1)]:
  for j,dy in [(y,1),(y+h,-1)]:
   line(i,j,i+dx*.23,j,ink,1);line(i,j,i,j+dy*.23,ink,1)
 tx(x,y+h+.04,w,.27,'PLATE Nº '+num+'    /    SHA256 '+hashlib.sha256(path.read_bytes()).hexdigest()[:10],9.5,M,mute,'r')
def table(x,y,width,weights,headers,rows,rh=.59,hi=-1,fs=17):
 for i,row in enumerate([headers]+rows):
  yy=y+i*rh
  if i==hi:box(x,yy,width,rh,bone)
  line(x,yy,x+width,yy,ink if i==1 else faint,.65)
  xx=x
  for j,(cell,ww) in enumerate(zip(row,weights)):
   tx(xx+.08,yy,ww*width-.16,rh,cell,11.5 if not i else fs,M if not i else F if not j or i==hi else B,mute if not i else ink,'r' if j else 'l')
   xx+=ww*width
 line(x,y+(len(rows)+1)*rh,x+width,y+(len(rows)+1)*rh,ink)
def steps(items):
 line(.66,2.97,12.61,2.97)
 for k,(head,body) in enumerate(items):
  x=.66+3.05*k
  tx(x,2.22,2.45,.58,head,23,F)
  if k<3:tx(x+2.47,2.26,.46,.44,'→',20,B,mute)
  tx(x,3.32,2.66,1.8,body,17,B,soft).text_frame.vertical_anchor=MSO_ANCHOR.TOP
def takeaway(z):tx(.65,5.58,12.04,.97,z,23,F)
def pct(v):return f'{v:.2%}'
page('Information security project','',"""Imagine receiving an email with an attachment and a login link. How would we investigate both before opening either? HARUSPEX gives us a separate workflow for each. I will show what the models can tell us and where a human still needs to check the evidence.""",'HARUSPEX    /    PROJECT PRESENTATION                                      DECEMBER 2026')
tx(.57,1.74,6.47,1.28,'HARUSPEX',77,F)
tx(.64,3.22,6.04,1.54,'Malware analysis and\n*phishing detection*',35,F)
tx(.66,5.30,5.72,.92,'How can we assess a file or a link\nbefore opening it?',20,B,soft)
picture('cover.png',7.11,1.05,5.52,5.52,'01')
page('The security problem','One email, two *investigations*',"""The two inputs call for different evidence. A Windows executable has a file structure that we can inspect without executing it. For a URL, the model uses the characters in the address without making a network request to that address. Both paths share the React interface and FastAPI backend.""",'SYSTEM DESIGN    /    HARUSPEX documentation, chapters II, XII and XIX')
for n,(tag,head,body,foot) in enumerate([('01    /    ATTACHMENT','Windows file','Does the file resemble malware? Which parts of its structure support that assessment?','File verdict and forensic evidence'),('02    /    LINK','Website URL','Does the address resemble a phishing page, malware link or defaced site?','Four class scores and a masking test')]):
 x=.67+6.2*n;label(x,2.43,5.6,tag);tx(x,2.96,5.75,.76,head,34,I);tx(x,3.96,5.45,1.32,body,20).text_frame.vertical_anchor=MSO_ANCHOR.TOP;line(x,5.76,x+5.43,5.76);tx(x,5.91,5.65,.66,foot,18,F)
line(6.53,2.36,6.53,6.58)
page('File analysis','How a file becomes *evidence*',"""PE means Portable Executable, the format used by many Windows programs. The API supports file uploads and precomputed feature vectors. LIEF parses the structure, while YARA checks rules. The four model families were evaluated on BODMAS and EMBER. A SHAP value tells us how a feature contributed to a prediction. LIME fits a simpler approximation near the sample.""",'FILE PIPELINE    /    HARUSPEX documentation, chapters III, IV and IX–XI')
steps([('Parse','Read the Windows file headers, sections and imports with LIEF.'),('Represent','Convert the file into 2,381 numerical features compatible with EMBER.'),('Classify','Use a trained tree or neural model to estimate whether the file is malicious.'),('Explain','Compare SHAP or LIME contributions with file structure and YARA findings.')])
takeaway('The analyst can trace a prediction back to *specific file features*.')
page('Investigation report','What supported the *verdict*?',"""This is an actual saved LightGBM report for a sample labeled gepys. The evidence list separates model attributions from forensic observations. Five entries link the two. A positive attribution points toward malware in this example. Correlation helps prioritize checks, but a shared feature is not independent proof of malicious behavior.""",'CASE FILE    /    outputs/reports/investigation_sample_2.txt    /    SHA256 123a95c1c818')
label(.66,2.36,4.1,'Gepys   /   Trojan sample');tx(.61,2.76,4.6,1.32,'23',85,F);tx(.66,4.13,4.43,.52,'evidence entries',25,I)
tx(.66,5.12,4.38,.94,'LightGBM classified the file as malware.',18)
for i,(name,v) in enumerate([('Model only',15),('Model + forensic match',5),('Forensic only',3)]):
 y=2.38+i*1.24;tx(5.12,y,6.35,.45,name,19,F);tx(11.65,y,.91,.45,str(v),21,F,ink,'r');box(5.12,y+.62,7.44,.16,tint);box(5.12,y+.62,7.44*v/23,.16,coral if i==1 else ink)
tx(5.12,6.07,7.48,.48,'The five matches give the analyst a place to start.',17,B,mute)
page('Malware evaluation','Accuracy falls on a new *dataset*',"""These are BODMAS-trained models. The random split draws training and test examples from the same corpus. The EMBER test changes the source. XGBoost loses 15.53 percentage points. We also ran a family-held-out simulation. That experiment reuses benign examples, so its high accuracy cannot establish real-world zero-day performance.""",'BODMAS → EMBER    /    Project README, model results and evaluation protocols')
table(.65,2.41,7.44,[.37,.3,.33],['MODEL','RANDOM','EMBER TEST'],[['XGBoost','99.70%','84.17%'],['LightGBM','99.72%','84.00%'],['Group-MLP','99.55%','81.35%'],['TabNet','99.46%','80.72%']],.68,1,18)
tx(8.63,2.48,4.05,1.05,'15.53',61,F);tx(8.66,3.61,4.05,.54,'percentage points',23,I);tx(8.66,4.35,3.97,1.46,'XGBoost lost this much accuracy when tested on EMBER after training on BODMAS.',17)
tx(.65,6.14,12,.52,'That gap also shaped how we tested suspicious URLs.',20,F)
page('URL data audit','From raw URLs to *test data*',"""The 2021 Kaggle Malicious URLs dataset contains benign, defacement, malware and phishing labels. Neither column contained null or blank values. The raw data had 10,066 exact duplicates, already covered by the cleaning procedure. We stripped HTTP and HTTPS schemes to reduce formatting bias and normalized hosts. We grouped related domains before splitting to limit leakage.""",'DATASET    /    Kaggle Malicious URLs, 2021    /    outputs/reports/phishing/v2/audit.json')
tx(.6,2.16,5.08,1.05,f"{a['retained']:,}",60,F);tx(.65,3.29,5.25,.55,'URLs after cleaning',25,I)
tx(.66,4.23,4.99,1.53,'We removed invalid URLs, duplicates and conflicting labels. We kept related domains together when splitting the data.',17)
table(6.03,2.22,6.63,[.63,.37],['STAGE','ROWS'],[['Raw data','651,191'],['Rejected URLs','−4,602'],['Normalized duplicates','−11,244'],['Conflicting rows','−8,078'],['Retained','627,267']],.58,5,16)
tx(.66,6.34,12,.41,'438,086 training     /     93,711 validation     /     95,470 test',16,M)
page('Cross-validation','What does balancing *cost*?',"""We compared three sampling strategies with a CNN across three stratified group folds. Each weight came from training labels in that fold. Partial balancing uses inverse square-root frequency. Full balancing uses inverse frequency. The last column is the share of benign addresses predicted as any threat. These figures are fold averages. We reserved the grouped test set for the final ensemble evaluation.""",'TRAINING ONLY    /    Three-fold grouped cross-validation    /    cv.json')
tx(.65,2.03,12,.65,'Phishing accounted for 14.2% of training URLs. We tested how often to sample it.',18)
rows=[]
for key,name in [('0.0','Unweighted'),('0.5','Partial balancing'),('1.0','Full balancing')]:
 rows.append([name]+[pct(mean(f[k] for f in cv[key])) for k in ('macro','recall','precision','benign_alarm')])
table(.65,2.98,12.03,[.235,.14,.21,.215,.2],['CNN SAMPLING','MACRO F1','PHISHING RECALL','PHISHING PRECISION','BENIGN FLAGGED'],rows,.59,2,17)
takeaway('Full balancing flagged 17.36% of benign URLs. Partial balancing cut that rate to 8.71%.')
page('URL model selection','Three models, one *prediction*',"""All three networks use the same normalized URL. For long inputs, we preserve the first 128 and last 64 bytes. The byte transformer looks at four-byte groups. The hybrid learns local patterns first. The validation objective combines 60% macro F1 and 40% phishing F1. We preferred at least 70% phishing precision and at most 5% benign alarms.""",'KAGGLE GPU    /    phishing/v2/haruspex-v2.ipynb    /    validation.json and search.json')
steps([('Encode','Read the URL as a sequence of up to 192 UTF-8 bytes.'),('Predict','Run a CNN, a byte transformer and a CNN–transformer hybrid.'),('Combine','Average their four class scores. Multiply the phishing score by 0.65.'),('Report','Rescale the scores to sum to one and display the highest scoring label.')])
takeaway('The 0.65 adjustment reduced false alarms on validation data.\nThe scores remain uncalibrated.')
page('Held-out URL results','V2 identified more *phishing links*',"""Both versions were evaluated against the same 95,470 URLs. Recall asks how many real phishing links we detected. Precision asks how often a phishing prediction was correct. V2 caught 9,979 of 13,999 phishing links. The ensemble changed several things at once, so we cannot credit the gain to sampling alone.""",'SAME 95,470 TEST URLS    /    V1 and V2 Kaggle metrics    /    approximate domain groups')
tx(.57,2.33,5.1,1.17,'1,032',72,F);tx(.67,3.62,4.99,1.05,'additional phishing URLs\ncorrectly identified',23,I)
tx(.68,5.13,4.8,.93,'Recall rose by 7.37 percentage points.',18)
m=met['test'];ph=m['phishing']
table(5.71,2.25,6.94,[.52,.22,.26],['METRIC','V1 CNN','V2'],[[x,v,pct(z)] for x,v,z in [('Accuracy','89.11%',m['accuracy']),('Macro F1','83.80%',m['macro avg']['f1-score']),('Phishing recall','63.91%',ph['recall']),('Phishing precision','73.34%',ph['precision']),('Phishing F1','68.30%',ph['f1-score']),('Benign flagged','3.39%',met['heldout']['benign_alarm'])]],.58,3,16)
page('Browser demonstration','',"""Open Phishing detection and enter example.org/login without visiting it. Scores are rounded. Point out that benign is only narrowly ahead of phishing. The path effect is original phishing score minus the score with that component masked. We can demonstrate a model reaction without claiming that the path proves fraud. Remove tokens and passwords before submitting any real example.""",'LOCAL DEMO    /    React → POST /api/phishing → FastAPI    /    HARUSPEX V2')
tx(.61,1.42,5.16,1.55,'A close *call*\nin the browser',36,F)
tx(.65,3.24,5.14,.52,'example.org/login',20,M)
tx(.67,4.06,4.98,1.05,'Benign scored 52.9%. Phishing came close at 47.0%.',20)
tx(.67,5.53,4.93,.98,'Masking the path lowered the phishing score by 27.7 percentage points.',16,B,mute)
picture('demo.png',5.88,1.88,6.73,6.73*1229/1547*.527/.719,'02')
page('Error analysis','When phishing looks *benign*',"""The confusion matrix answers a practical question. Of all true phishing URLs, how many would a user see marked benign? The answer is 3,849. A further 171 were assigned another malicious class, so the system still raised a warning. The 2021 dataset does not measure current threats, redirects or page content.""",'ERROR ANALYSIS    /    outputs/plots/phishing/v2/confusion.png    /    true phishing row')
label(.66,2.33,8,'Actual phishing URLs   /   13,999')
x=.66
for v,c in [(9979,ink),(3849,coral),(171,mute)]:
 w=12*v/13999;box(x,2.97,w,.62,c);x+=w
for x,v,t in [(.65,'9,979','Correctly labeled phishing'),(5.25,'3,849','Labeled benign'),(9.23,'171','Other threat labels')]:
 box(x,4.17,.19,.19,{'9,979':ink,'3,849':coral,'171':mute}[v]);tx(x+.32,3.86,3.59,.83,v,42,F);tx(x,4.82,4,.48,t,16,B)
takeaway('Verify the domain before entering credentials, even after a benign prediction.')
page('Conclusion','',"""My main takeaway is that the test design matters as much as the headline accuracy. The platform helps an analyst investigate a file and assess a link. The next evaluation should use a fresh period, public suffix data for domain grouping and a review of the most consequential mistakes. Pause for questions. The next two slides are backup material.""",'HARUSPEX    /    DISCUSSION                                             END OF MAIN PRESENTATION')
tx(.6,1.26,12,1.27,'What can we trust?',53,F)
for i,(name,txt) in enumerate([('Files','Compare model explanations with observable file evidence.'),('Links','Check the hostname even when the model favors benign.'),('Next test','Evaluate newer URLs from domains the models have never seen.')]):
 y=2.91+i*.83;line(.68,y,12.58,y);tx(.68,y+.03,2.48,.71,name,20,F);tx(3.2,y+.03,9.41,.71,txt,16.8)
tx(.65,5.76,11.9,.88,'Questions?',39,I)
page('Appendix    /    Evaluation design','Two ways to overstate *performance*',"""Use this only if asked about zero-day performance or the random split. The separate family experiment held out gepys, benjamin, musecador and autoit. It reused benign records across training and testing. Grouping URLs is also approximate because the heuristic does not implement the full public suffix list.""",'METHODS    /    HARUSPEX documentation, chapters VIII, XVII and XIX    /    random.json',36)
for i,(tag,n,desc,lim) in enumerate([('A   /   FILES','4 of 4,218','Malware samples missed by LightGBM across four held-out families.','The experiment reused benign samples. It cannot establish performance on new benign software.'),('B   /   LINKS','93.55%','Weighted CNN accuracy on a random split of development URLs.','15,093 domain groups appeared on both sides of the split. We report grouped test results separately.')]):
 x=.67+6.18*i;label(x,2.32,5.6,tag);tx(x,2.84,5.67,.93,n,43,F);tx(x,3.92,5.42,1.09,desc,18);line(x,5.23,x+5.44,5.23);tx(x,5.41,5.43,1.16,lim,16,B,mute)
page('Appendix    /    Sources','Where to verify the *results*',"""The two Kaggle archives and the notebook are stored with the project. The URLBERT-Tiny-v5 model card reports 99.82% but does not establish a comparable grouped test split. Its published head already used this dataset. We excluded it from model selection. The Li et al. urlBERT paper describes a separate model.""",'REFERENCES    /    Local paths are relative to the HARUSPEX repository')
for i,(a1,b1,c1,url) in enumerate([('01','File benchmarks','README.md and backend/haruspex/zero_day/data/metrics.csv',''),('02','Forensic case','outputs/reports/investigation_sample_2.txt',''),('03','URL dataset','Kaggle   /   sid321axn   /   Malicious URLs dataset, 2021','https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset'),('04','Training notebook','phishing/v2/haruspex-v2.ipynb',''),('05','Evaluation records','outputs/reports/phishing/v2/   •   audit, CV and test metrics',''),('06','Further reading','Li et al.   /   Continuous Multi-Task Pre-training, 2025 revision','https://arxiv.org/abs/2402.11495')]):
 y=2.22+i*.72;line(.66,y,12.59,y);tx(.66,y,.61,.7,a1,14,M,mute);tx(1.38,y,3.23,.7,b1,17,F);q=tx(4.69,y,7.97,.7,c1,14,B)
 if url:q.click_action.hyperlink.address=url
for slide in prs.slides:
 for effect in slide._element.xpath('.//a:effectRef'):
  effect.set('idx','0')
prs.save(root/'HARUSPEX_Presentation.pptx')
