"""Rebuild the workflow and data plots from aggregate inputs with ReportLab."""
import csv,json,reportlab
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
base=Path(__file__).resolve().parent
for key,filename in [('R','Vera.ttf'),('B','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(key,str(Path(reportlab.__file__).parent/'fonts'/filename)))
navy='#1C344B'
teal='#006E68'
orange='#A54210'
grey='#485B68'
grid='#CDD7DB'
def start(i,h):
    global c
    c=Canvas(str(base.parent/f'Figure_{i}.pdf'),pagesize=(454,h))
    c.setTitle('Roman Tanglish transcription | Figure '+str(i))
def text(x,y,t,s=10,col=navy,b=False,align='l'):
    c.setFont('B' if b else 'R',s)
    c.setFillColor(color(col))
    {'l':c.drawString,'c':c.drawCentredString,'r':c.drawRightString}[align](x,y,t)
def line(x,y,X,Y,col=grid,w=.8):
    c.setStrokeColor(color(col))
    c.setLineWidth(w)
    c.line(x,y,X,Y)
start(1,172)
for y,label,items,col in [(155,'A   Direct speech recognition    /    833 clips',[('Speech','16 kHz'),('Whisper Turbo','LoRA weights'),('Roman text','decoder output'),('Word edits','Roman drafts')],teal),(70,'B   Text conversion control    /    853 clips',[('Source text','Tamil or mixed'),('Romanisation','fixed rules'),('Token lookup','off or on'),('Word edits','Roman drafts')],navy)]:
    text(2,y,label,11,col,True)
    for i,(title,detail) in enumerate(items):
        x=2+i*117
        c.setFillColor(color('#F0F6F6' if y>80 else '#F1F4F7'))
        c.rect(x,y-55,99,43,stroke=0,fill=1)
        line(x,y-12,x+99,y-12,col,1.7)
        text(x+49.5,y-30,title,9.2,col,True,'c')
        text(x+49.5,y-44,detail,9,grey,False,'c')
        if i!=3:
            line(x+101,y-33,x+114,y-33,col,1.1)
            for dy in [-3,3]:line(x+110,y-33+dy,x+114,y-33,col,1.1)
c.save()
start(2,161)
rows=list(csv.DictReader((base/'asr_counts.csv').open()))
f=lambda x:93+5.12*x
for tick in range(0,61,10):
    line(f(tick),25,f(tick),142)
    text(f(tick),11,str(tick),9,grey,False,'c')
text(98,149,'Word error rate (%)',9,grey)
for k,(field,lab) in enumerate([('','Exact'),('near_090','0.90'),('near_080','0.80'),('near_070','0.70')]):
    y=129-31*k
    text(3,y-3,lab,10,navy,True)
    a,b=[100*(sum(int(row[x]) for x in 'SDI')-int(row.get(field,0)))/int(row['words']) for row in rows]
    line(f(a),y,f(b),y,'#94A8AB',2)
    c.setFillColor(color(teal))
    c.circle(f(a),y,4,stroke=0,fill=1)
    c.setFillColor(color(orange))
    c.rect(f(b)-3.6,y-3.6,7.2,7.2,stroke=0,fill=1)
    text(f(a)-8,y-3,'Turbo %.2f'%a,9.2,teal,True,'r')
    text(f(b)+8,y-3,'Flex %.2f'%b,9.2,orange,True)
c.save()
start(3,177)
data=json.loads((base/'results.json').read_text())['contrasts']
f=lambda x:135+9*x
for tick in range(0,26,5):
    line(f(tick),20,f(tick),151)
    text(f(tick),6,str(tick),9,grey,False,'c')
text(3,162,'Change',9.4,grey,True)
text(135,162,'Reduction in WER (points)',9.4,grey,True)
text(450,162,'95% interval',9.4,grey,True,'r')
for k,(key,label) in enumerate([('1-2','Mixed input only'),('1-3','Lookup only'),('1-4','Both changes'),('2-4','Lookup given mixed'),('3-4','Mixed given lookup')]):
    y=138-27*k
    d=data[key]
    a,b,m=d['low'],d['high'],d['points']
    col=teal if k<3 else navy
    text(3,y-3,label,9.4,col,k==2)
    line(f(a),y,f(b),y,col,1.7)
    for x in [a,b]:line(f(x),y-3,f(x),y+3,col,1.2)
    c.setFillColor(color(col))
    c.circle(f(m),y,3.6,stroke=0,fill=1)
    text(f(a)-5,y-3,f'{m:.2f}',9.1,col,True,'r') if m>10 else text(f(b)+6,y-3,f'{m:.2f}',9.1,col,True)
    text(450,y-3,f'{a:.2f} to {b:.2f}',9.1,col,False,'r')
c.save()
