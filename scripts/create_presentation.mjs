import fs from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1119-907-0_26.1119.907.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const out = new URL("../presentation-preview/", import.meta.url);
await fs.mkdir(out, { recursive: true });
const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const navy="#142B4A", teal="#00897B", pale="#F2F6FA", gray="#45627E", white="#FFFFFF", red="#B33A3A";

function box(slide,text,x,y,w,h,size=24,color=navy,bold=false,fill="none",align="left"){
  const s=slide.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill,line:{style:"solid",fill:"none",width:0}});
  s.text=text; s.text.style={fontSize:`${size}pt`,fontFamily:"Aptos",color,bold,alignment:align,verticalAlignment:"middle",wrap:"square"}; return s;
}
function rect(slide,x,y,w,h,fill){return slide.shapes.add({geometry:"roundRect",position:{left:x,top:y,width:w,height:h},fill,line:{style:"solid",fill,width:0}})}
function base(title,sub="") { const s=p.slides.add(); s.background.fill=pale; box(s,title,70,42,1140,70,34,navy,true); if(sub) box(s,sub,72,112,1135,40,17,gray); return s; }
function note(slide,text){slide.addNotes?.(text)}

let s=p.slides.add(); s.background.fill=navy; box(s,"PROJECT 3 / RUSSIAN ASR",72,72,900,40,18,"#76E0D4",true); box(s,"Russian speech recognition\nbenchmark",72,175,1050,180,48,white,true); box(s,"Seven measured baselines and one trained LoRA contribution",76,390,1050,55,22,"#CFDCE9"); box(s,"Kaan Erk Toraman · Ata Bulut · Burak Gizir · Serra Küsbeoğlu · Elif Kayaalp",76,565,1100,70,17,white,true);

s=base("Dataset and leakage control","Mozilla Common Voice 21.0 Russian · CC0");
for(const [x,n,label] of [[72,"20.11 h","audio"],[370,"14,040","utterances"],[668,"172","speakers"],[966,"0","speaker overlap"]]){rect(s,x,190,240,150,white);box(s,n,x+18,210,205,65,36,teal,true,"none","center");box(s,label,x+18,278,205,38,18,gray,false,"none","center")}
box(s,"Train",85,410,170,35,20,teal,true);box(s,"120 speakers · 9,902 clips · 14.05 h",260,410,850,35,20,navy);
box(s,"Validation",85,470,170,35,20,teal,true);box(s,"26 speakers · 2,202 clips · 3.04 h",260,470,850,35,20,navy);
box(s,"Test",85,530,170,35,20,teal,true);box(s,"26 speakers · 1,936 clips · 3.02 h",260,530,850,35,20,navy);
box(s,"One test sentence appears verbatim in train; it is reported, with no shared speaker.",85,610,1080,35,17,gray);

s=base("Systems and shared evaluation","Every system used the same 1,936 test recordings and 18,096 reference words");
const methods=[["Classical","MFCC + diagonal GMM-HMM trained locally"],["CTC","Russian wav2vec 2.0 and HuBERT ASR heads"],["Attention","Multilingual Whisper Small encoder-decoder"],["Transducer","Parakeet TDT v3"],["Pretrained ASR","Canary v2 and Qwen3-ASR 0.6B"]];
methods.forEach((r,i)=>{rect(s,72,180+i*82,1136,62,i%2?"#E4EDF4":white);box(s,r[0],94,191+i*82,210,38,19,teal,true);box(s,r[1],315,191+i*82,860,38,19,navy)});
box(s,"Metrics: WER and CER after one Russian text-normalization policy; lower is better.",75,612,1120,38,18,gray,true);

s=base("Measured results on the held-out test set","Baseline and contribution rows are kept separate");
const rows=[["Parakeet TDT v3","Baseline","3.34%","0.80%"],["Canary 1B v2","Baseline","7.41%","2.09%"],["wav2vec2 + CTC","Baseline","8.03%","1.80%"],["Qwen3-ASR 0.6B","Baseline","12.31%","3.79%"],["Whisper Small","Baseline","14.84%","4.19%"],["Whisper + Russian LoRA","Contribution","15.07%","4.35%"],["HuBERT + CTC","Baseline","53.70%","10.77%"],["MFCC + GMM-HMM","Baseline","99.96%","94.67%"]];
const xs=[72,610,850,1035], ws=[520,220,165,170]; ["System","Role","WER","CER"].forEach((v,i)=>{rect(s,xs[i],168,ws[i],48,navy);box(s,v,xs[i]+10,174,ws[i]-20,34,17,white,true)});
rows.forEach((r,j)=>r.forEach((v,i)=>{const fill=j===5?"#D5F2ED":j%2?"#E5EDF4":white;rect(s,xs[i],218+j*51,ws[i],49,fill);box(s,v,xs[i]+10,224+j*51,ws[i]-20,34,16,j===5?teal:navy,j===0||j===5)}));
box(s,"Best baseline: Parakeet TDT v3",75,645,650,30,18,teal,true);

s=base("Our contribution: Russian LoRA adaptation","A real training run, reported even though it did not improve the held-out score");
rect(s,72,180,510,360,white);box(s,"Training setup",100,205,450,45,24,teal,true);box(s,"Base: Whisper Small\nRank-8 LoRA on decoder Q/V projections\n16 optimizer steps · batch size 4\n64 consumed training examples\nLoss: 9.34 → 5.18",105,265,430,230,20,navy);
rect(s,620,180,588,360,"#DDEBEF");box(s,"Test effect",650,205,520,45,24,teal,true);box(s,"14.84%",660,290,220,70,38,navy,true,"none","center");box(s,"→",880,290,70,70,34,gray,true,"none","center");box(s,"15.07%",950,290,220,70,38,red,true,"none","center");box(s,"baseline WER",670,365,200,36,17,gray,false,"none","center");box(s,"LoRA WER",970,365,180,36,17,gray,false,"none","center");box(s,"The short training budget reduced training loss but slightly worsened generalization.",665,430,500,70,18,navy,true,"none","center");
box(s,"Conclusion: multilingual transducer models were strongest; domain adaptation needs more data, validation and training.",85,600,1095,55,19,navy,true,"none","center");

for (const [i,slide] of p.slides.items.entries()) { const png=await p.export({slide,format:"png",scale:1}); await fs.writeFile(new URL(`slide-${i+1}.png`,out),new Uint8Array(await png.arrayBuffer())); }
const pptx=await PresentationFile.exportPptx(p); await pptx.save(fileURLToPath(new URL("../Project3-Russian-ASR.pptx",import.meta.url)));
