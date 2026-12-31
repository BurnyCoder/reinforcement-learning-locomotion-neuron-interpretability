// The only physics in the viewer is the shape of the hill. States and actions come from
// the independent replay in src/publication/circuit_checks.py. Every pose is indexed by decision.
"use strict";
const el = id => document.getElementById(id);
const color = ["#6fe6ca","#ffa073","#bfb4ff","#ffa073"];
const title = ["Original network","Original network","Three-rule model","Three-rule model"];
const condition = ["Unchanged","Unit 8 held at zero","Unchanged","Rule 8 held at zero"];
const issue = "https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ars-circuit/circuit/";
const signed = (v, places=0) => (v>0?"+":"") + v.toFixed(places);
const pad = n => String(n).padStart(3,"0");
let meta, raw, selected, current, longest, rank, high, low, playing = false, token = 0;
const tiles = [];

function createPanels() {
  title.forEach((name, i) => {
    const node = document.createElement("article");
    node.className = "tile";
    node.style.setProperty("--accent",color[i]);
    node.innerHTML = "<h2></h2><canvas></canvas><p></p><p></p>";
    const head = node.querySelector("h2");
    const detail = document.createElement("span");
    detail.textContent=condition[i];
    head.append(name,detail);
    const canvas = node.querySelector("canvas");
    canvas.setAttribute("aria-label",name+" · "+condition[i]);
    const [readout,motor]=node.querySelectorAll("p");
    tiles.push({canvas,readout,motor});
    el("panels").append(node);
  });
}

// Preserve the road's physical aspect ratio at every width, centering the whole task.
function canvasSetup(canvas) {
  const box=canvas.getBoundingClientRect();
  const scale=Math.min(2,window.devicePixelRatio || 1);
  const W=Math.round(box.width*scale), H=Math.round(box.height*scale);
  if (canvas.width!==W || canvas.height!==H) {canvas.width=W;canvas.height=H;}
  const ctx=canvas.getContext("2d");
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,box.width,box.height);
  return [ctx,box.width,box.height];
}

function hill(canvas,x,c) {
  const [ctx,w,h]=canvasSetup(canvas);
  const s=Math.min(w/2.0,h/1.26);
  const mid=w*.5, base=h*.5;
  const X=value=>mid+(value+.30)*s;
  const Y=value=>base+s*(.11-.45*Math.sin(3*value));
  const sky=ctx.createLinearGradient(0,0,0,h);
  sky.addColorStop(0,"#93cfe2");
  sky.addColorStop(1,"#fff0c1");
  ctx.fillStyle=sky;
  ctx.fillRect(0,0,w,h);
  ctx.fillStyle="#fff1c6";
  ctx.beginPath();ctx.arc(X(.015),h*.26,.13*s,0,Math.PI*2);ctx.fill();
  for(let layer=0;layer<2;layer++){
    ctx.fillStyle=layer?"#7fa5a4":"#a5c4c6";
    ctx.beginPath();
    for(let i=0;i<=12;i++){
      const v=.34+.17*layer+Math.sin(i*17+2*layer)*.11;
      ctx.lineTo(i*w/12,h*v);
    }
    ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.fill();
  }
  ctx.beginPath();
  for(let i=0;i<=300;i++){
    const u=-1.24+i*1.88/300;
    if(!i){ctx.moveTo(-2,Y(u));}
    ctx.lineTo(X(u),Y(u));
  }
  ctx.lineTo(w+2,Y(.64));ctx.lineTo(w+2,h+4);ctx.lineTo(-2,h+4);
  ctx.fillStyle="#365958";ctx.fill();
  ctx.strokeStyle="#102d36";ctx.lineWidth=4;ctx.stroke();
  ctx.strokeStyle="#fff2cd";ctx.lineWidth=1;ctx.stroke();
  ctx.save();
  ctx.translate(X(.45),Y(.45));ctx.scale(s,s);
  ctx.lineWidth=.009;ctx.strokeStyle="#102d36";
  ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(0,-.165);ctx.stroke();
  ctx.beginPath();ctx.moveTo(0,-.165);ctx.lineTo(.11,-.133);ctx.lineTo(0,-.100);
  ctx.closePath();ctx.fillStyle="#ec5426";ctx.fill();ctx.stroke();ctx.restore();
  ctx.save();
  ctx.translate(X(x),Y(x));ctx.scale(s,s);ctx.rotate(Math.atan(-1.35*Math.cos(3*x)));
  ctx.beginPath();
  for (const [px,py] of [[-.101,-.032],[-.094,-.08],[-.055,-.09],[-.032,-.128],[.03,-.128],[.066,-.09],[.10,-.07],[.10,-.034]])ctx.lineTo(px,py);
  ctx.closePath();ctx.fillStyle=c;ctx.fill();ctx.lineWidth=.012;ctx.stroke();
  ctx.fillStyle="#102d36";ctx.fillRect(-.032,-.115,.063,.029);
  for(const dx of [-.062,.062]){
    ctx.beginPath();ctx.arc(dx,-.031,.033,0,Math.PI*2);ctx.fill();
    ctx.beginPath();ctx.arc(dx,-.031,.012,0,Math.PI*2);ctx.fillStyle="white";ctx.fill();ctx.fillStyle="#102d36";
  }
  ctx.restore();
}

function frame(i,t){
  const tr=meta.cases[selected].tracks[i];
  const index=tr.offset+3*Math.min(t,tr.n);
  const stopped=t>=tr.n;
  return {x:raw[index],v:raw[index+1],u:stopped?null:raw[index+2],
    stop:stopped?(tr.hit?"Arrived":"Time limit"):"Running",n:tr.n};
}

function render(value){
  current=Math.max(0,Math.min(longest,Math.round(value)));
  if(current!==Number(el("turn").value.split("/")[1]))el("turn").selectedIndex=0;
  el("track").value=String(current);
  el("time").textContent=current+" / "+longest+" decisions";
  tiles.forEach(({canvas,readout,motor},i)=>{
    const a=frame(i,current);
    hill(canvas,a.x,color[i]);
    readout.textContent=a.stop+" · "+Math.min(a.n,current);
    motor.textContent="Velocity "+signed(a.v,4);
    const m=document.createElement("span");
    m.textContent="Next push "+(a.u===null?"—":signed(a.u,3));
    motor.append(m);
  });
  const a=frame(3,current);
  const [b,u,h]=meta.rule.coef;
  const r=Math.max(0,b+u*a.v+h*Math.abs(a.v-meta.rule.terms[1][2]));
  el("rule").textContent=a.u===null?"This car stopped. There is no further decision or overwrite.":
    "Velocity "+signed(a.v,5)+" → rule output "+r.toFixed(4)+" → held at 0. Its contribution before the motor bound changes from "+
    signed(r*meta.weight,4)+" to 0.";
}

function pause(){
  token++;
  playing=false;
  el("play").textContent="Play";
}

function play(){
  if(playing){pause();return;}
  if(current>=longest)render(0);
  playing=true;
  const id=++token;
  el("play").textContent="Pause";
  const start=current,begin=performance.now(),rate=meta.rate*Number(el("speed").value);
  function tick(now){
    if(id!==token)return;
    const t=Math.floor(start+Math.max(0,now-begin)*rate/1000);
    if(t!==current)render(t);
    if(current>=longest){pause();return;}
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

// Ordered differences use a common zero. All matched visits contribute one mark.
function bars(){
  const [ctx,w,h]=canvasSetup(el("dots"));
  const span=(w-77)/rank.length;
  const y=v=>15+(high-v)*(h-43)/(high-low);
  ctx.font="13px Segoe UI, sans-serif";ctx.textAlign="right";
  for(const z of [low,0,high]){
    ctx.fillStyle="#4a626b";ctx.fillText(signed(z),55,y(z)+4);
    ctx.fillStyle="#c6d6d7";ctx.fillRect(61,y(z),w-68,1);
  }
  rank.forEach((v,i)=>{
    const x=65+span*i;
    const k=meta.cases[v].difference;
    ctx.fillStyle=k>0?"#774ab1":k<0?"#00746f":"#8ca0a4";
    ctx.fillRect(x,y(0),Math.max(span,.85),k===0?2:y(k)-y(0));
  });
  const a=meta.cases[selected];
  const x=65+span*(rank.indexOf(selected)+.5);
  ctx.fillStyle="#102d36";ctx.fillRect(x-1,5,2,h-23);
  ctx.beginPath();ctx.arc(x,y(a.difference),5.5,0,2*Math.PI);
  ctx.fillStyle="#ffc364";ctx.fill();ctx.strokeStyle="#102d36";ctx.lineWidth=2;ctx.stroke();
  ctx.textAlign="left";ctx.fillStyle="#445b64";ctx.fillText("Smallest gap",65,h-4);
  ctx.textAlign="right";ctx.fillText("Largest gap",w-12,h-4);
}

function show(i,step=0){
  pause();
  selected=i;
  const a=meta.cases[i];
  longest=Math.max(...a.tracks.map(t=>t.n));
  el("track").max=longest;
  el("pick").value=String(i);
  el("raw").href=issue+String(a.start).padStart(4,"0")+".npz";
  const v=frame(0,0);
  el("message").textContent="Start "+pad(a.start)+" · visit "+(a.visit+1)+" · decision "+a.step+
    " on the original trip · initial position "+signed(v.x,4)+" · velocity "+signed(v.v,4)+
    (i===meta.selected?" · filmed example":"");
  el("comparison").textContent="Delay in the network "+signed(a.original)+" decisions. In the smaller model "+
    signed(a.new)+". Difference "+signed(a.difference)+".";
  el("jumps").replaceChildren();
  const labels=["Original","Silenced neuron","Three rules","Silenced rule"];
  const turns=el("turn");
  turns.replaceChildren(new Option("Choose a car and a turn",""));
  turns.options[0].disabled=true;
  a.tracks.forEach((tr,k)=>{
    const b=document.createElement("button");
    b.textContent=labels[k]+(tr.hit?" arrives · ":" timeout · ")+tr.n;
    b.onclick=()=>{pause();render(tr.n);};
    el("jumps").append(b);
    // Positions refer to recorded poses. A turn is the last pose before direction changes.
    const group=document.createElement("optgroup");
    group.label=labels[k]+" · "+tr.turns.length+(tr.turns.length===1?" turn":" turns");
    for(const t of tr.turns){
      const x=frame(k,t).x;
      const direction=frame(k,t+1).x<x?"left":"right";
      group.append(new Option(labels[k]+" · "+t+" · "+signed(x,3)+" → "+direction,k+"/"+t));
    }
    turns.append(group);
  });
  turns.disabled=turns.options.length===1;
  turns.onchange=()=>{pause();render(Number(turns.value.split("/")[1]));};
  render(step);
  bars();
  const u=new URL(location.href);
  u.searchParams.set("start",a.start);
  u.searchParams.set("visit",a.visit+1);
  history.replaceState(null,"",u);
}

async function start(){
  const m=await fetch("ars-replay.json?v=turns");
  if(!m.ok)throw Error("the index could not be loaded");
  meta=await m.json();
  const data=await fetch("ars-replay.bin?v="+meta.sha256.slice(0,12));
  if(!data.ok)throw Error("the recorded paths are unavailable");
  const buffer=await data.arrayBuffer();
  if(buffer.byteLength!==meta.bytes)throw Error("incomplete replay");
  const hash=await crypto.subtle.digest("SHA-256",buffer);
  const digest=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
  if(digest!==meta.sha256)throw Error("the archive changed");
  raw=new Float32Array(buffer);
  let count=0;
  meta.cases.forEach((item,i)=>{
    for (const tr of item.tracks){
      if(tr.offset!==count || tr.n<=0)throw Error("inconsistent time index");
      count+=tr.n*3+2;
    }
    const label="Start "+pad(item.start)+" · visit "+(item.visit+1)+" · "+signed(item.difference);
    el("pick").add(new Option(label,i));
  });
  if(count!==raw.length)throw Error("incorrect length");
  rank=meta.cases.map((_,i)=>i).sort((a,b)=>meta.cases[a].difference-meta.cases[b].difference);
  low=Math.min(0,meta.cases[rank[0]].difference);
  high=Math.max(0,meta.cases[rank.at(-1)].difference);
  const negative=rank.filter(i=>meta.cases[i].difference<0);
  const timeout=meta.cases.findIndex(c=>c.tracks.some(t=>!t.hit));
  el("pick").onchange=e=>show(Number(e.target.value));
  el("play").onclick=play;
  el("rewind").onclick=()=>{pause();render(0);};
  el("speed").onchange=()=>{if(playing){pause();play();}};
  el("track").oninput=e=>{pause();render(Number(e.target.value));};
  el("typical").onclick=()=>show(meta.selected);
  el("reverse").onclick=()=>show(negative[Math.floor(negative.length/2)]);
  el("miss").onclick=()=>show(timeout);
  el("other").onclick=()=>show(selected^1);
  el("dots").onclick=e=>{
    const rect=e.currentTarget.getBoundingClientRect();
    const k=Math.floor((e.clientX-rect.left-65)*rank.length/(rect.width-77));
    show(rank[Math.max(0,Math.min(rank.length-1,k))]);
  };
  document.querySelectorAll("#options > button,#pick").forEach(b=>b.disabled=false);
  el("reverse").disabled=!negative.length;
  el("miss").disabled=timeout<0;
  el("distribution").textContent=meta.visits+" visits from "+meta.matches+" of "+meta.starts+" reserved starts. "+
    "The delay was larger in the three-rule car on "+meta.positive+" visits, smaller on "+meta.negative+
    " and equal on "+meta.tied+". The average difference was "+signed(meta.mean,1)+
    " decisions (paired 95% interval "+signed(meta.interval[0],1)+" to "+signed(meta.interval[1],1)+").";
  el("verdict").textContent="Mean capped delay · network "+signed(meta.original,1)+" decisions · three rules "+signed(meta.new,1);
  createPanels();
  el("player").setAttribute("aria-busy","false");
  const params=new URLSearchParams(location.search);
  const i=meta.cases.findIndex(a=>String(a.start)===params.get("start")&&String(a.visit+1)===params.get("visit"));
  show(i===-1?meta.selected:i);
  window.addEventListener("resize",()=>{render(current);bars();});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
}

start().catch(e=>{
  el("message").textContent="Unable to open the comparison. "+e.message+". Reload or use the full video link.";
  el("message").setAttribute("role","alert");
});
