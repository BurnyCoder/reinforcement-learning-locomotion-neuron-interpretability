// Replays use World X and Y in all four panels. No frame interpolation or goal-dependent rotation.
"use strict";
const $=id=>document.getElementById(id);
const query=new URLSearchParams(location.search);
const directions=["East","South"];
const fixed=x=>(x>0?"+":"")+x.toFixed(3);
const filename=x=>String(x).padStart(3,"0");
let meta,record,frame=0,paint,request=0,player=0;

function node(parent,tag,text="") {
  const part=document.createElement(tag);
  part.textContent=text;
  parent.append(part);
  return part;
}
function stop(){
  cancelAnimationFrame(player);
  player=0;
  $("play").textContent="Play";
}
function seek(i){
  if (!paint) return;
  frame=Math.max(0,Math.min(i,meta.limit));
  $("track").value=frame;
  $("time").textContent=(frame*meta.dt).toFixed(2)+" / "+(meta.limit*meta.dt).toFixed(2)+" s";
  paint(frame);
}
function play(){
  if (player){stop();return;}
  if(frame===meta.limit)seek(0);
  $("play").textContent="Pause";
  let origin=performance.now(),exact=frame;
  function tick(now){
    exact+=(now-origin)*Number($("speed").value)/(1000*meta.dt);
    origin=now;
    if(Math.floor(exact)!==frame)seek(Math.floor(exact));
    if(frame===meta.limit){stop();return;}
    player=requestAnimationFrame(tick);
  }
  player=requestAnimationFrame(tick);
}

// Height labels use the measurement reconstructed from the unrounded state.
// The 3D viewport alone is quantized.
function robot(parent,target,arm,key){
  const card=node(parent,"div");
  card.className="robot";
  card.style.setProperty("--tone",drawing.tones[key][0]);
  const name=target+" · "+(key==="original"?"Original":"Held");
  const title=node(card,"h2",name);
  const height=node(title,"strong");
  const canvas=node(card,"canvas");
  canvas.width=720;
  canvas.height=438;
  canvas.setAttribute("aria-label",name+" with marked foot");
  return {...arm,key,height,canvas,poses:drawing.decode(arm,[1,0],meta)};
}

// Draw both complete traces on a shared vertical scale. The cursor follows the poses.
function graph(parent,arms,min,max){
  const box=node(parent,"div");box.className="height";
  const title=node(box,"h2","Mean change");
  const delta=arms[1].mean-arms[0].mean;
  node(title,"strong",fixed(delta));
  const graph=node(box,"canvas");graph.width=600;graph.height=244;
  graph.setAttribute("aria-label","Foot height over time for both conditions");
  node(box,"p","Mean "+arms[0].mean.toFixed(3)+" original · "+arms[1].mean.toFixed(3)+" held");
  const ctx=graph.getContext("2d");
  const x=i=>84+486*i/meta.limit, y=v=>195-164*(v-min)/(max-min);
  function stroke(a,b,c,d,color,width=1){
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
    ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke();
  }
  return step=>{
    ctx.clearRect(0,0,600,244);
    ctx.font="20px Consolas, monospace";
    ctx.fillStyle="#e1eeee";
    for(const v of [...new Set([min,0,max])]){
      if(v===min && v<0 && y(min)-y(0)<22)continue;
      ctx.fillText(v.toFixed(2),7,y(v)+6);
      stroke(x(0),y(v),x(meta.limit),y(v),v===0?"#adc2c8":"#43646b",2);
    }
    for (let i=0;i<=meta.limit;i+=meta.limit/2)ctx.fillText((i*meta.dt).toFixed(0)+"s",x(i)-10,233);
    for(const arm of arms){
      ctx.strokeStyle=drawing.tones[arm.key][0];
      ctx.lineWidth=4;ctx.beginPath();
      arm.trace.forEach((v,i)=>ctx.lineTo(x(i),y(v)));
      ctx.stroke();
    }
    stroke(x(step),18,x(step),201,"#ffda67",3);
    for(const a of arms){
      const i=Math.min(step,a.end);
      ctx.beginPath();ctx.arc(x(i),y(a.trace[i]),6,0,2*Math.PI);
      ctx.fillStyle=drawing.tones[a.key][0];ctx.fill();
    }
  };
}

function show(){
  stop();
  const h=Number($("history").value),strength=Number($("dose").value);
  $("matches").replaceChildren();
  const panels=record.histories[h].map((cell,j)=>{
    const row=node($("matches"),"div");row.className="match";
    return {row,arms:[robot(row,directions[j],cell[0],"original"),robot(row,directions[j],cell[strength],"full")]};
  });
  const all=panels.flatMap(p=>p.arms);
  const draw=drawing.camera(all,$("camera").value);
  const heights=all.flatMap(a=>a.trace);
  const lo=Math.min(0,Math.floor(10*Math.min(...heights))/10);
  const hi=Math.max(.1,Math.ceil(10*Math.max(...heights))/10);
  const charts=panels.map(p=>graph(p.row,p.arms,lo,hi));
  paint=i=>{
    for(const arm of all){
      draw(arm,i,{name:"ant-foot"},meta);
      arm.height.textContent=arm.trace[Math.min(i,arm.end)].toFixed(3);
    }
    charts.forEach(chart=>chart(i));
  };
  const id=record.index;
  const delta=panels.map(p=>p.arms[1].mean-p.arms[0].mean);
  $("message").textContent="Body "+filename(id)+" · Warmed up toward the "+directions[h].toLowerCase()+
    ". Values beside the bodies show foot height now. The charts show the entire hold.";
  $("result").textContent="This pose and dose · East "+fixed(delta[0])+" · South "+fixed(delta[1])+
    " · East minus south "+fixed(delta[0]-delta[1])+". All heights use simulator length units.";
  $("raw").href="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/foot-goal/bodies/"+filename(id)+".npz";
  $("player").dataset.ready=[id,h,strength].join("/");
  $("player").setAttribute("aria-busy","false");
  $("verdict").textContent=strength===1?
    "Both warm-ups · "+meta.rows.length+" bodies · Mean east minus south "+fixed(meta.contrasts.interaction.mean):
    "Observed maximum · Descriptive dose check";
  query.set("body",id); query.set("warm",directions[h].toLowerCase());
  query.set("hold",strength===1?"double":"maximum");
  query.set("view",$("camera").value);
  history.replaceState(null,"","?"+query);
  seek(frame);
}

async function get(name){
  const response=await fetch("poses/"+name);
  if(!response.ok)throw Error("Missing recording");
  return response.json();
}
function failure(err){
  console.error(err);
  $("message").textContent="Recording unavailable. Select another body or reload the page.";
  $("player").setAttribute("aria-busy","true");
}
async function load(id){
  stop();
  const count=++request;
  record=null;paint=null;
  $("result").textContent=""; $("raw").removeAttribute("href");
  $("player").setAttribute("aria-busy","true");
  delete $("player").dataset.ready;
  $("start").value=id;
  $("message").textContent="Loading body "+filename(id)+"…";
  try{
    const body=await get(meta.rows[id].file);
    if(count!==request)return;
    if(body.index!==id)throw Error("Wrong start");
    record=body;show();
  } catch(e){if(count===request)failure(e);}
}

async function init(){
  meta=await get("switch.json");
  meta.rows.forEach((row,i)=>node($("start"),"option",filename(i)).value=i);
  $("track").max=meta.limit;
  $("history").value=query.get("warm")==="south"?"1":"0";
  $("dose").value=query.get("hold")==="maximum"?"2":"1";
  if(["angle","top","side"].includes(query.get("view")))$("camera").value=query.get("view");
  $("play").onclick=play;
  $("rewind").onclick=()=>{stop();seek(0);};
  $("track").oninput=()=>{stop();seek(Number($("track").value));};
  $("start").onchange=()=>load(Number($("start").value));
  $("typical").onclick=()=>{frame=0;$("dose").value="1";load(meta.example);};
  for (const id of ["camera","history","dose"])$(id).onchange=()=>{if(record)show();};
  const id=Number(query.get("body"));
  await load(query.has("body")&&Number.isInteger(id)&&id>=0&&id<meta.rows.length?id:meta.example);
}
init().catch(failure);
