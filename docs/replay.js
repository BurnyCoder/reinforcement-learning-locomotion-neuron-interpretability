// Read one start at a time. Each link points to a case from the published manifest.
// The intervention effects are archived measurements, never inferred from pixels.
"use strict";
const $=id=>document.getElementById(id);
const pad=i=>String(i).padStart(3,"0");
const repo="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/";
const measures={
  crouch:["Mean torso height","A positive change means the torso stayed lower during the hold."],
  hip:["Mean hip 1 angle","Follow the gold ring. Decreasing the joint angle counts as positive."],
  delay:["Forward progress","Distance along the initial goal direction at release. Less travel counts as positive."],
  lean:["Mean torso tilt","A larger upward angle of the gold arrow counts as positive."],
  left:["Leftward travel","Positive travel is left of the initial goal bearing. A larger shift to that side counts as positive."],
  rotation:["Torso rotation","The arrow shows heading. More counterclockwise rotation from hold start to release counts as positive."],
  sideways:["Leftward travel","Negative travel is to the right of the initial goal bearing. A larger rightward shift counts as positive."],
  foot:["Mean foot 1 height","Follow the gold ring. A higher average foot tip during the hold counts as positive."],
  spring:["Peak clearance","A larger peak height of the lowest surface of the entire robot counts as positive."],
  inversion:["Time inverted","The fraction of the hold with the torso upside down. An increase counts as positive."]
};
let index, clip, phase, start, frame, tick, animation, request=0;

function show(node,tag,text) {
  const item=document.createElement(tag);
  item.textContent=text;
  node.append(item);
  return item;
}

function format(x,contrast=false) {
  const suffix=["lean","rotation","hip"].includes(kind())?"°":kind()==="inversion"?(contrast?" pp":"%"):"";
  const displayed=kind()==="inversion"?100*x:x;
  const digits=suffix?1:3;
  const magnitude=displayed!==0 && Number(displayed.toFixed(digits))===0 ?
    displayed.toPrecision(2) : displayed.toFixed(digits);
  return (contrast && x>0?"+":"")+magnitude+suffix;
}
function kind(){return clip.name.slice(4);}
function seconds(step){return (step*index.dt).toFixed(2)+" s";}

// These numbers use the saved states before the 3D geometry is rounded.
// A frozen robot has no observation beyond its own terminal state.
function snapshots(arms) {
  const table=$("snapshots"), body=table.tBodies[0], example=clip.snapshots[phase][start];
  if(arms.length!==example.length)throw Error("Wrong number of recorded panels");
  $("snap-title").textContent=clip.coordinate+" at two instants";
  $("after").textContent="+"+seconds(index.after-index.release);
  const note={
    inversion:"Yes means the torso’s up axis points below horizontal.",
    spring:"A negative value means slight overlap with the simulated floor.",
    rotation:"A positive turn is counterclockwise from the start of the hold.",
    left:"Negative positions lie to the right of the original path.",
    sideways:"Negative positions lie to the right of the original path."
  }[kind()]||"";
  $("snap-caption").textContent="Switch between Release and "+$("after").textContent+
    " to see the last edited pose and the pose after "+(index.after-index.release)+
    " ordinary decisions. "+note;
  for(const key of ["release","after"]){
    table.querySelector("th."+key).textContent=seconds(index[key]);
  }
  body.replaceChildren();
  arms.forEach((arm,j)=>{
    const row=body.insertRow(), head=show(row,"th",{original:"Original",random:"Random",full:"Held neuron"}[arm.key]);
    head.scope="row";
    head.style.color=drawing.tones[arm.key][0];
    for(const [k,key] of ["release","after"].entries()){
      const value=example[j][k];
      if((value===null)!==(arm.end<index[key]))throw Error("Time outside the recorded trajectory");
      const shown=value===null?"Ended":kind()==="inversion"?(value?"Yes":"No"):format(value);
      show(row,"td",shown).className=key;
    }
  });
  if(example.flat().includes(null))$("snap-caption").textContent+=" Ended means this panel had already stopped.";
}

function comparison(change) {
  const [subject,up,down]={
    crouch:["Mean torso height","lower","higher"],
    hip:["The average hip angle","smaller","larger"],
    delay:["Forward progress","smaller","larger"],
    lean:["Mean torso elevation angle","larger","smaller"],
    left:["The path at release","farther left","farther right"],
    rotation:["The total turn","more counterclockwise","more clockwise"],
    sideways:["The path at release","farther right","farther left"],
    foot:["Mean foot height","higher","lower"],
    spring:["Peak clearance","higher","lower"],
    inversion:["The fraction of time inverted","higher","lower"]
  }[kind()];
  if (change===0) return subject+" was identical in the two runs.";
  const unit=["hip","lean","rotation","inversion"].includes(kind())?"":" units";
  const magnitude=format(Math.abs(change),true).slice(1)+unit;
  return subject+" was "+magnitude+" "+(change>0?up:down)+" with the hold.";
}

// https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/DataView/getInt16
// Read signed little-endian positions. Only the displayed geometry is rounded.
function stop() {
  cancelAnimationFrame(animation);
  animation=null;
  $("play").textContent="▶ Play";
}

// Time follows the saved decisions, independent of the display refresh rate.
// https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame
function controls(arms,record) {
  const range=$("step"), last=Math.max(...arms.map(a=>a.end));
  const map=drawing.map($("map"),arms,drawing.xy(record.goal,record.axis),index.threshold);
  let draw=drawing.camera(arms,$("camera").value), initial=true;
  snapshots(arms);
  $("after").disabled=last<index.after;
  $("release").disabled=last<index.release;
  range.max=last;
  tick=i=>{
    frame=i;
    range.value=i;
    $("snapshots").dataset.now=i===index.release?"release":i===index.after?"after":"";
    const event=i<index.warm?"Before":i<index.release?"Hold":"Released";
    $("time").textContent=seconds(i)+" · "+event;
    range.setAttribute("aria-valuetext",$("time").textContent);
    for(const arm of arms){
      draw(arm,i,clip,index);
      arm.status.textContent=i<arm.end?event:(arm.hit?"Arrived":"Window ended")+" · "+seconds(arm.end);
    }
    map(i);
  };
  const seek=i=>{stop();initial=false;tick(Math.min(last,i));};
  range.oninput=()=>seek(+range.value);
  $("hold").onclick=()=>seek(index.warm);
  $("release").onclick=()=>seek(index.release);
  $("after").onclick=()=>seek(index.after);
  $("end").onclick=()=>seek(last);
  $("camera").onchange=()=>{
    draw=drawing.camera(arms,$("camera").value);
    tick(frame);
  };
  $("play").onclick=()=>{
    if(animation!==null){stop();return;}
    if(initial || frame>=last)tick(0);
    initial=false;
    $("play").textContent="Ⅱ Pause";
    let at=frame, prev=performance.now();
    function advance(now) {
      at+=Math.max(0,now-prev)*Number($("speed").value)/(1000*index.dt);
      prev=now;
      const i=Math.min(Math.floor(at),last);
      if(i!==frame)tick(i);
      if(i>=last)stop();
      else animation=requestAnimationFrame(advance);
    }
    animation=requestAnimationFrame(advance);
  };
  // Open at the end of the hold so the comparison is visible even with playback paused.
  tick(Math.min(last,index.release));
}

function cases() {
  const values=clip[phase];
  const high=Math.max(0,...values), low=Math.min(0,...values);
  const x=i=>76+444*i/(values.length-1);
  const y=v=>18+116*(high-v)/(high-low || 1);
  const tree=document.createElementNS("http://www.w3.org/2000/svg","svg");
  tree.setAttribute("viewBox","0 0 540 175");
  tree.setAttribute("role","img");
  tree.setAttribute("aria-label","Signed change on each start. The gold marker is the current selection.");
  $("cases").replaceChildren(tree);
  function symbol(tag,attrs,text){
    const el=document.createElementNS(tree.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    if(text!==undefined)el.textContent=text;
    tree.append(el);
    return el;
  }
  for(const v of new Set([0,low,high])){
    symbol("line",{x1:76,x2:520,y1:y(v),y2:y(v),stroke:v===0?"#49666a":"#d4dfdc"});
    if(v===0 || Math.abs(y(v)-y(0))>18)
      symbol("text",{x:69,y:y(v)+5,"text-anchor":"end"},v===0?"0":format(v));
  }
  for(const i of [0,Math.floor(values.length/2),values.length-1])
    symbol("text",{x:x(i),y:163,"text-anchor":"middle"},"#"+pad(i));
  for (const i of [...values.keys()].filter(k=>k!==start).concat(start)){
    const selected=i===start;
    const dot=symbol("circle",{cx:x(i),cy:y(values[i]),r:selected?6.5:3.6,
      fill:selected?"#ffcd56":values[i]<0?"#b65b29":"#007866",
      stroke:selected?"#142f35":"none","stroke-width":2,"data-start":i});
    const label=document.createElementNS(tree.namespaceURI,"title");
    label.textContent="Start "+pad(i)+" · "+format(values[i],true);
    dot.append(label);
    dot.onclick=()=>load(clip,phase,i);
  }
  const pos=values.filter(x=>x>0).length,neg=values.filter(x=>x<0).length;
  $("distribution").textContent=pos+" positive, "+neg+" negative and "+(values.length-pos-neg)+
    " zero. Select any dot or start number to replay it. Gold marks this start.";
}

function panel(data,key,label,value,axis,metric) {
  const card=show($("scenes"),"div","");
  card.className="scene";
  card.style.setProperty("--accent",drawing.tones[key][0]);
  const status=show(show(card,"h2",label),"span","");
  const canvas=show(card,"canvas","");
  canvas.width=720;canvas.height=438;
  canvas.setAttribute("aria-label",label+" · "+metric+" "+format(value));
  show(show(card,"p",format(value)),"span",metric);
  return {key,canvas,status,end:data.end,hit:data.hit,poses:drawing.decode(data,axis,index)};
}

function scene(data) {
  const main=phase==="replicate", [metric,words]=measures[kind()];
  const measured=data.measure[clip.name];
  if(measured.change!==clip[phase][start])throw Error("Effect does not match the selected start");
  const arms=[], slots=[["original","Original","original"],["full","Held neuron","full"+clip.slot]];
  if(main)slots.splice(1,0,["random","Random","random"+clip.slot]);
  $("scenes").classList.toggle("pair",!main);
  $("scenes").replaceChildren();
  slots.forEach(([key,label,id],j)=>arms.push(panel(data.arms[id],key,label,measured.values[j],data.axis,metric)));
  $("metric").textContent="Held vs. original · start "+pad(start);
  $("delta").textContent=format(measured.change,true);
  $("delta").dataset.sign=measured.change<0?"negative":measured.change>0?"positive":"zero";
  $("meaning").textContent=comparison(measured.change)+" Each dot compares the two runs on one start.";
  const angle=Math.atan2(data.axis[1],data.axis[0])*180/Math.PI;
  $("heading").textContent="Initial bearing "+angle.toFixed(1)+"° in world coordinates. The map turns the goal direction to the right.";
  $("guide").textContent=words+" The numbers under the bodies summarize the whole hold or the change at release.";
  $("message").textContent=(main && start===clip.start?"Filmed start. ":"")+
    (main?"The middle panel shows the first length-matched random change.":"Full circle. Only the original and the held neuron were recorded on these starts.");
  $("method").textContent="Press Play to start at the initial pose. Orange holds "+clip.neuron+" at "+
    parseFloat(clip.level).toFixed(3)+" from "+seconds(index.warm)+" to "+seconds(index.release)+
    ". All subsequent actions come from the original controller. The movement test used new starts in the narrow sector. Full-circle trials are descriptive.";
  cases();
  controls(arms,data);
  $("source").href=repo+"results/"+clip.study+"/"+phase+"/"+pad(start)+".npz";
  $("movie").href=clip.name+".mp4";
  $("back").href="./?clip="+clip.name+"#"+clip.section;
  $("method-link").href=repo+"docs/replay.md";
  $("scenes").dataset.ready=[clip.name,phase,start].join("/");
  for (const id of ["player","outcome"]) {
    $(id).hidden=false;
    $(id).inert=false;
    $(id).removeAttribute("aria-busy");
  }
}

// Use a fixed catalog of public files and reject stale transfers during rapid changes.
async function load(choice,split,i) {
  stop();
  const token=++request;
  clip=choice;
  phase=split==="bearings"?"bearings":"replicate";
  start=Number.isInteger(i) && i>=0 && i<clip[phase].length?i:0;
  // Keep the plot in place when a reader selects a point near the foot of the page.
  for(const id of ["player","outcome"]){
    $(id).setAttribute("aria-busy","true");
    $(id).inert=true;
  }
  delete $("scenes").dataset.ready;
  $("message").textContent="Reading recorded poses…";
  $("source").removeAttribute("href");
  $("movie").removeAttribute("href");
  $("title").textContent=clip.title;
  $("unit").textContent=clip.neuron+"  /  held at "+parseFloat(clip.level).toFixed(3)+(clip.artificial?"  /  twice the discovery sample maximum":"");
  $("verdict").textContent=clip.passed?"Passed the main movement test":"Did not pass the main movement test";
  $("verdict").classList.toggle("warn",!clip.passed);
  $("clip").value=clip.name;
  $("split").value=phase;
  $("start").replaceChildren(...clip[phase].map((_,k)=>new Option(pad(k),k)));
  $("start").value=start;
  const query=new URLSearchParams({clip:clip.name,set:phase,start});
  history.replaceState(null,"","?"+query);
  const name=clip.study+"-"+phase+"-"+pad(start)+".json";
  try{
    if(!Object.hasOwn(index.files,name))throw Error("Unknown start");
    const response=await fetch("poses/"+name);
    if(!response.ok)throw Error("Missing file");
    const data=await response.json();
    if(token!==request)return;
    if(data.start!==start || data.study!==clip.study || data.phase!==phase)throw Error("Wrong start");
    scene(data);
  }catch(error){
    if(token===request){
      $("message").textContent="Could not load these poses. "+error.message;
      $("player").hidden=$("outcome").hidden=true;
    }
  }
}

async function setup() {
  const response=await fetch("poses/index.json?v=release");
  if(!response.ok)throw Error("Missing motion index");
  index=await response.json();
  const find=name=>index.clips.find(c=>c.name===name) || index.clips[0];
  const params=new URLSearchParams(location.search);
  const initial=find(params.get("clip"));
  const phase=params.get("set")==="bearings"?"bearings":"replicate";
  $("clip").replaceChildren(...index.clips.map(c=>new Option(c.title+" · "+c.neuron,c.name)));
  $("clip").onchange=()=>{const c=find($("clip").value);load(c,"replicate",c.start);};
  $("split").onchange=()=>load(clip,$("split").value,0);
  $("start").onchange=()=>load(clip,$("split").value,+$("start").value);
  $("as-filmed").onclick=()=>load(clip,"replicate",clip.start);
  for(const [id,direction] of [["prev",-1],["next",1]])
    $(id).onclick=()=>{const s=$("split").value,n=clip[s].length;load(clip,s,(start+n+direction)%n);};
  load(initial,phase,params.has("start")?+params.get("start"):phase==="replicate"?initial.start:0);
}
setup().catch(error=>{$("message").textContent=error.message;});
