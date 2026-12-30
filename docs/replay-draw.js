// Display the restored 3D geometry. The camera moves with the torso in x and y only.
// All branches use one orthographic scale per view, fixed over the complete recording.
"use strict";
const drawing = (() => {
  const tones = {
    original:["#6fe6ca","#20bc9d","#086657","#006c5d"],
    random:["#c4b8ff","#9883de","#4d4384","#7150a2"],
    full:["#ffab72","#f88440","#993908","#c44508"]
  };
  const tau=Math.PI*2;
  const xy=(p,a)=>[p[0]*a[0]+p[1]*a[1], p[1]*a[0]-p[0]*a[1],p[2]];

  function stroke(ctx,a,b,color,width) {
    ctx.strokeStyle=color;
    ctx.lineWidth=width;
    ctx.beginPath();
    ctx.moveTo(a[0],a[1]);
    ctx.lineTo(b[0],b[1]);
    ctx.stroke();
  }

  function disk(ctx,p,r,fill,edge,width=1) {
    ctx.beginPath();
    ctx.arc(p[0],p[1],r,0,tau);
    if (fill) {ctx.fillStyle=fill;ctx.fill();}
    if (edge) {ctx.strokeStyle=edge;ctx.lineWidth=width;ctx.stroke();}
  }

  // At a glancing angle a capsule can project almost to a disk.
  function capsule(ctx,a,b,r,color) {
    const dx=b[0]-a[0], dy=b[1]-a[1], length=Math.hypot(dx,dy);
    if (length<.1) { disk(ctx,a,r,color[1]); return; }
    const nx=-dy*r/length, ny=dx*r/length;
    const g=ctx.createLinearGradient(a[0]+nx,a[1]+ny,a[0]-nx,a[1]-ny);
    g.addColorStop(0,color[2]); g.addColorStop(.34,color[1]);
    g.addColorStop(.73,color[0]); g.addColorStop(1,color[1]);
    stroke(ctx,a,b,"#10293680",r*2+2);
    stroke(ctx,a,b,g,r*2);
  }

  function torso(ctx,p,r,color) {
    const g=ctx.createRadialGradient(p[0]-.38*r,p[1]-.46*r,.03*r,p[0],p[1],r);
    g.addColorStop(0,"#ecfff7"); g.addColorStop(.2,color[0]);
    g.addColorStop(.58,color[1]); g.addColorStop(1,color[2]);
    disk(ctx,p,r,g,"#10293666",1.3);
  }

  function direction(ctx,a,b) {
    const theta=Math.atan2(b[1]-a[1],b[0]-a[0]);
    const size=Math.min(Math.hypot(b[1]-a[1],b[0]-a[0]),18);
    stroke(ctx,a,b,"#49310b99",10);
    stroke(ctx,a,b,"#fbd266",6);
    ctx.beginPath();
    ctx.moveTo(b[0]+3*Math.cos(theta),b[1]+3*Math.sin(theta));
    for (const t of [theta+.58,theta-.58])
      ctx.lineTo(b[0]-size*Math.cos(t),b[1]-size*Math.sin(t));
    ctx.closePath();ctx.fillStyle="#ffd450";ctx.fill();
  }

  // A camera's up direction combines world height and leftward displacement.
  // Compute the bounds once, including high poses and the gold orientation arrow.
  function camera(arms,kind) {
    const angle={top:Math.PI/2,side:0,angle:.61}[kind], c=Math.cos(angle),s=Math.sin(angle);
    const height=438,width=720;
    let low=-1.05*s, high=1.05*s+1.24*c;
    for (const arm of arms) for (const pose of arm.poses) {
      for (let k=0;k<pose.length;k++) {
        const y=(pose[k][1]-pose[0][1])*s+pose[k][2]*c;
        const margin=k===0 ? .30 : .13;
        low=Math.min(low,y-margin);
        high=Math.max(high,y+margin);
      }
    }
    const scale=Math.min(210,(height-32)/(high-low));
    const ground=height/2+(high+low)*scale/2;
    return function draw(arm,step,clip,index) {
      const pose=arm.poses[Math.min(step,arm.end)], ctx=arm.canvas.getContext("2d");
      const [x0,y0]=pose[0], color=tones[arm.key];
      const project=([x,y,z])=>[width/2+(x-x0)*scale,ground-((y-y0)*s+z*c)*scale,(y-y0)*c-z*s];
      const pixels=pose.map(project);
      ctx.lineCap="round";
      const field=ctx.createLinearGradient(0,0,0,height);
      field.addColorStop(0,"#173540");field.addColorStop(1,"#28505a");
      ctx.fillStyle=field;ctx.fillRect(0,0,width,height);
      // The grid is anchored in world coordinates, so a moving camera cannot hide travel.
      if (s>.1) {
        for(let i=0;i<14;i++){
          const x=project([Math.floor(x0)-3+i*.5,0,0])[0];
          stroke(ctx,[x,0],[x,height],"#53717a80",1.5);
        }
        for(let i=0;i<24;i++){
          const y=project([0,Math.floor(y0)-5+i*.5,0])[1];
          stroke(ctx,[0,y],[width,y],"#53717a80",1.5);
        }
      } else {
        ctx.fillStyle="#102d36";ctx.fillRect(0,ground,width,height-ground);
        stroke(ctx,[0,ground],[width,ground],"#91acaa",2);
        for(let i=0;i<20;i++) {
          const x=project([Math.floor(x0)-4+i*.5,0,0])[0];
          stroke(ctx,[x,ground+3],[x-8,ground+12],"#85a5a6",2);
        }
      }
      const parts=[],r=index.limb*scale;
      for(let j=1;j<=12;j++){
        const i=j%3===1?0:j-1;
        const floor=k=>project([pose[k][0],pose[k][1],0]);
        stroke(ctx,floor(i),floor(j),"#02131b40",r*2.35);
        parts.push({depth:(pixels[i][2]+pixels[j][2])/2,paint:()=>capsule(ctx,pixels[i],pixels[j],r,color)});
      }
      parts.push({depth:pixels[0][2],paint:()=>torso(ctx,pixels[0],index.torso*scale,color)});
      parts.sort((a,b)=>b.depth-a.depth).forEach(item=>item.paint());
      direction(ctx,pixels[13],pixels[14]);
      if (clip.name==="ant-foot" || clip.name==="ant-hip") {
        const mark=pixels[clip.name==="ant-foot"?3:1];
        disk(ctx,mark,r+8,null,"#173540",8);
        disk(ctx,mark,r+8,null,"#ffda67",4);
      }
    };
  }

  // Rotating the map into the initial goal frame preserves distance and handedness.
  function map(canvas,arms,goal,threshold) {
    const ctx=canvas.getContext("2d"), w=canvas.width, h=canvas.height;
    const points=[...arms.flatMap(arm=>arm.poses.map(p=>p[0])),goal];
    const bounds=i=>[Math.min(...points.map(p=>p[i])),Math.max(...points.map(p=>p[i]))];
    const [x0,x1]=bounds(0),[y0,y1]=bounds(1);
    const scale=Math.min((w-65)/(x1-x0+.6),(h-48)/(y1-y0+.6));
    const view=p=>[w/2+(p[0]-(x0+x1)/2)*scale,h/2-(p[1]-(y0+y1)/2)*scale];
    return step=>{
      ctx.clearRect(0,0,w,h);
      ctx.fillStyle="#f1f5f2";ctx.fillRect(0,0,w,h);
      for(let x=Math.floor(x0)-10;x<=x1+10;x++){
        const px=view([x,0])[0];stroke(ctx,[px,0],[px,h],"#d7e3dd",1.5);
      }
      for(let y=Math.floor(y0)-5;y<=y1+5;y++){
        const py=view([0,y])[1];stroke(ctx,[0,py],[w,py],"#d7e3dd",1.5);
      }
      const origin=view(points[0]);
      ctx.fillStyle="#173540";ctx.fillRect(origin[0]-11,origin[1]-11,22,22);
      disk(ctx,view(goal),threshold*scale,"#fbd267","#785417",3);
      for(const arm of arms){
        const color=tones[arm.key][3],stop=Math.min(step,arm.end);
        ctx.beginPath();ctx.moveTo(...origin);
        for(let i=1;i<=stop;i++)ctx.lineTo(...view(arm.poses[i][0]));
        ctx.setLineDash(arm.key==="random"?[13,8]:[]);
        ctx.lineWidth=5;ctx.strokeStyle=color;ctx.stroke();
        ctx.setLineDash([]);
        disk(ctx,view(arm.poses[stop][0]),8,color,"white",2);
      }
    };
  }
  // One quantized point cloud per decision. Keep the world frame for the goal switch.
  function decode(arm,axis,index) {
    const bytes=Uint8Array.from(atob(arm.points),c=>c.charCodeAt(0));
    const view=new DataView(bytes.buffer);
    if (!Number.isInteger(arm.end) || arm.end>index.limit || view.byteLength!==(arm.end+1)*90)
      throw Error("Incomplete pose record");
    let offset=0;
    function number(){const x=view.getInt16(offset,true);offset+=2;return x/index.scale;}
    return Array.from({length:arm.end+1},()=>
      Array.from({length:15},()=>xy([number(),number(),number()],axis)));
  }
  return {camera,map,tones,xy,decode};
})();
