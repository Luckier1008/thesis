import fs from 'node:fs/promises';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const data=JSON.parse(await fs.readFile('reports/metrics.json','utf8'));
const wb=Workbook.create(),font='Helvetica Neue',dark='#233B50';
const dims=[],headers=[],blocks=[],fields=['leading_edge_erosion','coating_detachment','crack'];
const n=data.length/3;
const letter=i=>String.fromCharCode(i+65);
function tab(name,title) {
 const sh=wb.worksheets.add(name);sh.showGridLines=false;
 const r=a=>sh.getRange(a);
 r('A2:K'+(n*6+36)).format.font={name:font,size:10,color:dark};
 r('A2:A3').format.columnWidth=2.83203125;r('B2').format.columnWidth=25;
 r('C2:K2').format.columnWidth=13.5;
 r('A2:K'+(n*6+36)).format.verticalAlignment='center';
 r('B2').values=[[title]];r('B2').format.font={name:font,size:14,bold:true,color:dark};
 r('B2:K2').format.borders={bottom:{style:'thin',color:'#91B4C7'}};r('B2').format.rowHeight=22;
 r('B3').values=[[name]];r('B3').format.font={name:font,size:10,color:'#336B87'};
 dims.push(name);return sh;
}
const pct='0.00%',dec='0.00',diff='+0.00;-0.00;0.00';
function table(sh,start,title,labels,values,formats,delta=false){
 const r=a=>sh.getRange(a),width=labels.length,last=letter(width),first=start+3,end=first+values.length-1;
 r('A'+start).values=[['x']];r('A'+start).format.font={name:font,size:10,color:'#B8C6D1'};
 r('B'+start).values=[[title]];r('B'+start+':K'+start).format.fill='#DFEBF1';
 r('B'+start).format.font={name:font,size:10,bold:true,color:dark};r('B'+(start+1)).format.rowHeight=6;
 const head='B'+(start+2)+':'+last+(start+2);headers.push(sh.name+'!'+head);
 r(head).values=[labels];r(head).format.fill='#F2F2F2';r(head).format.horizontalAlignment='center';r(head).format.font={name:font,size:10,bold:true,color:dark};
 r('B'+(start+2)+':'+last+end).format.rowHeight=14;
 r('B'+first+':'+last+end).values=values;r('C'+first+':'+last+end).format.horizontalAlignment='right';
 r('B'+first+':'+last+first).format.fill='#ECF4F6';
 formats.forEach((fmt,j)=>r(letter(j+2)+first+':'+letter(j+2)+end).setNumberFormat(fmt));
 if(delta){
  r('K'+first+':K'+end).formulas=values.map((_,j)=>['=(D'+(first+j)+'-D$'+first+')*100']);
  blocks.push([sh.name,first,end]);
 }
 return end+2;
}
for(const [id,name,desc] of [['all','全量验证','验证集 166 张，353 个目标'],['real','原始图像','原始图像 70 张，113 个目标'],['synthetic','合成图像','含合成缺陷的图像 96 张，240 个目标']]){
 const a=data.filter(x=>x.group===id),sh=tab(name,'风机叶片缺陷检测对比  /  '+desc);
 const rows=keys=>a.map(r=>keys.map(k=>r[k]));
 let row=table(sh,5,'检测精度与 YOLO26s 的差值（百分点）',['模型','AP50','AP50–95','AP75','AP_S','AP_M','AP_L','P@0.25','R@0.25','差值 (pp)'],rows(['model','mAP50','mAP50_95','mAP75','AP_S','AP_M','AP_L','P25','R25']).map(v=>[...v,null]),[...Array(8).fill(pct),diff],true);
 row=table(sh,row,'各类缺陷的 AP50、AP50–95 和召回率',['模型',...['侵蚀','涂层','裂纹'].flatMap(x=>[x+' AP50',x+' AP',x+' R'])],rows(['model',...fields.flatMap(f=>['AP50_'+f,'AP_'+f,'R_'+f])]),Array(9).fill(pct));
 row=table(sh,row,'固定阈值 0.25 的匹配结果与最佳 F1 工作点',['模型','正确检出','误检','漏检','F1@0.25','最佳阈值','最佳点 P','最佳点 R','最高 F1'],rows(['model','TP','FP','FN','F125','best_conf','Pbest','Rbest','F1best']),['0','0','0',pct,'0.0000',pct,pct,pct]);
 sh.getRange('B'+row).values=[['同类预测框按置信度降序匹配，IoU 至少为 0.5。每个子集独立计算最佳 F1 阈值。']];
 sh.getRange('B'+(row+1)).values=[['使用全量验证集选择权重。原始图像和合成图像均来自同一验证集，没有独立测试集。']];
}
const sh=tab('效率与成本','推理效率与训练成本  /  RTX 5070，单张 1024 × 1024，FP32');
const all=data.filter(x=>x.group==='all');
let row=table(sh,5,'三轮测速各预热 50 次、计时 300 次，取三轮平均延迟的中位数',['模型','推理参数 M','全部参数 M','GFLOPs','权重 MiB','前向 ms','FPS','端到端 ms','训练 min','最佳轮次'],all.map(r=>[r.model,r.params_M,r.all_params_M,r.GFLOPs,r.weights_MiB,r.ms,r.fps,r.e2e_ms,r.training_min,r.best_epoch]),[...Array(8).fill(dec),'0']);
row=table(sh,row,'相对 YOLO26s 的差值及训练峰值显存',['模型','参数差 M','计算量差 G','前向差 ms','FPS 差','总延迟差 ms','显存 MiB'],all.map(r=>[r.model,null,null,null,null,null,r.peak_MiB]),[diff,diff,diff,diff,diff,'#,##0']);
sh.getRange('C'+(row-n-1)+':G'+(row-2)).formulas=all.map((_,i)=>['C','E','G','H','I'].map(c=>'='+c+(8+i)+'-'+c+'$8'));
for(const note of ['端到端计时从已解码图像开始，包含预处理、推理、后处理和结果回传。','GFLOPs 由 PyTorch 估算，未登记的自定义算子可能低估计算量。检查点文件含不同的附加状态。','历史模型未记录同口径峰值显存，相应单元格留空。数据来自每个模型的验证预测、测速记录和训练日志。'])sh.getRange('B'+row++).values=[[note]];
wb.recalculate();
if(Math.abs(sh.getRange("C"+(row-5)).values[0][0]-(all.at(-1).params_M-all[0].params_M))>1e-7)throw Error("efficiency deltas");
for(const [name,f,e] of blocks){
 const sheet=wb.worksheets.getItem(name),d=data.filter(x=>x.group===['all','real','synthetic'][dims.indexOf(name)]);
 if(Math.abs(sheet.getRange('K'+e).values[0][0]-100*(d.at(-1).mAP50_95-d[0].mAP50_95))>1e-7)throw Error(name);
}
console.log((await wb.inspect({kind:'table',range:'全量验证!B7:K'+(7+n),include:'values,formulas',tableMaxRows:14,tableMaxCols:10})).ndjson);
const scan=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:30}});console.log(scan.ndjson);
for(const name of dims){
 const img=await wb.render({sheetName:name,range:'A1:K'+(name==='效率与成本'?2*n+16:3*n+18),scale:1,format:'png'});
 await fs.writeFile('build/'+name+'.png',new Uint8Array(await img.arrayBuffer()));
}
await fs.writeFile('build/table-layout.json',JSON.stringify({dims,headers}));
await (await SpreadsheetFile.exportXlsx(wb)).save('build/check.xlsx');
