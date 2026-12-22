import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const out = process.argv[2] || 'E:/2026论文3/outputs/changsha_o3_01a1a94b';
const p = JSON.parse(await fs.readFile(path.join(out, 'workbook_payload.json'), 'utf8'));
const wb = Workbook.create();
const names = ['结果概览','模型比较','组别统计','逐条结果','站点占比','说明与核查'];
const sheets = Object.fromEntries(names.map(n => [n,wb.worksheets.add(n)]));
const font = 'Microsoft YaHei';
const last = p.details.length + 5;
const detailRange = (col) => `'逐条结果'!$${col}$6:$${col}$${last}`;
const sourceTitle = 'CS_airmet_new_PMMDA8CONO2SO2.xlsx';

function addr(col) { let s=''; for(let n=col;n>0;n=Math.floor((n-1)/26))s=String.fromCharCode(65+(n-1)%26)+s; return s; }
function base(sheet,rows,cols,widths) {
  const styleRows=rows>1000?18:rows;
  const range=sheet.getRangeByIndexes(0,0,styleRows,cols);
  range.format.font={name:font,size:10,color:'#243746'};
  range.format.rowHeight=21;
  range.format.verticalAlignment='center';
  sheet.showGridLines=false;
  for(let i=0;i<cols;i++)sheet.getRangeByIndexes(0,i,1,1).format.columnWidthPx=widths[i]||110;
}
function title(sheet,text,subtitle='') {
  sheet.getRange('A2').values=[[text]];
  sheet.getRange('A2').format.font={name:font,size:14,bold:true,color:'#243746'};
  sheet.getRange('A2').format.rowHeight=29;
  if(subtitle)sheet.getRange('A3').values=[[subtitle]];
}
function table(sheet,headers,rows,start=5) {
  const endCol=addr(headers.length);
  sheet.getRange(`A${start}:${endCol}${start}`).values=[headers];
  sheet.getRange(`A${start}:${endCol}${start}`).format={fill:'#284B63',font:{name:font,size:10,bold:true,color:'#FFFFFF'},rowHeight:34,wrapText:true,horizontalAlignment:'center',verticalAlignment:'center'};
  for(let i=0;i<rows.length;i+=4000) {
    const block=rows.slice(i,i+4000);
    sheet.getRangeByIndexes(start+i,0,block.length,headers.length).values=block;
  }
  if(rows.length && rows.length<1000)sheet.getRange(`A${start+1}:${endCol}${start+rows.length}`).format.borders={bottom:{style:'hair',color:'#E6EBEF'}};
}
function records(rows,keys){return rows.map(r=>keys.map(k=>r[k]??null));}

const overview=sheets['结果概览'];
base(overview,34,9,[175,110,90,110,115,120,125,100,120]);
title(overview,'长沙 O3 聚类','全部10个站点');
overview.tabColor='#284B63';
const hs=['季节','记录数','GMM组分数','方差形式','低后验比例','重抽样同K比例','重抽样ARI中位','Kmeans组数','Kmeans轮廓系数'];
table(overview,hs,p.summary.map(r=>[r['季节'],r['记录数'],r.GMM_K,r['GMM方差形式'],r['GMM后验概率小于0.6比例'],r['Bootstrap相同K比例'],r.Bootstrap_ARI中位数,r.Kmeans_K,r['Kmeans轮廓系数']]));
overview.getRange('B6:D9').setNumberFormat('0');
overview.getRange('E6:F9').setNumberFormat('0.0%');
overview.getRange('G6:G9').setNumberFormat('0.000');
overview.getRange('I6:I9').setNumberFormat('0.000');
overview.getRange('A12').values=[['原始数值概况']];
table(overview,['季节','记录均值','记录中位数','有记录日期数','GMM平均最大后验','GMM轮廓系数','标签随浓度单调','候选组数上界','重抽样次数'],p.summary.map(r=>[r['季节'],r['原始均值'],r['原始中位数'],r['日期数'],r['GMM平均最大后验概率'],r['GMM轮廓系数'],r['GMM类别沿浓度单调']?'是':'否',6,r['Bootstrap次数']]),14);
overview.getRange('B15:C18').setNumberFormat('0.0');
overview.getRange('E15:F18').setNumberFormat('0.000');
overview.getRange('A21:I24').values=[
 ['数值口径','单位待确认',null,'类别含义','统计组分',null,'分组范围','季节内有效',null],
 ['样本单位','站点日记录',null,'站点处理','不做平均',null,'模型选择','GMM用BIC',null],
 ['主分析','保留全部记录',null,'低后验标记','概率小于0.6',null,'具体限制','见说明与核查',null],
 ['重要提示','冬季K达到上界',null,'解释边界','不代表污染机制',null,'稳定性','见模型比较',null]
];
if(p.supplement){
  overview.getRange('A27').values=[['K-means重抽样']];
  table(overview,['季节','同K比例','ARI中位数','ARI第10百分位','ARI最小值'],p.supplement.map(r=>[r['季节'],r['Kmeans重抽样同K比例'],r['Kmeans重抽样ARI中位数'],r['Kmeans重抽样ARI_P10'],r['Kmeans重抽样ARI最小值']]),29);
  overview.getRange('B30:B33').setNumberFormat('0.0%');
  overview.getRange('C30:E33').setNumberFormat('0.000');
}

const comparison=sheets['模型比较'];
base(comparison,380,12,[165,100,100,70,130,130,105,90,105,130,125,90]);
title(comparison,'模型比较','季节内比较');
const ck=['季节','方法','方差形式','K','BIC','AIC','轮廓系数','收敛','迭代次数','最小硬分组人数','与最小BIC之差','选中'];
table(comparison,['季节','方法','方差形式','K','BIC','AIC','轮廓系数','收敛','迭代次数','最小组记录数','ΔBIC','选中'],records(p.comparison,ck));
comparison.getRange('E6:G73').setNumberFormat('0.000');
comparison.getRange('K6:K73').setNumberFormat('0.000');
comparison.getRange('A77').values=[['7天日期块重抽样']];
const bk=['季节','重复','块长度_天','抽样行数','选中K','方差形式','ARI','与参考K相同','收敛'];
table(comparison,['季节','重复编号','块长/天','抽样记录数','选中K','方差形式','ARI','与参考K相同','收敛'],records(p.bootstrap,bk),79);
comparison.getRange(`G80:G${79+p.bootstrap.length}`).setNumberFormat('0.000');
if(p.kmeans_bootstrap){
  comparison.getRange('A203').values=[['K-means相同日期块检验']];
  table(comparison,['季节','重复编号','选中K','ARI'],records(p.kmeans_bootstrap,['季节','重复','选中K','ARI']),205);
  comparison.getRange('D206:D325').setNumberFormat('0.000');
}
if(p.gmm_multistart){
  comparison.getRange('A329').values=[['GMM 多初始化复核']];
  table(comparison,['季节','随机种子','n_init','固定K','BIC','ARI','收敛'],records(p.gmm_multistart,['季节','随机种子','n_init','K','BIC','ARI','收敛']),331);
  comparison.getRange('E332:F351').setNumberFormat('0.000');
}
comparison.freezePanes.freezeRows(5);

const groups=sheets['组别统计'];
base(groups,55,16,[165,105,65,105,90,105,105,105,95,95,95,95,135,120,120,100]);
title(groups,'组别统计','仅季节内排序');
const gk=['季节','方法','组别','人数','占比','均值','中位数','标准差','最小值','P25','P75','最大值','平均最大后验概率','组分均值','组分标准差','组分权重'];
table(groups,['季节','方法','组别','记录数','记录占比','记录均值','中位数','标准差','最小值','P25','P75','最大值','平均最大后验','组分均值','组分标准差','组分权重'],records(p.groups,gk));
groups.getRange(`E6:E${p.groups.length+5}`).setNumberFormat('0.0%');
groups.getRange(`F6:O${p.groups.length+5}`).setNumberFormat('0.00');
groups.getRange(`P6:P${p.groups.length+5}`).setNumberFormat('0.0%');
groups.freezePanes.freezeRows(5);

const detail=sheets['逐条结果'];
console.log('WRITING_DETAIL',p.details.length);
base(detail,p.details.length+5,11,[175,112,90,105,85,90,85,145,145,110,290]);
title(detail,'逐条结果','全部记录保留');
const detailValues=p.details.map(r=>{const n=[...r];n[1]=new Date(`${n[1]}T00:00:00Z`);return n;});
table(detail,['原表行号','日期','站点','O3原始值','季节','研究年','GMM组','最大后验概率','归属待定(<0.6)','Kmeans组','数据核查标记'],detailValues);
console.log('DETAIL_WRITTEN');
detail.getRange(`B6:B${last}`).setNumberFormat('yyyy-mm-dd');
detail.getRange(`D6:D${last}`).setNumberFormat('0');
detail.getRange(`H6:H${last}`).setNumberFormat('0.000');
detail.getRange(`H6:H${last}`).conditionalFormats.add('cellIs',{operator:'lessThan',formula:0.6,format:{fill:'#FFF1CC',font:{color:'#7C5200'}}});
console.log('DETAIL_FORMATTED');
detail.freezePanes.freezeRows(5);detail.freezePanes.freezeColumns(3);
for(let i=0;i<p.details.length;i++)if(p.details[i][10])detail.getRange(`K${i+6}`).format={wrapText:true,rowHeight:38,fill:'#FFF1CC'};
// Counts are frozen analysis outputs; the notes state that model updates require rerunning Python.
// Keep the simple reported proportions linked to their counts in this workbook.
for(let i=0;i<p.groups.length;i++){
  const row=i+6;
  const seasonRow=6+p.summary.findIndex(r=>r['季节']===p.groups[i]['季节']);
  groups.getRange(`E${row}`).formulas=[[`=D${row}/'结果概览'!$B$${seasonRow}`]];
}
console.log('SUMMARY_LINKED');

const station=sheets['站点占比'];
base(station,p.stations.length+5,7,[175,100,110,85,125,145,110]);
title(station,'站点占比','各站点分别统计');
const sk=['季节','站点','方法','组别','该组记录数','站点季节记录数','站内占比'];
table(station,['季节','站点','方法','组别','该组记录数','站点季节记录数','站内占比'],records(p.stations,sk));
station.getRange(`G6:G${p.stations.length+5}`).setNumberFormat('0.0%');
station.freezePanes.freezeRows(5);

const notes=sheets['说明与核查'];
base(notes,32,2,[230,950]);
title(notes,'说明与核查','统计口径待确认');
const nrows=[
 ['输入与时间',`${sourceTitle}；2015-03-01至2025-02-28；10站点，35,646条站点日记录。`],
 ['O3含义','用户确认CO3为臭氧；统计口径和单位尚未确认。未使用MDA8名称、空气质量阈值或健康等级。'],
 ['季节与研究年','春3—5月，夏6—8月，秋9—11月，冬12—2月。保留原custom_year：1—2月归入前一年，研究年为3月至次年2月。'],
 ['站点处理','每条站点日记录等权参与，不对站点平均。站点覆盖程度略有不同，因此各站对拟合的影响并非严格等权。'],
 ['缺测信息','完整日历跨度3653天，其中53天全站无记录；另缺354个局部站点日，总缺884个站点日。未插值或填补。'],
 ['特征与预处理','仅使用CO3。季节内做z标准化用于数值计算，输出均值与标准差还原原数值。站点、日期、气象字段未输入模型。'],
 ['GMM选择','在K=1至6及full/tied两种方差形式中，以BIC最小者作为探索性候选；n_init=20，种子20261105，tol=1e-4。'],
 ['K-means对照','K=2至6，n_init=30；按全部原始记录的精确一维轮廓系数选择。轮廓系数高不证明存在天然污染类型。'],
 ['类别命名','GMM组分和K-means组别均按本季节均值从小到大编号。不同季节的同一编号不代表同一浓度区间。'],
 ['GMM解释限制','GMM组分可能仅用于逼近偏态或厚尾连续分布。统计组分数量不能直接解释为独立污染过程或气象扩散类型。'],
 ['概率标记','最大后验概率小于0.6仅为工作性归属不确定标记，记录均保留；0.6不是经验证的物理或环境阈值。'],
 ['相关性与BIC','同日站点和相邻日期并不独立。BIC作为候选密度模型的描述性比较依据，不将其理想iid结论当作本数据的证明。'],
 ['日期块重抽样','每季30次；每个研究年内按真实日历抽连续7天移动块，同日全部站点共同抽取。每次重选K与方差形式，n_init=5。'],
 ['重抽样解释','ARI在同一批原始记录上比较分配，衡量扰动稳定性，不是准确率或样本外预测性能；30次为探索性检验。K-means另用相同日期块重抽样并重新选择K。'],
 ['类别数上界','冬季GMM在K=1至6候选中选到6，达到搜索上界。不得据此认定真实最优就是六类。'],
 ['待核查记录','原表第356、357行：1335A，2016-02-24数值177；2016-02-25数值300。同日其他站记录提示局部突增。主分析保留。'],
 ['冬季敏感性',`仅在补充分析中暂不纳入两条待核查记录：GMM选K=${p.sensitivity.GMM_K}，方差=${p.sensitivity['GMM方差形式']}，共同记录ARI=${p.sensitivity['GMM分配_共同记录ARI'].toFixed(3)}。结果不能替换主分析。`],
 ['结果更新','本表模型分配和统计量是本次拟合快照。修改单元格不会重新训练模型；更新数据后须重新运行分析脚本。'],
 ['原始字段','四个分季节CSV保留原表全部字段，并补充原表行号、组别、后验概率和核查标记，便于连接后续气象分析。'],
 ['输入校验SHA256',p.metadata.source_sha256],
 ['方法来源：GMM','https://scikit-learn.org/stable/modules/mixture.html'],
 ['方法来源：模型选择','https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html'],
 ['方法来源：聚类指标','https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation']
];
table(notes,['项目','说明'],nrows);
notes.getRange(`B6:B${nrows.length+5}`).format.wrapText=true;
notes.getRange(`A6:B${nrows.length+5}`).format.rowHeight=41;
notes.freezePanes.freezeRows(5);

wb.recalculate();
console.log('RENDERING');
for(const name of names) {
  const range=name==='说明与核查'?'A1:B14':name==='逐条结果'?'A1:K14':name==='组别统计'?'A1:P15':name==='模型比较'?'A1:L15':name==='站点占比'?'A1:G17':'A1:I33';
  const view=await wb.render({sheetName:name,range,scale:1,format:'png'});
  await fs.writeFile(path.join(out,`preview_${name}.png`),new Uint8Array(await view.arrayBuffer()));
}
const summaryCheck=await wb.inspect({kind:'table',range:'结果概览!A5:I9',include:'values,formulas',tableMaxRows:5,tableMaxCols:9,maxChars:4500});
console.log(summaryCheck.ndjson);
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:20},summary:'Final formula error scan',maxChars:1500});
console.log(errors.ndjson);
const result=await SpreadsheetFile.exportXlsx(wb);
const dest=path.join(out,'长沙O3_分季节聚类结果.xlsx');
await result.save(dest);
console.log('WORKBOOK_EXPORTED',dest);
