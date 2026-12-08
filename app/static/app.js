(function(){
var $=function(i){return document.getElementById(i)},S={set:'overlap',seed:1},cfg,R,rid=0,CUSTOM=false;
var COL={random:'#7a8794',uncertainty:'#c4452f',committee:'#2563a8'};
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function pct(v){return (v*100).toFixed(1)+'%'}
function sh(k){return cfg.strategies[k].split(' (')[0]}
function chips(){$('sets').innerHTML=Object.keys(cfg.datasets).map(function(k){return '<button type="button" class="chip'+(S.set===k&&!CUSTOM?' on':'')+'" data-k="'+k+'">'+esc(cfg.datasets[k].label)+'</button>'}).join('');
 $('sets').querySelectorAll('.chip').forEach(function(b){b.onclick=function(){S.set=b.dataset.k;CUSTOM=false;chips();load();bench()}});$('sdesc').textContent=CUSTOM?'Showing your pasted data.':cfg.datasets[S.set].about}
function draw(){var W=360,H=280,pl=34,pr=8,pt=8,pb=30,c=R.counts,lo=1,hi=0;
 Object.keys(R.mean).forEach(function(k){R.mean[k].forEach(function(v){lo=Math.min(lo,v);hi=Math.max(hi,v)})});
 lo=Math.floor(lo*25)/25;hi=Math.ceil(hi*25)/25;if(hi>1){hi=1;lo=Math.min(lo,0.84)}if(hi-lo<0.16-1e-9)lo=hi-0.16;
 var x0=c[0],x1=c[c.length-1];function X(v){return pl+(v-x0)/(x1-x0)*(W-pl-pr)}function Y(v){return pt+(1-(v-lo)/(hi-lo))*(H-pt-pb)}
 var s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Balanced accuracy against number of labels for each strategy">';
 for(var i=0;i<=4;i++){var v=lo+(hi-lo)*i/4;s+='<line x1="'+pl+'" x2="'+(W-pr)+'" y1="'+Y(v)+'" y2="'+Y(v)+'" stroke="#e6ecf2"/><text x="'+(pl-5)+'" y="'+(Y(v)+3)+'" font-size="9" text-anchor="end" fill="#5c6b78">'+Math.round(v*100)+'</text>'}
 [x0,25,50,75,x1].forEach(function(v){if(v>=x0&&v<=x1)s+='<text x="'+X(v)+'" y="'+(H-pb+13)+'" font-size="9" text-anchor="middle" fill="#5c6b78">'+v+'</text>'});
 ['random','uncertainty','committee'].forEach(function(k){s+='<polyline fill="none" stroke="'+COL[k]+'" stroke-width="2.2" points="'+c.map(function(n,i){return X(n).toFixed(1)+','+Y(R.mean[k][i]).toFixed(1)}).join(' ')+'"/>'});
 s+='<text x="'+((pl+W-pr)/2)+'" y="'+(H-3)+'" font-size="10" text-anchor="middle" fill="#5c6b78">labels bought</text><text transform="translate(9,'+((pt+H-pb)/2)+') rotate(-90)" font-size="10" text-anchor="middle" fill="#5c6b78">balanced accuracy (%)</text></svg>';
 $('chart').innerHTML=s;
 $('legend').innerHTML=['random','uncertainty','committee'].map(function(k){return '<span><i class="sol" style="border-color:'+COL[k]+'"></i>'+esc(sh(k))+'</span>'}).join('')}
function render(){var c=R.counts,ks=['random','uncertainty','committee'];
 $('cnote').textContent=(R.note?R.note+' ':'Average of '+R.reps+' random starts on held-out test data. ')+'Higher is better.';
 var pick=[20,50,c[c.length-1]].filter(function(v,i,a){return c.indexOf(v)>=0&&a.indexOf(v)===i});
 $('scores').innerHTML='<table><tr><th>Strategy</th>'+pick.map(function(n){return '<th class="n">'+n+'</th>'}).join('')+'</tr>'+ks.map(function(k){return '<tr><td>'+esc(cfg.strategies[k])+'</td>'+pick.map(function(n){return '<td class="n">'+pct(R.mean[k][c.indexOf(n)])+'</td>'}).join('')+'</tr>'}).join('')+'</table>';
 draw()}
function load(){var my=++rid;$('chart').innerHTML='<p class="muted">Simulating...</p>';
 fetch('/api/run?dataset='+S.set+'&seed='+S.seed).then(function(r){return r.json()}).then(function(r){if(my!==rid||r.detail)return;R=r;render()}).catch(function(){$('chart').innerHTML='<p class="err">Could not load. The free server may be waking up.</p>'})}
function bench(){fetch('/api/benchmark').then(function(r){return r.json()}).then(function(b){
 var d=b.by_dataset[S.set];
 var h='<p class="muted">Gain over random labelling in balanced accuracy, in percentage points, plus or minus one standard error. Average of '+b.repeats+' random draws. Setting: '+esc(cfg.datasets[S.set].label.toLowerCase())+'.</p><div class="tblw"><table><tr><th>Strategy</th>'+b.at.map(function(n){return '<th class="n">'+n+' labels</th>'}).join('')+'</tr>';
 h+='<tr><td>Random (level)</td>'+d.random.mean.map(function(v){return '<td class="n">'+pct(v)+'</td>'}).join('')+'</tr>';
 ['uncertainty','committee'].forEach(function(k){h+='<tr><td>'+esc(sh(k))+'</td>'+d[k].gain.map(function(g,i){var se=d[k].gain_se[i],bold=Math.abs(g)>2*se;var t=(g>=0?'+':'')+(g*100).toFixed(1)+' &plusmn; '+(se*100).toFixed(1);return '<td class="n">'+(bold?'<b>'+t+'</b>':t)+'</td>'}).join('')+'</tr>'});
 $('bench').innerHTML=h+'</table></div><p class="muted" style="margin-top:8px">Bold means the gain is more than two standard errors from zero. The rest could be chance.</p>'}).catch(function(){$('bench').innerHTML='<p class="err">Benchmark unavailable.</p>'})}
$('ns').onclick=function(){S.seed=S.seed%9999+1;$('sd').textContent=S.seed;if(!CUSTOM)load()};
$('ex').onclick=function(){var s=5,rows=['x1,x2,x3,label'];function rnd(){s=(s*1103515245+12345)%2147483648;return s/2147483648}
 for(var i=0;i<400;i++){var y=rnd()<0.5?1:0,a=(rnd()+rnd()+rnd()-1.5)*2+(y?0.7:-0.7),b=(rnd()+rnd()+rnd()-1.5)*2+(y?0.3:-0.3),c=(rnd()+rnd()+rnd()-1.5)*2;rows.push([a.toFixed(3),b.toFixed(3),c.toFixed(3),y].join(','))}
 $('up').value=rows.join('\n')};
$('go').onclick=function(){$('uo').innerHTML='<p class="muted">Running 24 labelling simulations...</p>';
 fetch('/api/upload',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text:$('up').value,seed:S.seed})}).then(function(r){return r.json().then(function(j){return {ok:r.ok,j:j}})}).then(function(o){
  if(!o.ok){$('uo').innerHTML='<p class="err">'+esc(typeof o.j.detail==='string'?o.j.detail:'Check the format: header, numeric columns, label of 0 or 1.')+'</p>';return}
  CUSTOM=true;R=o.j;chips();$('uo').innerHTML='<p class="muted">Done. Your data is shown in the chart and table above.</p>';render();$('chart').scrollIntoView({behavior:'smooth',block:'center'})}).catch(function(){$('uo').innerHTML='<p class="err">Could not reach the server.</p>'})};
fetch('/api/config').then(function(r){return r.json()}).then(function(c){cfg=c;chips();load();bench()}).catch(function(){$('chart').innerHTML='<p class="err">The free server is waking up. Reload in a minute.</p>'});
})();
