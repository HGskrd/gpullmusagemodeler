(() => {
  const box = document.querySelector('#planning-study');
  if (!box) return;
  const content = box.querySelector('#study-content');
  let result, epoch = 0;
  const jsonFields = ['quality','quotes','records','chain'];
  const status = text => { content.querySelector('#study-status').textContent = text; };
  let chart;
  const observer = new ResizeObserver(() => chart?.resize());
  function drawFrontier() {
    const node=content.querySelector('#study-frontier');
    if(!node) return;
    const plans=result.plans.filter(p=>p.cost!==null);
    if (!plans.length) {node.remove();return;}
    const css=getComputedStyle(box);
    const color=k=>css.getPropertyValue(k).trim();
    const points=rows=>rows.map(p=>({name:p.label,value:[p.cost,p.coverage*100]}));
    const groups=[
      ['Frontier','--acc2',plans.filter(p=>p.frontier).sort((a,b)=>a.cost-b.cost)],
      ['Eligible','--acc',plans.filter(p=>p.eligible&&!p.frontier)],
      ['Excluded','--fg2',plans.filter(p=>!p.eligible)]
    ];
    chart=echarts.init(node,null,{renderer:'svg'});
    chart.setOption({
      animation:false, textStyle:{color:color('--fg1')},
      grid:{left:55,right:24,top:45,bottom:45},
      tooltip:{renderMode:'richText',confine:true,formatter:p=>p.name+'\n$'+p.value[0].toFixed(2)+'/day · '+p.value[1].toFixed(1)+'% local'},
      legend:{textStyle:{color:color('--fg1')}},
      xAxis:{type:'value',scale:true,name:'Daily cost ($)',nameLocation:'middle',nameGap:25,splitLine:{show:false}},
      yAxis:{type:'value',min:0,max:100,axisLabel:{formatter:'{value}%'},splitLine:{lineStyle:{color:color('--b1')}}},
      series:groups.map(([name,key,rows],i)=>({name,type:i?'scatter':'line',color:color(key),symbol:'circle',symbolSize:10,data:points(rows)}))
    });
    observer.observe(node);
  }
  const clear = () => {
    epoch++;
    observer.disconnect();
    chart?.dispose();
    chart=null;
    result = null;
    const out = content.querySelector('#study-output');
    if (out) out.replaceChildren();
  };
  function save(value,name) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
    link.download = name+'.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
  }
  async function run(form,archive=null) {
    clear();
    const revision = epoch;
    status('Evaluating request sizes…');
    try {
      const settings = archive ? {...archive.options,archive:archive.scenario} : Object.fromEntries(new FormData(form));
      if (!archive) for (const k of jsonFields) {
        if (settings[k]) settings[k] = JSON.parse(settings[k]);
        else delete settings[k];
      }
      const res = await fetch(withTabUrl('/econ/study'),{
        method:'POST',headers:requestHeaders({'Content-Type':'application/json'}),body:JSON.stringify(settings)
      });
      const data = await res.json();
      if (revision !== epoch) return;
      if (!res.ok) throw Error(data.error || 'Analysis failed');
      result=data.result;
      content.querySelector('#study-output').innerHTML=data.html;
      drawFrontier();
      status(archive?'Recalculated archive. Run analysis uses the active calculator.':'Analysis complete. Estimates only.');
      if (archive) {
        const old = archive.current;
        const now = result.current;
        const changed = ['engine','catalog','pricing'].filter(k=>JSON.stringify(result.history[k])!==JSON.stringify(archive.history[k]));
        content.querySelector('#study-delta').textContent =
          'Saved '+archive.history.saved+' · Local coverage '+(old.coverage*100).toFixed(2)+'% → '+(now.coverage*100).toFixed(2)+'% · Daily cost '+(old.cost?.toFixed(2)??'unknown')+' → '+(now.cost?.toFixed(2)??'unknown')+' · Revision changes '+(changed.join(', ')||'none');
      }
    } catch (error) { if (epoch===revision) status(error.message); }
  }
  function stages() {
    const form=content.querySelector('form');
    const select=content.querySelector('#study-stage');
    const list=content.querySelector('#stage-list');
    const options=[...document.querySelector('#study-projects').content.querySelectorAll('option')].filter(o=>o.dataset.panel===form.elements.panel.value);
    let links;
    try { links=JSON.parse(form.elements.chain.value||'[]'); } catch { links=[]; }
    if(!Array.isArray(links)) links=[];
    list.replaceChildren();
    for(const [i,link] of links.entries()) {
      const row=document.createElement('li');
      const name=options.find(o=>Number(o.value)===link?.uid)?.textContent||'Unavailable stage';
      row.textContent=name+(i?' × '+(link?.ratio??1):'');
      list.append(row);
    }
    select.replaceChildren(...options.filter(o=>!links.some(l=>l?.uid===Number(o.value))).map(o=>o.cloneNode(true)));
    content.querySelector('#stage-add').disabled=!select.value;
  }
  box.addEventListener('toggle',async () => {
    if (!box.open || content.querySelector('form')) return;
    try {
      const res = await fetch(withTabUrl('/econ/study'),{headers:requestHeaders()});
      if(!res.ok) throw Error('Could not load planning settings.');
      content.innerHTML=await res.text();
      stages();
    } catch (error) {content.textContent=error.message;}
  });
  document.body.addEventListener('refreshChart',()=>{
    if (!content.querySelector('form')) return;
    clear();
    const select=content.querySelector('[name=panel]');
    select.options[1].disabled=!document.querySelector('#auto-strategy-B');
    if(select.selectedOptions[0]?.disabled) select.value='A';
    stages();
    status('Configuration changed. Run again.');
  });
  content.addEventListener('submit',e=>{e.preventDefault();run(e.target);});
  content.addEventListener('input',e=>{
    if(e.target.type!=='file') {clear();status('Run to update estimates.');}
  });
  content.addEventListener('click',e=>{
    if (['stage-add','stage-clear'].includes(e.target.id)) {
      const field=content.querySelector('[name=chain]');
      try {
        const links=e.target.id==='stage-clear'?[]:JSON.parse(field.value||'[]');
        if(e.target.id==='stage-add') links.push({uid:Number(content.querySelector('#study-stage').value),ratio:Number(content.querySelector('#study-ratio').value)});
        field.value=JSON.stringify(links);
        stages();clear();status('Run to update estimates.');
      } catch {status('Check the pipeline JSON or clear the stages.');}
      return;
    }
    if (!result) return;
    const {save:kind,plan}=e.target.dataset;
    if (kind==='study') save(result,'planning-study');
    if (kind==='probes') save(result.current.probes,'planner-probes');
    if (plan!==undefined) {
      const candidate=result.plans[Number(plan)];
      const scenario=structuredClone(result.scenario);
      scenario.panel_a.gpus=candidate.fleet;
      scenario.panel_a.models=candidate.allocation.map(({hardware,...am})=>am);
      scenario.panel_a.auto_mode=false;
      if (result.options.offline) scenario.panel_a.cloud_enabled=false;
      save(scenario,'candidate-'+plan);
    }
  });
  content.addEventListener('change',async e=>{
    if(['panel','chain'].includes(e.target.name)) stages();
    if(e.target.id==='study-records'&&e.target.files.length) {
      try {
        const data=JSON.parse(await e.target.files[0].text());
        const values=data.records||data;
        if(!Array.isArray(values)) throw Error('Expected an array of measurements.');
        e.target.form.elements.records.value=JSON.stringify(values);
        clear();status('Run to evaluate the measurements.');
      } catch (error) {status(error.message);}
      e.target.value='';
      return;
    }
    if (e.target.id!=='study-open'||!e.target.files.length) return;
    try {
      const past=JSON.parse(await e.target.files[0].text());
      if (!past.current || !past.options || !past.scenario?.panel_a || !past.history) throw Error('Select a saved study.');
      const form=e.target.form;
      for(const field of form.elements) {
        const k=field.name;
        if(!k || k==='panel') continue;
        if(field.type==='checkbox') field.checked=!!past.options[k];
        else field.value=jsonFields.includes(k)?JSON.stringify(past.options[k]):past.options[k];
      }
      stages();
      await run(form,past);
    } catch(error) {status(error.message);}
    finally {e.target.value='';}
  });
})();
