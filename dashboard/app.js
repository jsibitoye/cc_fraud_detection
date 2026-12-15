import { datasets } from './evidence.js';
import { compareTiers, roundPercent } from './capacity.js';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const nf = new Intl.NumberFormat('en-US');
const df = new Intl.NumberFormat('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const pf = new Intl.NumberFormat('en-US',{style:'percent',minimumFractionDigits:1,maximumFractionDigits:1});
const reports = 'https://github.com/jsibitoye/cc_fraud_detection/blob/main/reports';
const cohorts={
 ulb:{kind:'Historical anonymized payments',report:`${reports}/independent_ulb_2026_12_05/benchmark-result.json`,window:p=>`${p} hourly review windows from the later-time 2013 cohort.`,scope:'Equal fractions of eligible payments per hour, rounded down. Small historical cohort; descriptive comparisons only.',policies:[['catboost','Frozen CatBoost','var(--teal)'],['logistic','Logistic regression','var(--blue)'],['amount','Amount first','var(--neutral)']]},
 handbook:{kind:'Independent synthetic simulation',report:`${reports}/handbook_2026_12_05/benchmark-result.json`,window:p=>`${p} simulated days; end-of-day ranking.`,scope:'Identical daily review capacity per method. Uniform random is an analytical expectation, not an observed count. Scenario-specific limitations apply.',policies:[['forest-e','Random Forest + history','var(--violet)'],['xgboost-e','XGBoost + history','var(--amber)'],['catboost-e','CatBoost + history','var(--teal)'],['amount_first','Amount first','var(--neutral)'],['logistic-b','Logistic regression + amount/time','var(--blue)'],['logistic-e','Logistic regression + history','var(--blue)'],['random','Uniform random · expected','var(--neutral)']]}
};
let selected='ulb', metric='captures';
const budgets=Object.fromEntries(Object.entries(datasets).map(([k,v])=>[k,v.defaultBudget]));
const metrics={captures:{title:'Fraud labels found',format:(v,e)=>e?df.format(v):nf.format(v),note:'Each bar is scaled to all fraud labels in this evaluation cohort.'},recall:{title:'Recall at selected capacity',format:v=>pf.format(v),note:'Recall = fraud labels found ÷ all fraud labels in the evaluation cohort.'},precision:{title:'Precision at selected capacity',format:v=>pf.format(v),note:'Precision = fraud labels found ÷ allocated review slots.'}};
function hero(){const d=datasets.ulb,b=d.budgets[d.defaultBudget],f=b.matches.catboost;$('hero-captures').textContent=nf.format(f);$('hero-fraud').textContent=nf.format(d.fraud);$('hero-reviews').textContent=nf.format(b.reviews);$('hero-baseline').textContent=nf.format(b.matches.amount);$('hero-recall').textContent=pf.format(f/d.fraud);$('hero-ring').setAttribute('stroke-dasharray',`${100*f/d.fraud} 100`);$('hero-figure-title').textContent=`How much can ${nf.format(b.reviews)} reviews find?`;}
function renderBudgets(){const group=$('budget-group');group.replaceChildren();for(const [key,b] of Object.entries(datasets[selected].budgets)){const button=document.createElement('button');button.type='button';button.dataset.budget=key;button.setAttribute('aria-pressed',String(budgets[selected]===key));const label=document.createElement('span');label.textContent=b.label;const count=document.createElement('small');count.textContent=`${nf.format(b.reviews)} reviews`;button.append(label,count);button.addEventListener('click',()=>{budgets[selected]=key;all('[data-budget]').forEach(el=>el.setAttribute('aria-pressed',String(el===button)));renderResults();});group.append(button);}}
const picker = $('capacity-policy');
const chosen = new Map();
picker.addEventListener('change', () => {
  chosen.set(selected, picker.value);
  renderCapacity();
});

function renderCapacity() {
  const cohort = cohorts[selected];
  const dataset = datasets[selected];
  const selectedBudget = budgets[selected];
  if (picker.dataset.cohort !== selected) {
    picker.replaceChildren(...cohort.policies
      .filter(([key]) => key !== 'random')
      .map(([key, name]) => new Option(name, key)));
    picker.dataset.cohort = selected;
    picker.value = chosen.get(selected) ?? picker.options[0].value;
  }
  const method = picker.selectedOptions[0].text;
  const changes = compareTiers(selected, dataset, picker.value);
  const name = selected === 'ulb' ? 'ULB · Historical payments' : 'Handbook · Simulation';
  $('capacity-cohort').textContent = name;
  $('capacity-note').textContent = selected === 'ulb'
    ? 'Each step expands the same ranking within each hour. Counts cover all ' + dataset.periods + ' hours.'
    : (selectedBudget === '0_5_percent' ? 'Your percentage budget varies by day. ' : '') +
      'These steps compare fixed daily limits over ' + dataset.periods + ' simulated days. The variable 0.50% limit and the random expectation are excluded.';
  const announcements = [name, method];
  const list = $('capacity-steps');
  list.replaceChildren();
  for (const {start, end, extra, gain, other, yield: rate} of changes) {
    const from = dataset.budgets[start], to = dataset.budgets[end];
    const item = document.createElement('li');
    const heading = document.createElement('h4');
    heading.textContent = from.label + ' → ' + to.label;
    const range = document.createElement('p');
    range.textContent = nf.format(from.reviews) + ' → ' + nf.format(to.reviews) + ' total reviews';
    const details = document.createElement('dl');
    for (const [label, count] of [
      ['Extra reviews', nf.format(extra)], ['Extra fraud labels', nf.format(gain)],
      ['Other reviews added', nf.format(other)], ['Yield', pf.format(rate)],
    ]) {
      const term = document.createElement('dt'), value = document.createElement('dd');
      term.textContent = label;
      value.textContent = count;
      details.append(term, value);
    }
    item.append(heading, range, details);
    list.append(item);
    announcements.push(heading.textContent + ', ' + extra + ' extra reviews, ' + gain + ' extra fraud labels');
  }
  $('capacity').hidden = false;
  $('capacity-update').textContent = announcements.join('. ');
}
function renderResults(){renderCapacity();const d=datasets[selected],b=d.budgets[budgets[selected]],c=cohorts[selected],m=metrics[metric];const policies=c.policies.map(([key,name,color])=>({key,name,color,expected:key==='random',captures:b.matches[key],recall:b.matches[key]/d.fraud,precision:b.matches[key]/b.reviews}));$('cohort-kind').textContent=c.kind;$('cohort-window').textContent=c.window(d.periods);$('cohort-scope').textContent=c.scope;$('benchmark-source').href=c.report;$('transaction-count').textContent=nf.format(d.transactions);$('fraud-count').textContent=nf.format(d.fraud);$('review-count').textContent=nf.format(b.reviews);$('chart-title').textContent=m.title;$('metric-note').textContent=m.note+(selected==='handbook'?' Random ranking is an analytical expectation.':'');$('axis-end').textContent=metric==='captures'?nf.format(d.fraud):'100%';const scale=metric==='captures'?d.fraud:1;const chart=$('results-chart'),table=$('results-table');chart.replaceChildren();table.replaceChildren();for(const p of policies){const li=document.createElement('li');const name=document.createElement('span');name.className='policy-name';name.textContent=p.name;const value=document.createElement('strong');value.textContent=m.format(p[metric],p.expected);const track=document.createElement('span');track.className='bar-track';track.setAttribute('aria-hidden','true');const bar=document.createElement('i');bar.className='initial';bar.style.width=`${p[metric]/scale*100}%`;bar.style.setProperty('--series',p.color);track.append(bar);li.append(name,value,track);chart.append(li);const row=table.insertRow();const th=document.createElement('th');th.scope='row';th.textContent=p.name;row.append(th);for(const v of [nf.format(b.reviews),metrics.captures.format(p.captures,p.expected),pf.format(p.recall),pf.format(p.precision)])row.insertCell().textContent=v;}
 const ranked=policies.filter(p=>!p.expected).sort((a,b)=>b.captures-a.captures);const high=ranked[0].captures,leaders=ranked.filter(p=>p.captures===high);const base=policies.find(p=>p.key==='amount'||p.key==='amount_first');const delta=high-base.captures;const names=leaders.map(p=>p.name).join(' and ');let insight=`At ${nf.format(b.reviews)} reviews, ${names} ${leaders.length>1?'tie for the highest observed count:':'has the highest observed count:'} ${nf.format(high)} of ${nf.format(d.fraud)} fraud labels.`;if(delta>0)insight+=` That's ${nf.format(delta)} more than amount-first ranking.`;if(selected==='ulb')insight+=' This short historical cohort does not establish general superiority.';else insight+=' Synthetic performance varies by fraud scenario.';$('insight-copy').textContent=insight;$('results-update').textContent=`${c.kind}. ${nf.format(b.reviews)} reviews per policy. ${m.title}. ${policies.map(p=>`${p.name}: ${m.format(p[metric],p.expected)}`).join('; ')}.`;}
all('[data-dataset]').forEach(btn=>btn.addEventListener('click',()=>{selected=btn.dataset.dataset;all('[data-dataset]').forEach(el=>el.setAttribute('aria-pressed',String(el===btn)));renderBudgets();renderResults();}));all('[data-metric]').forEach(btn=>btn.addEventListener('click',()=>{metric=btn.dataset.metric;all('[data-metric]').forEach(el=>el.setAttribute('aria-pressed',String(el===btn)));renderResults();}));
const form=$('calculator-form'),fields=['population','prevalence','slots','recall'];
function scenario(){let valid=true;for(const id of fields){const el=$(id);const ok=el.validity.valid&&Number.isFinite(el.valueAsNumber);el.setAttribute('aria-invalid',String(!ok));valid&&=ok;}$('calculator-error').hidden=valid;const ids=['estimated-recall','estimated-found','estimated-missed','estimated-fraud','estimated-used','estimated-false-alerts','estimated-precision'];if(!valid){ids.forEach(id=>$(id).textContent='—');$('scenario-ring').classList.add('empty');$('scenario-ring').setAttribute('aria-label','Enter valid scenario inputs');$('unused-note').textContent='';$('scenario-announce').textContent='Scenario inputs are invalid.';return;}const n=$('population').valueAsNumber,prevalence=$('prevalence').valueAsNumber,slots=$('slots').valueAsNumber,recall=$('recall').valueAsNumber;const fraud=roundPercent(n,prevalence),available=Math.min(n,slots),found=Math.min(available,roundPercent(fraud,recall)),missed=fraud-found,falseAlerts=Math.min(available-found,n-fraud),used=found+falseAlerts;const share=fraud?found/fraud:0;const values=[fraud?pf.format(share):'N/A',nf.format(found),nf.format(missed),nf.format(fraud),nf.format(used),nf.format(falseAlerts),used?pf.format(found/used):'N/A'];ids.forEach((id,i)=>$(id).textContent=values[i]);$('scenario-ring').style.setProperty('--share',`${share*360}deg`);$('scenario-ring').classList.toggle('empty',!fraud);$('scenario-ring').setAttribute('aria-label',`${found} estimated fraud labels found; ${missed} missed, out of ${fraud}.`);$('unused-note').textContent=slots>used?`${nf.format(slots-used)} requested slots remain unused. Results are capped by available fraud and legitimate transactions.`:'All requested review slots are used in this hypothetical scenario.';$('scenario-announce').textContent=`Estimated ${nf.format(found)} found, ${nf.format(missed)} missed, ${nf.format(falseAlerts)} false alerts, ${nf.format(used)} reviews used.`;}
for(const id of ['prevalence','recall']){const input=$(id),range=$(`${id}-range`);range.addEventListener('input',()=>{input.value=range.value;scenario();});input.addEventListener('input',()=>{if(input.validity.valid)range.value=input.value;});}form.addEventListener('input',e=>{if(e.target.type!=='range')scenario();});form.addEventListener('reset',()=>requestAnimationFrame(()=>{for(const id of ['prevalence','recall'])$(`${id}-range`).value=$(id).value;scenario();}));form.addEventListener('submit',e=>e.preventDefault());
const scheme=matchMedia('(prefers-color-scheme: light)');let preference;try{preference=localStorage.getItem('fraud-lab-color-theme');}catch{}function applyTheme(){const theme=['dark','light'].includes(preference)?preference:scheme.matches?'light':'dark';document.documentElement.dataset.theme=theme;$('theme-switch').setAttribute('aria-label',`Switch to ${theme==='dark'?'light':'dark'} theme`);$('theme-icon').setAttribute('href',theme==='dark'?'#i-sun':'#i-moon');document.querySelector('meta[name="theme-color"]').content=getComputedStyle(document.documentElement).getPropertyValue('--page').trim();}$('theme-switch').addEventListener('click',()=>{preference=document.documentElement.dataset.theme==='light'?'dark':'light';try{localStorage.setItem('fraud-lab-color-theme',preference);}catch{}applyTheme();});scheme.addEventListener('change',applyTheme);
const menu=$('menu-switch'),nav=$('nav');function toggleMenu(open){nav.dataset.open=String(open);menu.setAttribute('aria-expanded',String(open));menu.setAttribute('aria-label',open?'Close navigation':'Open navigation');}menu.addEventListener('click',()=>toggleMenu(menu.getAttribute('aria-expanded')!=='true'));nav.addEventListener('click',e=>{const link=e.target.closest('a');if(link&&menu.getAttribute('aria-expanded')==='true'){toggleMenu(false);const target=document.querySelector(link.getAttribute('href'));if(target){target.tabIndex=-1;target.focus({preventScroll:true});}}});document.addEventListener('keydown',e=>{if(e.key==='Escape'&&menu.getAttribute('aria-expanded')==='true'){toggleMenu(false);menu.focus();}});
const links=all('nav a');const sections=links.map(a=>document.querySelector(a.getAttribute('href')));function markSection(){let active=null;for(const section of sections){if(section.getBoundingClientRect().top<=160)active=section.id;}for(const link of links){if(link.getAttribute('href')===`#${active}`)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');}}window.addEventListener('scroll',markSection,{passive:true});window.addEventListener('resize',markSection);hero();renderBudgets();renderResults();scenario();applyTheme();markSection();
