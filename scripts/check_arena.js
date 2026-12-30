// Lightweight JavaScript state-machine check against the actual local HTTP API.
// This models relevant DOM properties, not browser rendering or accessibility.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const url = process.argv[2] || 'http://127.0.0.1:8765';
const elements = new Map();
function element(id='') {
  return {id, value:'', textContent:'', disabled:false, style:{}, children:[],
    set innerHTML(value){this.children=[]; this.html=value;},
    get innerHTML(){return this.html;},
    append(c){this.children.push(c);}, setAttribute(){}};
}
function el(id){if(!elements.has(id))elements.set(id,element(id));return elements.get(id);}
el('budget').value='8'; el('agent').value='trained'; el('heat').value='visits';
let delayed=false, failNext=false, rejectLate=false;
const sandbox={document:{getElementById:el,createElement:()=>element()},AbortController,console,
  fetch: async (path,options)=>{
    const moves=JSON.parse(options.body).moves;
    if(failNext){failNext=false;throw Error('Injected network error');}
    if(rejectLate && moves.length===1){
      rejectLate=false; await new Promise(r=>setTimeout(r,500));
      throw Error('Injected stale network error');
    }
    if(moves.length===1&&!delayed){
      delayed=true;
      // Deliberately ignore cancellation here: old responses must still be ignored.
      const res=await fetch(url+path,{...options,signal:undefined});
      await new Promise(r=>setTimeout(r,500)); return res;
    }
    return fetch(url+path,options);
  }};
vm.createContext(sandbox);
const html=fs.readFileSync('selfplay/web/index.html','utf8');
vm.runInContext(html.split('<script>')[1].split('</script>')[0],sandbox);
const state=()=>vm.runInContext('({moves: moves.slice(), human, result, busy})',sandbox);
const pause=ms=>new Promise(r=>setTimeout(r,ms));
async function waitReady(){for(let i=0;i<200;i++){if(!state().busy&&state().result)return;await pause(25);}throw Error('Arena did not become ready: '+el('status').textContent);}
(async()=>{
  await waitReady(); assert.equal(el('status').textContent,'Your turn');
  el('board').children[0].onclick();assert.equal(state().busy,true);
  el('reset').onclick(); await waitReady(); await pause(700);
  assert.equal(state().moves.length,0); assert.equal(state().result.board.every(x=>x===0),true);
  console.log('PASS reset during outstanding request, late response ignored');
  failNext=true; el('board').children[0].onclick();
  for(let i=0;i<100&&state().busy;i++)await pause(10);
  assert.equal(state().result,null);assert.ok(el('board').children.every(c=>c.disabled));
  assert.equal(el('status').textContent,'Injected network error');
  assert.equal(el('reset').disabled,false);
  el('reset').onclick(); await waitReady(); assert.equal(state().moves.length,0);
  rejectLate=true; el('board').children[0].onclick();
  el('reset').onclick(); await waitReady(); await pause(700);
  assert.equal(el('status').textContent,'Your turn'); assert.equal(state().moves.length,0);
  console.log('PASS current error disables stale board; reset recovers, stale errors ignored');
  for(let turn=0;turn<25&&state().result.outcome===null;turn++){
    const cells=el('board').children;
    const chosen=cells.find(c=>!c.disabled);
    assert.ok(chosen);chosen.onclick();await waitReady();
  }
  assert.notEqual(state().result.outcome,null); assert.ok(el('board').children.every(c=>c.disabled));
  console.log('PASS real checkpoint game reached terminal state; moves disabled');
  el('reset').onclick(); await waitReady(); assert.equal(state().moves.length,0);
  el('swap').onclick(); await waitReady(); assert.equal(state().human,-1); assert.equal(state().moves.length,1);
  assert.ok(el('board').children[state().moves[0]].disabled);
  assert.equal(Object.values(state().result.visit_counts).reduce((a,b)=>a+b,0),8);
  console.log('PASS restart, side selection, occupied cell guard, root counts');
  el('agent').value='tactical';
  vm.runInContext('moves=[0,5,1,6,2]',sandbox);
  el('agent').onchange(); await waitReady();
  assert.equal(state().result.move,3);
  assert.equal(state().result.visit_counts,null);
  assert.equal(el('best').textContent,'Block · D1');
  el('reset').onclick(); await waitReady();
  assert.equal(Object.values(state().result.visit_counts).reduce((a,b)=>a+b,0),8);
  console.log('PASS tactical shortcut and normal search after reset');
})().catch(err=>{console.error(err);process.exitCode=1;});
