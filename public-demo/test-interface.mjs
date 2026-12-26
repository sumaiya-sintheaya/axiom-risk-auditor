// Logic test for the shipped inline JS, using a deliberately minimal DOM adapter.
// Not a real-browser smoke test; run a real Chromium/Firefox test separately.
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import assert from "node:assert/strict";
import {fileURLToPath} from "node:url";
import path from "node:path";
const root=path.dirname(fileURLToPath(import.meta.url));
const html=readFileSync(path.join(root,"index.html"),"utf8");
const data=JSON.parse(html.match(/<script id="scenario-data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const code=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].at(-1)[1];
const IDs=["capital","weight","horizon","confidence","model","reset","error","fill","alloc-a","alloc-b","selection","var-label","mean","var","es","prob","histogram","comparison","comparison-note","drawdown","maxdd","underwater","backtest","backtest-note"];
const nodes=Object.fromEntries(IDs.map(id=>[id,{
 id,value:"",textContent:"",innerHTML:"",style:{},attributes:{},listeners:{},
 setAttribute(k,v){this.attributes[k]=v},removeAttribute(k){delete this.attributes[k]},
 addEventListener(k,cb){this.listeners[k]=cb},
}]));
for(const [k,v] of Object.entries({capital:"10000",weight:"50",horizon:"21",confidence:"95",model:"Gaussian"}))nodes[k].value=v;
nodes["scenario-data"]={textContent:JSON.stringify(data)};
const document={getElementById(id){assert.ok(nodes[id],id);return nodes[id]}};
runInNewContext(code,{document,Intl,console});
function change(id,value){nodes[id].value=String(value);nodes[id].listeners[id==="capital"?"input":"change"]()}
const number=s=>Number(s.replace(/[^0-9.-]/g,""));
let count=0;
for(const [weight,sc] of Object.entries(data.scenarios)){
 change("weight",weight);
 for(const [days,h] of Object.entries(sc.horizons)){
  change("horizon",days);
  for(const [name,a] of Object.entries(h.models)){
   change("model",name);
   for(const [conf,m] of Object.entries(a.metrics)){
    change("confidence",conf);
    assert.ok(Math.abs(number(nodes.var.textContent)-m.value_at_risk)<=.011);
    assert.ok(Math.abs(number(nodes.es.textContent)-m.expected_shortfall)<=.011);
    assert.ok(Math.abs(number(nodes.prob.textContent)-m.probability_of_loss)<=.011);
    assert.equal((nodes.histogram.innerHTML.match(/<rect /g)||[]).length,40);
    assert.equal((nodes.comparison.innerHTML.match(/<tr /g)||[]).length,3);
    assert.equal((nodes.backtest.innerHTML.match(/<tr>/g)||[]).length,2);
    assert.ok(!nodes.histogram.innerHTML.includes("NaN"));
    assert.ok(!nodes.drawdown.innerHTML.includes("NaN"));
    count++;
   }
  }
 }
}
nodes.reset.listeners.click();
const initial=number(nodes.var.textContent);
change("capital",20000);
assert.ok(Math.abs(number(nodes.var.textContent)-initial*2)<.03);
change("capital",0);
assert.equal(nodes.capital.attributes["aria-invalid"],"true");
assert.ok(nodes.error.textContent.includes("Enter a value"));
nodes.reset.listeners.click();
assert.ok(!nodes.capital.attributes["aria-invalid"]);
assert.equal(nodes.capital.value,10000);
assert.ok(!/fetch\s*\(|XMLHttpRequest|WebSocket/i.test(code),"Unexpected network API");
assert.equal(count,90);
console.log("90 scenario combinations verified by executing the shipped JavaScript in Node with a DOM adapter.");
console.log("Capital scaling, selection, reset, invalid-input guard, and generated chart/table markup passed.");
console.log("No fetch/XHR/WebSocket APIs; actual browser rendering and accessibility are not tested here.");
