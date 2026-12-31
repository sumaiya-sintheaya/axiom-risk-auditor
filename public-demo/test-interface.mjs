// Logic test for the shipped inline JS, using a deliberately minimal DOM adapter.
// Not a real-browser smoke test; run a real Chromium/Firefox test separately.
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import assert from "node:assert/strict";
import {fileURLToPath} from "node:url";
import path from "node:path";
const root=path.dirname(fileURLToPath(import.meta.url));
const html=readFileSync(path.join(root,"index.html"),"utf8");
// The demo generator emits these exact script tags; extract their contents
// using literal delimiters rather than attempting to filter arbitrary HTML.
function extractScript(source,openingTag){
 const start=source.lastIndexOf(openingTag);
 assert.ok(start>=0,"Expected generated script block");
 const bodyStart=start+openingTag.length;
 const end=source.indexOf("</script>",bodyStart);
 assert.ok(end>=bodyStart,"Expected closing script tag");
 return source.slice(bodyStart,end);
}
const data=JSON.parse(extractScript(html,'<script id="scenario-data" type="application/json">'));
const code=extractScript(html,"<script>");
const template=readFileSync(path.join(root,"template.html"),"utf8");
assert.equal(code,extractScript(template,"<script>"),"Generated demo script must match the template");
const IDs=["capital","weight","horizon","confidence","model","reset","error","fill","alloc-a","alloc-b","selection","var-label","mean","var","es","prob","histogram","comparison","comparison-note","drawdown","maxdd","underwater","backtest","backtest-note"];
function makeNode(id){
 return {
  id,value:"",textContent:"",innerHTML:"",className:"",style:{},attributes:{},listeners:{},children:[],
  setAttribute(k,v){this.attributes[k]=v},removeAttribute(k){delete this.attributes[k]},
  addEventListener(k,cb){this.listeners[k]=cb},
  append(...children){this.children.push(...children)},
  replaceChildren(...children){this.children=children},
 };
}
const nodes=Object.fromEntries(IDs.map(id=>[id,makeNode(id)]));
Object.defineProperty(nodes.backtest,"innerHTML",{
 set(){throw new Error("Backtest rows must be rendered with DOM text nodes, not HTML")},
});
for(const [k,v] of Object.entries({capital:"10000",weight:"50",horizon:"21",confidence:"95",model:"Gaussian"}))nodes[k].value=v;
nodes["scenario-data"]={textContent:JSON.stringify(data)};
const document={
 getElementById(id){assert.ok(nodes[id],id);return nodes[id]},
 createElement(tag){assert.ok(["tr","td"].includes(tag),"Unexpected element type");return makeNode(tag)},
};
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
    const expected=sc.backtest.filter(r=>r.Confidence===Number(conf));
    assert.equal(nodes.backtest.children.length,2);
    for(const [i,row] of nodes.backtest.children.entries()){
     const r=expected[i];
     assert.equal(row.id,"tr");
     assert.deepEqual(row.children.map(cell=>cell.id),Array(6).fill("td"));
     assert.deepEqual(row.children.map(cell=>cell.textContent),[
      String(r.Model),String(r.Observations),String(r.Breaches),
      Number(r["Observed (%)"]).toFixed(2)+"%",r["P-value"].toFixed(4),String(r.Verdict),
     ]);
     assert.equal(row.children[5].className,r.Verdict==="REJECTED"?"reject":"keep");
    }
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
// A markup-like model label must remain literal text in a cell.
const textFixture=structuredClone(data);
const first=textFixture.scenarios["50"].backtest.find(row=>row.Confidence===95);
first.Model="<b>literal</b>&";
nodes["scenario-data"].textContent=JSON.stringify(textFixture);
runInNewContext(code,{document,Intl,console});
assert.equal(nodes.backtest.children[0].children[0].textContent,"<b>literal</b>&");
console.log("Markup-like backtest values remain literal DOM text.");
console.log("90 scenario combinations verified by executing the shipped JavaScript in Node with a DOM adapter.");
console.log("Capital scaling, selection, reset, invalid-input guard, and generated chart/table markup passed.");
console.log("No fetch/XHR/WebSocket APIs; actual browser rendering and accessibility are not tested here.");
