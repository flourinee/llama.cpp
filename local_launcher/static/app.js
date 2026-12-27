"use strict";
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const number = value => value == null ? "--" : Number(value).toLocaleString("zh-CN");
function formatTokens(value) {
    if (value == null || !Number.isFinite(Number(value))) return "--";
    const units = ["", "K", "M", "B", "T", "P"];
    let amount = Number(value), unit = 0;
    while (Math.abs(amount) >= 1000 && unit < units.length - 1) { amount /= 1000; unit++; }
    if (Math.abs(Number(amount.toFixed(2))) >= 1000 && unit < units.length - 1) { amount /= 1000; unit++; }
    return amount.toLocaleString("zh-CN", {maximumFractionDigits:2}) + units[unit];
}
function tokenCount(value) {
    return '<span class="token-count" title="'+esc(number(value)+' token')+'">'+esc(formatTokens(value))+'</span>';
}
function putTokens(id, value, prefix = "") {
    $(id).textContent = prefix + formatTokens(value);
    $(id).title = prefix + number(value) + " token";
}
function liveTokenRates(samples, endIndex = samples.length - 1) {
    const end = samples[endIndex];
    if (!end) return null;
    const cutoff = end.timestamp - 8, slots = {};
    let duration = 0, generated = 0, prompted = 0, matched = 0;
    const decoded = slot => {
        const next = Array.isArray(slot.next_token) ? slot.next_token[0] : slot.next_token;
        return next?.n_decoded;
    };
    for (let i = endIndex; i > 0; i--) {
        const a = samples[i-1], b = samples[i], dt = b.timestamp-a.timestamp;
        if (b.timestamp <= cutoff) break;
        if (a.process_start !== b.process_start) break;
        if (dt <= 0 || dt > 10) continue;
        const overlap = b.timestamp-Math.max(a.timestamp,cutoff), weight = overlap/dt;
        duration += overlap;
        for (const current of b.slots || []) {
            const previous = (a.slots || []).find(slot=>slot.id===current.id);
            if (!previous?.is_processing || previous.id_task == null || previous.id_task!==current.id_task) continue;
            const before = decoded(previous), after = decoded(current);
            if (!Number.isFinite(before) || !Number.isFinite(after) || after < before) continue;
            const delta = (after-before)*weight;
            generated += delta; matched++;
            slots[current.id] = (slots[current.id] || 0)+delta;
            const oldPrompt = previous.n_prompt_tokens_processed, newPrompt = current.n_prompt_tokens_processed;
            if (Number.isFinite(oldPrompt) && Number.isFinite(newPrompt) && newPrompt>=oldPrompt) prompted += (newPrompt-oldPrompt)*weight;
        }
    }
    if (!matched || duration<=0) return null;
    return {generated:generated/duration,prompted:prompted/duration,duration,slots:Object.fromEntries(Object.entries(slots).map(([id,n])=>[id,n/duration]))};
}
const token = document.querySelector('meta[name="launcher-token"]').content;
const labels = {stopping:"\u6b63\u5728\u5173\u95ed",disabled:"\u672a\u7ed1\u5b9a",stopped:"\u672a\u542f\u52a8",loading:"\u52a0\u8f7d\u4e2d",connecting:"\u8fde\u63a5\u4e2d",ready:"\u8fd0\u884c\u4e2d",unavailable:"\u6682\u4e0d\u53ef\u7528",exited:"\u8fdb\u7a0b\u5df2\u9000\u51fa",complete:"\u5df2\u8ba1\u91cf",incomplete:"\u7f3a\u5c11\u7528\u91cf",interrupted:"\u5df2\u4e2d\u65ad",failed:"\u5931\u8d25",pending:"\u8fdb\u884c\u4e2d",unmetered:"\u8f85\u52a9\u8bf7\u6c42"};
let config, currentId, apiUrl, currentView = "overview", options = [], status = {}, history = [], keys = [], dirty = false, busy = false, playController, toastTimer, lastDeployment, persistedIds = new Set(), workerStates = [];
let totalsEndpoint = "/admin/totals";
let quitting = false, pollTimer;
labels.unloaded="模型已卸载";
async function request(path, body, method) {
    const response = await fetch(path, {method:method || (body === undefined ? "GET" : "POST"), headers:{"X-Launcher-Token":token,"Content-Type":"application/json"}, body:body === undefined ? undefined : JSON.stringify(body)});
    const data = await response.json();
    if (!response.ok) {
        const error = new Error(typeof data.error === "string" ? data.error : data.error?.message || response.statusText);
        error.status = response.status;
        throw error;
    }
    return data;
}
function toast(message, error = false) {
    $("alert").textContent = message; $("alert").className = error ? "error" : ""; $("alert").hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => $("alert").hidden = true, error ? 15000 : 4500);
}
function action(id, handler) {
    $(id).addEventListener("click", async event => {
        const button = event.currentTarget;
        button.disabled = true;
        try { await handler(); } catch (error) { toast(error.message, true); }
        finally { button.disabled = false; }
    });
}
function show(view) {
    currentView = view;
    document.querySelectorAll(".view").forEach(el => el.classList.toggle("active", el.id === view));
    document.querySelectorAll(".nav").forEach(el => el.classList.toggle("active", el.dataset.view === view));
    $("breadcrumb").textContent = document.querySelector('.nav[data-view="'+view+'"]').textContent.trim().slice(2).trim();
    if (view === "usage") refreshReport().catch(e => toast(e.message, true));
    if (view === "logs") renderLogs();
    window.scrollTo({top:0});
}
document.querySelectorAll("[data-view]").forEach(el => el.addEventListener("click", () => show(el.dataset.view)));
document.querySelectorAll("[data-go]").forEach(el => el.addEventListener("click", () => show(el.dataset.go)));
function edited() { dirty = true; $("dirty-notice").hidden = false; }
function profile() { return config.profiles.find(p => p.id === currentId); }
function argv() {
    const value = JSON.parse($("argv").value.trim() || "[]");
    if (!Array.isArray(value) || value.some(x => typeof x !== "string")) throw new Error("\u542f\u52a8\u53c2\u6570\u5fc5\u987b\u662f\u5b57\u7b26\u4e32\u6570\u7ec4\u3002");
    return value;
}
function validateEnvironment(value) {
    if (!value || typeof value !== "object" || Array.isArray(value) || Object.entries(value).some(([key,item]) => !key || /[=\0]/.test(key) || typeof item !== "string" || item.includes("\0"))) throw new Error("\u73af\u5883\u53d8\u91cf\u5fc5\u987b\u662f\u540d\u79f0\u5230\u5b57\u7b26\u4e32\u7684 JSON \u5bf9\u8c61\uff0c\u4f8b\u5982 {\"GGML_CUDA_FA_Q8_MMA\":\"0\"}\u3002");
    return value;
}
function environment() { return validateEnvironment(JSON.parse($("profile-env").value.trim() || "{}")); }
function isStrata() { return $("profile-backend").value === "strata"; }
function strataSettings() {
    const value=JSON.parse($("strata-settings").value.trim() || "{}");
    if (!value || typeof value!=="object" || Array.isArray(value)) throw new Error("Strata 配置必须是 JSON 对象。");
    if (["exe","args","cwd","env","log"].some(k=>Object.hasOwn(value,k))) throw new Error("exe、args、cwd、env 请使用对应编辑区；日志由启动器保存。");
    return value;
}
function renderBackend() {
    const strata=isStrata();
    $("strata-panel").hidden=!strata;
    $("t10-panel").hidden=strata;
    $("codex-limits").hidden=!strata || profile()?.codex?.responses_mode === "native";
    $("strata-shared-panel").hidden=!strata;
    $("quick-gpu").disabled=strata;
    $("quick-device").parentElement.hidden=strata;
    $("quick-port").parentElement.hidden=strata;
    $("quick-gpu").placeholder=strata?"使用 Strata 配置中的 gpu 列表":"all / 0";
    $("opencode-workers").disabled=strata;
    $("opencode-apply").disabled=currentId!==config.default_profile && Object.values(config.agents || {}).includes(currentId);
    if (strata) $("opencode-workers").value="0";
    const playStrata=status.active?status.active.backend==="strata":strata;
    for (const o of $("play-endpoint").options) o.disabled=playStrata && !["/v1/chat/completions","/v1/messages",...(codexState?["/v1/responses"]:[])].includes(o.value);
    if ($("play-endpoint").selectedOptions[0]?.disabled) $("play-endpoint").value="/v1/chat/completions";
}
function parseLaunchConfig(text) {
    const value = JSON.parse(text.replace(/^\uFEFF/, ""));
    if (Array.isArray(value)) {
        if (value.some(item => typeof item !== "string" || item.includes("\0"))) throw new Error("argv \u5fc5\u987b\u662f\u5b57\u7b26\u4e32\u6570\u7ec4\u3002");
        return {argv:value};
    }
    if (!value || typeof value !== "object") throw new Error("\u8bf7\u9009\u62e9\u53c2\u6570\u6570\u7ec4\u6216\u5305\u542b argv/env\u3001server_args/kernel_environment \u7684 JSON \u5bf9\u8c61\u3002");
    if (Object.hasOwn(value,"exe") && Object.hasOwn(value,"tokenizer")) {
        if (typeof value.exe!=="string" || !Array.isArray(value.args) || value.args.some(x=>typeof x!=="string" || x.includes("\0"))) throw new Error("Strata 配置需要 exe、tokenizer 和字符串数组 args。");
        const {exe,args,cwd,env,log,...strata}=value;
        validateEnvironment(env || {});
        return {backend:"strata",name:value.model_name || "Strata",binary:exe,cwd:cwd || "",argv:args,env:env || {},strata,strata_python:"",strata_shared_shard:{},request_timeout:3600,upstream_url:"",upstream_key:value.api_key || "",monitor_model:value.model_name || "strata"};
    }
    const result = {};
    for (const [key,alias] of [["argv","server_args"],["env","kernel_environment"]]) {
        if (Object.hasOwn(value,key) && Object.hasOwn(value,alias)) throw new Error("\u8bf7\u53ea\u4fdd\u7559 "+key+" \u6216 "+alias+" \u4e2d\u7684\u4e00\u79cd\u5199\u6cd5\u3002");
        const selected = Object.hasOwn(value,key) ? key : alias;
        if (Object.hasOwn(value,selected)) result[key] = value[selected];
    }
    if (!Object.hasOwn(result,"argv") && !Object.hasOwn(result,"env")) throw new Error("\u914d\u7f6e\u4e2d\u6ca1\u6709 argv/env \u6216 server_args/kernel_environment\u3002");
    if (Object.hasOwn(result,"argv") && (!Array.isArray(result.argv) || result.argv.some(item => typeof item !== "string" || item.includes("\0")))) throw new Error("argv \u5fc5\u987b\u662f\u5b57\u7b26\u4e32\u6570\u7ec4\u3002");
    if (Object.hasOwn(result,"env")) validateEnvironment(result.env);
    if (Object.hasOwn(value,"opencode")) result.opencode = validateOpenCodeSettings(value.opencode);
    if (Object.hasOwn(value,"backend")) {
        if (!["llama.cpp","strata"].includes(value.backend)) throw new Error("未知引擎类型。");
        result.backend=value.backend;
    }
    if (Object.hasOwn(value,"strata")) {
        if (!value.strata || typeof value.strata!=="object" || Array.isArray(value.strata)) throw new Error("Strata 配置必须是对象。");
        result.strata=value.strata;
    }
    if (Object.hasOwn(value,"strata_python")) {
        if (typeof value.strata_python!=="string") throw new Error("Strata Python 必须是路径字符串。");
        result.strata_python=value.strata_python;
    }
    if (Object.hasOwn(value,"strata_shared_shard")) result.strata_shared_shard=validateSharedShard(value.strata_shared_shard);
    else if (Object.hasOwn(result,"argv")) result.strata_shared_shard={};
    if (Object.hasOwn(value,"request_timeout")) {
        if (!Number.isInteger(value.request_timeout) || value.request_timeout<1 || value.request_timeout>86400) throw new Error("请求超时范围为 1-86400 秒。");
        result.request_timeout=value.request_timeout;
    }
    for (const key of ["name","binary","cwd","upstream_url","upstream_key","monitor_model"]) {
        if (!Object.hasOwn(value,key)) continue;
        if (typeof value[key] !== "string" || value[key].includes("\0")) throw new Error(key+" \u5fc5\u987b\u662f\u5b57\u7b26\u4e32\u3002");
        result[key] = value[key];
    }
    if (Object.hasOwn(result,"name") && !result.name.trim()) throw new Error("\u914d\u7f6e\u540d\u79f0\u4e0d\u80fd\u4e3a\u7a7a\u3002");
    return result;
}
function importLaunchConfig(text) {
    const parsed = parseLaunchConfig(text);
    if (Object.hasOwn(parsed,"argv")) $("argv").value = JSON.stringify(parsed.argv,null,2);
    if (Object.hasOwn(parsed,"env")) $("profile-env").value = JSON.stringify(parsed.env,null,2);
    for (const [key,id] of [["name","profile-name"],["binary","profile-binary"],["cwd","profile-cwd"],["upstream_url","profile-url"],["upstream_key","profile-key"],["monitor_model","profile-monitor"]]) {
        if (Object.hasOwn(parsed,key)) $(id).value = parsed[key];
    }
    if (parsed.backend) $("profile-backend").value=parsed.backend;
    if (parsed.strata) $("strata-settings").value=JSON.stringify(parsed.strata,null,2);
    if (Object.hasOwn(parsed,"strata_python")) $("strata-python").value=parsed.strata_python;
    if (Object.hasOwn(parsed,"strata_shared_shard") || Object.hasOwn(parsed,"argv")) fillSharedShard(parsed.strata_shared_shard);
    if (parsed.request_timeout) $("profile-timeout").value=parsed.request_timeout;
    if (parsed.opencode) fillOpenCodeSettings(parsed.opencode);
    renderBackend();
    edited(); preview(); renderParameters();
    toast("\u914d\u7f6e\u5df2\u89e3\u6790\uff0c\u73af\u5883\u53d8\u91cf\u4e0e argv \u5df2\u5206\u522b\u586b\u5165\u3002\u68c0\u67e5\u540e\u4fdd\u5b58\u914d\u7f6e\u3002");
}
function collect() {
    const p = {...profile(),name:$("profile-name").value.trim(),binary:$("profile-binary").value.trim(),cwd:$("profile-cwd").value.trim(),upstream_url:$("profile-url").value.trim(),upstream_key:$("profile-key").value,monitor_model:$("profile-monitor").value.trim(),api_models:$("profile-models").value.split(",").map(x=>x.trim()).filter(Boolean),upstream_model:$("profile-upstream-model").value.trim(),argv:argv(),env:environment(),opencode:readOpenCodeSettings()};
    p.backend=$("profile-backend").value;
    if (isStrata()) {
        p.strata=strataSettings(); p.strata_python=$("strata-python").value.trim();
        if (p.codex?.responses_mode !== "native") p.codex=readCodexLimits(p);
        const path=$("strata-shared-path").value.trim(), sha256=$("strata-shared-hash").value.trim().toLowerCase();
        p.strata_shared_shard=validateSharedShard(path || sha256 ? {path,sha256} : {});
        p.request_timeout=Number($("profile-timeout").value || 3600);
        p.opencode.workers=0;
    }
    return p;
}
function updateDraft() {
    const p = collect();
    config.profiles[config.profiles.findIndex(x => x.id === currentId)] = p;
    config.selected = currentId;
    const updated=new Set();
    $("worker-roles").querySelectorAll("[data-worker-context][data-edited]").forEach(input=>{
        const role=input.closest("[data-role-row]").dataset.roleRow, id=config.agents[role];
        if (!updated.has(id)) {setWorkerContext(role,input.value);updated.add(id);}
    });
    return p;
}
function flagValue(args, names) {
    let result = "";
    args.forEach((arg,i) => {
        const [flag,...inline] = arg.split("=");
        if (names.includes(flag)) result = inline.length ? inline.join("=") : args[i+1] || "";
    });
    return result;
}
function preview() {
    try {
        const args=argv();
        $("command-preview").textContent = [$("profile-binary").value,...args].map(x => JSON.stringify(x)).join(" ");
        $("environment-preview").textContent = JSON.stringify(environment(),null,2);
        $("quick-model").value=flagValue(args,isStrata()?["--native"]:["--model","-m"]);
        $("quick-ctx").value=flagValue(args,isStrata()?["--max-context"]:["--ctx-size","-c"]);
        $("quick-gpu").value=flagValue(args,["--gpu-layers","--n-gpu-layers","-ngl"]);
        $("quick-device").value=flagValue(args,["--device","-dev"]);
        $("quick-port").value=flagValue(args,["--port"]);
        if (isStrata()) {
            $("command-preview").textContent="Strata Python 服务将使用独立配置副本启动。引擎参数：\n"+$("command-preview").textContent;
            if ($("strata-shared-path").value.trim()) $("command-preview").textContent+="\n共享 002："+$("strata-shared-path").value.trim()+"（校验后使用当前模型的配套分片名称）";
        }
        previewOpenCode();
    }
    catch { $("command-preview").textContent = "\u8bf7\u4fee\u6b63 argv \u548c\u73af\u5883\u53d8\u91cf JSON \u540e\u9884\u89c8\u3002"; $("environment-preview").textContent = "--"; }
}
function renderProfiles() {
    $("profile-select").innerHTML = config.profiles.map(p => '<option value="'+esc(p.id)+'">'+esc(p.name)+'</option>').join("");
    $("profile-select").value = currentId;
    $("inspect-profile").innerHTML = $("profile-select").innerHTML;
    $("inspect-profile").value = currentId;
    $("role-main").innerHTML=$("profile-select").innerHTML;
    $("role-main").value=config.default_profile;
    renderRoles();
    $("strata-shared-select").innerHTML='<option value="">从其他配置选择已登记的共享文件</option>'+config.profiles.filter(p=>p.backend==="strata" && p.strata_shared_shard?.path).map(p=>'<option value="'+esc(p.id)+'">'+esc(p.name)+'</option>').join("");
}
function validateSharedShard(value) {
    if (!value || typeof value!=="object" || Array.isArray(value)) throw new Error("共享分片配置必须是对象。");
    if (!Object.keys(value).length) return {};
    if (typeof value.path!=="string" || !value.path.trim() || value.path.includes("\0")) throw new Error("请填写共享 002 文件的本地路径。");
    if (typeof value.sha256!=="string" || !/^[0-9a-fA-F]{64}$/.test(value.sha256)) throw new Error("请填写目标模型 002 文件的 SHA-256（64 位十六进制）。");
    return {path:value.path.trim(),sha256:value.sha256.toLowerCase()};
}
function fillSharedShard(shared) {
    $("strata-shared-path").value=shared?.path || "";
    $("strata-shared-hash").value=shared?.sha256 || "";
    $("strata-shared-result").textContent="";
}
function fillProfile() {
    $("t10-slots").value="4";
    $("t10-context").value="4096";
    for (const field of ["kv","spec","draft","mmproj"]) $("t10-"+field).value="";
    showT10Budget();
    const p = profile();
    $("profile-backend").value=p.backend || "llama.cpp";
    $("strata-python").value=p.strata_python || "";
    fillSharedShard(p.strata_shared_shard);
    $("strata-settings").value=JSON.stringify(p.strata || {},null,2);
    $("profile-timeout").value=p.request_timeout || 3600;
    $("profile-name").value=p.name; $("profile-binary").value=p.binary; $("profile-cwd").value=p.cwd || "";
    $("profile-url").value=p.upstream_url || ""; $("profile-key").value=p.upstream_key || ""; $("profile-monitor").value=p.monitor_model || "";
    $("profile-models").value=(p.api_models || []).join(", ");
    $("profile-upstream-model").value=p.upstream_model || "";
    $("argv").value=JSON.stringify(p.argv,null,2); $("profile-env").value=JSON.stringify(p.env || {},null,2);
    $("quick-model").value=flagValue(p.argv,["--model","-m"]);
    $("quick-ctx").value=flagValue(p.argv,["--ctx-size","-c"]);
    $("quick-gpu").value=flagValue(p.argv,["--gpu-layers","--n-gpu-layers","-ngl"]);
    options=[]; renderParameters();
    $("help-status").textContent="\u4ece\u9009\u5b9a\u53ef\u6267\u884c\u6587\u4ef6\u8bfb\u53d6\u5b9e\u9645\u652f\u6301\u7684\u5168\u90e8\u53c2\u6570\u548c\u8bf4\u660e\u3002";
    $("param-group").innerHTML='<option value="">\u6240\u6709\u7c7b\u522b</option>';
    fillOpenCodeSettings({...defaultOpenCodeSettings(p),...(p.opencode || {})});
    fillCodexLimits(p);
    renderBackend(); preview(); renderProfiles();
}
async function save() {
    updateDraft(); const result=await request("/admin/config",config); persistedIds=new Set(config.profiles.map(p=>p.id));
    dirty=false; $("dirty-notice").hidden=true; renderProfiles();
    if (result.opencode) {
        renderOpenCodeStatus(result.opencode);
        if (result.opencode.error) throw new Error("\u542f\u52a8\u914d\u7f6e\u5df2\u4fdd\u5b58\uff0c\u4f46 OpenCode \u540c\u6b65\u5931\u8d25\uff1a"+result.opencode.error);
    }
}
function replaceFlag(args, aliases, flag, values, append = false, count = 1) {
    if (!append) {
        const next=[];
        for (let i=0;i<args.length;i++) {
            const name=args[i].split("=")[0];
            if (aliases.includes(name)) {
                i+=Math.max(0,count-(args[i].includes("=")?1:0));
            } else next.push(args[i]);
        }
        args=next;
    }
    if (flag) args.push(flag,...values);
    return args;
}
function parameterArity(option) {
    return option.hint ? option.hint.replace(/<[^>]*>/g,s=>s.replace(/\s+/g,"_")).trim().split(/\s+/).length : 0;
}
function environmentOptions() {
    const seen = new Set(), result = [];
    for (const option of options) {
        const names = option.env || [...option.description.matchAll(/\(env:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)/g)].map(match => match[1]);
        for (const name of names) if (!seen.has(name)) { seen.add(name); result.push({name,option}); }
    }
    return result;
}
function renderParameters() {
    const search=$("param-search").value.toLowerCase(), group=$("param-group").value;
    if ($("param-kind").value === "env") {
        let env = {};
        try { env = environment(); } catch {}
        const filtered = environmentOptions().filter(({name,option}) => (!group || option.group === group) && (name+" "+option.aliases.join(" ")+" "+option.description).toLowerCase().includes(search));
        $("parameter-list").innerHTML = filtered.map(({name,option}) => '<div class="parameter"><div><strong>'+esc(name)+'</strong><div class="param-hint">\u5bf9\u5e94 '+esc(option.aliases.join(", "))+'</div><p>'+esc(option.description)+'</p><small>'+esc(option.group)+'</small></div><div class="param-control"><input data-env-value="'+esc(name)+'" aria-label="'+esc(name)+' \u73af\u5883\u53d8\u91cf\u503c" value="'+esc(env[name] ?? "")+'" placeholder="'+(Object.hasOwn(env,name)?"":"\u672a\u8986\u76d6\uff0c\u7ee7\u627f\u8fdb\u7a0b\u73af\u5883")+'"><button class="button secondary" data-env-name="'+esc(name)+'" data-mode="set">\u8bbe\u7f6e\u73af\u5883\u53d8\u91cf</button><button class="text-button" data-env-name="'+esc(name)+'" data-mode="remove">\u53d6\u6d88\u8986\u76d6</button><small>\u503c\u6309\u539f\u6837\u4f20\u5165\u5b50\u8fdb\u7a0b\uff0c\u4e0d\u4f5c\u4e3a argv\uff0c\u4e5f\u4e0d\u6267\u884c shell\u3002</small></div></div>').join("") || '<div class="empty">\u5f53\u524d\u5e2e\u52a9\u4e2d\u6ca1\u6709\u5339\u914d\u7684\u73af\u5883\u53d8\u91cf\u3002\u4e5f\u53ef\u5728\u72ec\u7acb\u73af\u5883\u53d8\u91cf\u7f16\u8f91\u533a\u6dfb\u52a0\u3002</div>';
        return;
    }
    const filtered=options.filter(o => (!group || o.group === group) && (o.aliases.join(" ")+" "+o.description).toLowerCase().includes(search));
    $("parameter-list").innerHTML=filtered.map(o => {
        const i=options.indexOf(o);
        let flag=o.aliases.find(a => a.startsWith("--")) || o.aliases[0], currentValues=[];
        try {
            const args=argv(), count=parameterArity(o);
            args.forEach((arg,index)=>{
                const [name,...inline]=arg.split("=");
                if(o.aliases.includes(name)){
                    flag=name;
                    currentValues=inline.length?[inline.join("="),...args.slice(index+1,index+count)]:args.slice(index+1,index+1+count);
                }
            });
        } catch {}
        return '<div class="parameter"><div><strong>'+esc(o.aliases.join(", "))+'</strong><div class="param-hint">'+esc(o.hint || "\u5f00\u5173\u53c2\u6570\uff0c\u65e0\u9700\u503c")+'</div><p>'+esc(o.description)+'</p><small>'+esc(o.group)+'</small></div><div class="param-control"><select aria-label="\u53c2\u6570\u522b\u540d" id="flag-'+i+'">'+o.aliases.map(a=>'<option'+(a===flag?' selected':'')+'>'+esc(a)+'</option>').join("")+'</select><input id="value-'+i+'" aria-label="\u53c2\u6570\u503c JSON \u6570\u7ec4" value="'+esc(JSON.stringify(currentValues))+'" placeholder="values JSON"><button class="button secondary" data-param="'+i+'" data-mode="set">\u8bbe\u7f6e</button><button class="button secondary" data-param="'+i+'" data-mode="append">\u8ffd\u52a0</button><button class="text-button" data-param="'+i+'" data-mode="remove">\u4f7f\u7528\u5f15\u64ce\u9ed8\u8ba4</button><small>\u503c\u586b JSON \u6570\u7ec4\uff0c\u4f8b\u5982 ["32768"] \u6216 ["file.gguf", "0.8"]\u3002\u5f00\u5173\u4f7f\u7528 []\u3002\u9700\u8981\u503c\u7684\u53c2\u6570\u7559\u7a7a\u6216\u586b [] \u8868\u793a\u4f7f\u7528\u5f15\u64ce\u9ed8\u8ba4\u3002</small></div></div>';
    }).join("") || '<div class="empty">'+(options.length?"\u6ca1\u6709\u5339\u914d\u7684\u53c2\u6570\u3002":"\u8bfb\u53d6\u5f53\u524d\u7248\u672c\u7684\u5e2e\u52a9\u540e\uff0c\u6240\u6709\u53c2\u6570\u4f1a\u51fa\u73b0\u5728\u8fd9\u91cc\u3002")+'</div>';
}
$("parameter-list").addEventListener("click",event => {
    const envButton = event.target.closest("[data-env-name]");
    if (envButton) {
        try {
            const env = environment(), name = envButton.dataset.envName;
            if (envButton.dataset.mode === "remove") delete env[name];
            else Object.defineProperty(env,name,{value:envButton.closest(".param-control").querySelector("input").value,enumerable:true,writable:true,configurable:true});
            $("profile-env").value = JSON.stringify(validateEnvironment(env),null,2);
            edited(); preview(); renderParameters();
            toast("\u73af\u5883\u53d8\u91cf\u5df2\u66f4\u65b0\uff0c\u8bf7\u4fdd\u5b58\u914d\u7f6e\uff1b\u91cd\u542f\u6a21\u578b\u540e\u751f\u6548\u3002");
        } catch (error) { toast(error.message,true); }
        return;
    }
    const button=event.target.closest("[data-param]");
    if (!button) return;
    try {
        const i=Number(button.dataset.param), option=options[i], values=button.dataset.mode==="remove"?[]:JSON.parse($("value-"+i).value.trim() || "[]");
        if (!Array.isArray(values) || values.some(v=>typeof v!=="string")) throw new Error('\u53c2\u6570\u503c\u9700\u8981\u662f\u5b57\u7b26\u4e32\u6570\u7ec4\uff0c\u4f8b\u5982 ["32768"]\u3002');
        const count=parameterArity(option), useDefault=button.dataset.mode==="remove" || (count>0 && values.length===0);
        if (!useDefault && values.length!==count) throw new Error("Expected "+count+" value(s): "+option.hint);
        const next=replaceFlag(argv(),option.aliases,useDefault?null:$("flag-"+i).value,values,!useDefault && button.dataset.mode==="append",count);
        $("argv").value=JSON.stringify(next,null,2); edited(); preview();
        toast("\u53c2\u6570\u5df2\u66f4\u65b0\uff0c\u8bf7\u68c0\u67e5\u5b8c\u6574\u53c2\u6570\u6570\u7ec4\u5e76\u4fdd\u5b58\u3002");
    } catch(error) {toast(error.message,true);}
});
$("param-search").addEventListener("input",renderParameters);
$("param-group").addEventListener("change",renderParameters);
$("param-kind").addEventListener("change",renderParameters);
for (const id of ["profile-name","profile-binary","profile-cwd","profile-url","profile-key","profile-monitor","profile-models","profile-upstream-model","argv","profile-env","strata-python","strata-settings","profile-timeout","strata-shared-path","strata-shared-hash"]) $(id).addEventListener("input",()=>{edited();preview();});
$("strata-shared-select").addEventListener("change",()=>{
    const source=config.profiles.find(p=>p.id===$("strata-shared-select").value);
    if (source?.strata_shared_shard) {fillSharedShard(source.strata_shared_shard);edited();}
});
action("strata-shared-prepare",async()=>{
    $("strata-shared-result").textContent="正在校验共享文件，首次读取可能需要一段时间……";
    try {
        const result=await request("/admin/strata-shared-shard",{profile:collect()});
        $("strata-shared-result").textContent="校验通过，共享分片已就绪："+result.path;
        toast("共享分片已准备；保存配置后可在下次启动时使用。");
    } catch(error) {
        $("strata-shared-result").textContent=error.message==="Not found"?"请在当前请求结束后重启启动器，以启用共享分片功能。":error.message;
        throw error;
    }
});
$("profile-backend").addEventListener("change",()=>{renderBackend();options=[];renderParameters();edited();preview();});
for (const id of ["profile-select","inspect-profile"]) $(id).addEventListener("change", () => {
    try {selectProfile($(id).value);}
    catch(error) {$(id).value=currentId;toast(error.message,true);}
});
action("save-profile",async()=>{await save();toast("\u914d\u7f6e\u5df2\u4fdd\u5b58\u3002\u542f\u52a8\u53c2\u6570\u66f4\u6539\u9700\u91cd\u542f\u540e\u751f\u6548\u3002");});
action("new-profile",()=>{const old=updateDraft(),id=crypto.randomUUID();config.profiles.push(old.backend==="strata"?{...JSON.parse(JSON.stringify(old)),id,name:"新 Strata 配置",api_models:[]}:{id,name:"\u65b0\u6a21\u578b",binary:profile().binary,cwd:profile().cwd,argv:["--host","127.0.0.1","--port",String(nextPort(8081)),"--alias","model-"+id.slice(0,8),"--metrics","--slots"],api_models:["model-"+id.slice(0,8)],env:{},upstream_url:"",upstream_key:"",monitor_model:""});currentId=id;fillProfile();edited();});
action("clone-profile",()=>{const p=updateDraft();const clone=JSON.parse(JSON.stringify(p));clone.id=crypto.randomUUID();clone.name+=" (\u526f\u672c)";clone.api_models=["model-"+clone.id.slice(0,8)];if(clone.backend==="strata"){clone.strata={...clone.strata,aliases:clone.api_models,port:nextPort(8095)};}else{clone.argv=replaceFlag(clone.argv,["--alias","-a"],"--alias",clone.api_models);clone.argv=replaceFlag(clone.argv,["--port"],"--port",[String(nextPort(8081))]);}clone.upstream_url="";config.profiles.push(clone);currentId=clone.id;fillProfile();edited();});
action("delete-profile",async()=>{if(config.profiles.length===1)throw new Error("\u81f3\u5c11\u4fdd\u7559\u4e00\u4e2a\u914d\u7f6e\u3002");if(status.instances?.some(x=>x.profile_id===currentId && x.running))throw new Error("\u8bf7\u5148\u505c\u6b62\u6216\u65ad\u5f00\u8be5\u914d\u7f6e\u3002");if(!confirm("\u5220\u9664\u6b64\u914d\u7f6e\uff1f\u6a21\u578b\u6587\u4ef6\u548c\u5386\u53f2\u8d26\u5355\u4f1a\u4fdd\u7559\u3002"))return;config.profiles=config.profiles.filter(p=>p.id!==currentId);if(config.default_profile===currentId)config.default_profile=config.profiles[0].id;for(const role of Object.keys(config.agents || {}))if(config.agents[role]===currentId)config.agents[role]="";currentId=config.profiles[0].id;fillProfile();await save();toast("\u914d\u7f6e\u5df2\u5220\u9664\u3002");});
action("format-args",()=>{$("argv").value=JSON.stringify(argv(),null,2);preview();});
action("format-env",()=>{$("profile-env").value=JSON.stringify(environment(),null,2);preview();});
action("parse-config",()=>importLaunchConfig($("config-source").value));
$("config-file").addEventListener("change",async event=>{
    const file=event.target.files[0];
    if (!file) return;
    try {
        const text=await file.text();
        importLaunchConfig(text);
        $("config-source").value=text;
    } catch (error) { toast(error.message,true); }
    finally { event.target.value=""; }
});
action("apply-quick",()=>{
    let args=argv();
    const fields=isStrata()?[["quick-model",["--native"],"--native"],["quick-ctx",["--max-context"],"--max-context"]]:[["quick-model",["-m","--model"],"--model"],["quick-ctx",["-c","--ctx-size"],"--ctx-size"],["quick-gpu",["-ngl","--n-gpu-layers","--gpu-layers"],"--gpu-layers"]];
    if(!isStrata())fields.push(["quick-device",["-dev","--device"],"--device"],["quick-port",["--port"],"--port"]);
    for (const [id,aliases,flag] of fields) {
        const value=$(id).value.trim(); args=replaceFlag(args,aliases,value?flag:null,value?[value]:[]);
    }
    $("argv").value=JSON.stringify(args,null,2);edited();preview();toast("\u5e38\u7528\u53c2\u6570\u5df2\u5199\u5165\u5b8c\u6574\u6570\u7ec4\u3002");
});
function showT10Budget() {
    const count=Number($("t10-slots").value), per=Number($("t10-context").value);
    $("t10-budget").textContent=count+" 路共 "+(count*per).toLocaleString()+" tokens，保存并重启后生效。";
}
for (const id of ["t10-slots","t10-context"]) $(id).addEventListener("input",showT10Budget);
action("t10-apply",()=>{
    if (isStrata()) return;
    const slots=Number($("t10-slots").value), per=Number($("t10-context").value);
    if (!$("t10-context").checkValidity() || !per) throw new Error("每路上限应为 256 至 1048576 之间的 256 的倍数。");
    let args=argv();
    if (slots>1 && flagValue(args,["--fit-policy"])==="balanced") throw new Error("balanced 只支持单路，请先在参数中切换到 legacy。");
    const set=(names,value)=>{args=replaceFlag(args,names,value?names[0]:null,value?[String(value)]:[]);};
    const enable=(names)=>{args=replaceFlag(args,names,names[0],[],false,0);};
    set(["--parallel","-np"],slots);
    set(["--ctx-size","-c"],slots*per);
    set(["--kv-unified-per-slot"],per);
    enable(["--kv-unified","-kvu","--no-kv-unified","-no-kvu"]);
    enable(["--cont-batching","-cb","--no-cont-batching","-nocb"]);
    enable(["--metrics"]);
    enable(["--slots","--no-slots"]);
    set(["--split-mode","-sm"],"layer");
    set(["--device","-dev"],flagValue(args,["--device","-dev"]) || "CUDA0,CUDA1,CUDA2");
    const kv=$("t10-kv").value, spec=$("t10-spec").value, mm=$("t10-mmproj").value.trim();
    if (kv) {
        set(["--cache-type-k","-ctk"],kv);
        set(["--cache-type-v","-ctv"],kv);
        set(["--flash-attn","-fa"],"on");
    }
    if (mm) {
        args=replaceFlag(args,["--no-mmproj","--no-mmproj-auto"],null,[],false,0);
        set(["--mmproj","-mm"],mm);
    }
    if (spec) {
        const draft=$("t10-draft").value.trim() || flagValue(args,["-md","--spec-draft-model","--model-draft"]);
        if (spec==="draft-dflash2" && !draft) throw new Error("请指定与主模型匹配的 DFlash2 草稿。");
        set(["--spec-type"],spec==="none"?null:spec);
        set(["--spec-draft-model","-md","--model-draft"],spec==="draft-dflash2"?draft:null);
        set(["--spec-draft-hf","-hfd","-hfrd"],null);
        set(["--spec-draft-n-max","--draft","--draft-n","--draft-max"],spec==="draft-dflash2"?7:null);
        if (spec==="draft-dflash2") {
            set(["--spec-draft-type-k","-ctkd","--cache-type-k-draft"],"f16");
            set(["--spec-draft-type-v","-ctvd","--cache-type-v-draft"],"f16");
            set(["--flash-attn","-fa"],"on");
        }
        args=replaceFlag(args,["--spec-draft-lookup","--no-spec-draft-lookup"],null,[],false,0);
    }
    $("argv").value=JSON.stringify(args,null,2);
    edited();preview();toast("并发参数已写入。请检查设备顺序、显存和每路上下文后保存。");
});
action("load-help",async()=>{
    const data=await request("/admin/help",{profile:collect()});options=data.options;
    $("help-status").textContent="\u5df2\u8bfb\u53d6 "+options.length+" \u7ec4\u53c2\u6570 / "+new Set(options.flatMap(o=>o.aliases)).size+" \u4e2a\u9009\u9879\uff1b\u6570\u636e\u6765\u81ea\u6240\u9009\u53ef\u6267\u884c\u6587\u4ef6\u3002";
    $("param-group").innerHTML='<option value="">\u6240\u6709\u7c7b\u522b</option>'+[...new Set(options.map(o=>o.group))].map(g=>'<option>'+esc(g)+'</option>').join("");
    renderParameters();
});
const openCodeFields = ["provider","base_url","main_model","worker_model","workers","main_context","worker_context","main_output","worker_output","slack"];
function defaultOpenCodeSettings(p) {
    const workers = Math.min(3,Math.max(0,(Number(flagValue(p.argv,["--parallel","-np"])) || 4)-1));
    const slots=Math.max(1,Number(flagValue(p.argv,["--parallel","-np"])) || 1);
    const managed=p.id===config.default_profile || Object.values(config.agents || {}).includes(p.id);
    const main = Number(flagValue(p.argv,["--kv-unified-per-slot"])) || (managed?Number(flagValue(p.argv,["--ctx-size","-c"]))/slots:0) || 262144;
    const pool = Number(flagValue(p.argv,["--ctx-size","-c"]));
    const worker = workers && p.argv.some(arg=>["--kv-unified","-kvu"].includes(arg)) ? Math.floor((pool-main-16384)/workers/256)*256 : 0;
    return {provider:"myselfapi",base_url:apiUrl,main_model:"t10-main",worker_model:"t10-worker",workers:p.backend==="strata"?0:workers,main_context:p.backend==="strata"?(Number(flagValue(p.argv,["--max-context"])) || 262144):main,worker_context:worker>4096?worker:32768,main_output:0,worker_output:0,slack:16384};
}
function validateOpenCodeSettings(value) {
    if (!value || typeof value!=="object" || Array.isArray(value)) throw new Error("OpenCode \u8bbe\u7f6e\u5fc5\u987b\u662f\u5bf9\u8c61\u3002");
    const s={...value};
    for (const key of openCodeFields.slice(0,4)) {
        if (typeof s[key]!=="string" || !s[key].trim() || /[\0\r\n]/.test(s[key])) throw new Error("\u8bf7\u586b\u5199 OpenCode \u7684 "+key+"\u3002");
        s[key]=s[key].trim();
    }
    if (!/^[A-Za-z0-9_.-]+$/.test(s.provider)) throw new Error("Provider ID \u53ea\u80fd\u5305\u542b\u5b57\u6bcd\u3001\u6570\u5b57\u3001\u70b9\u3001\u4e0b\u5212\u7ebf\u548c\u6a2a\u7ebf\u3002");
    if (s.main_model===s.worker_model || /[,#]/.test(s.main_model+s.worker_model)) throw new Error("\u4e3b\u4f1a\u8bdd\u548c\u5b50\u4ee3\u7406\u9700\u4f7f\u7528\u4e0d\u540c\u6a21\u578b\u522b\u540d\uff0c\u4e14\u4e0d\u80fd\u542b\u9017\u53f7\u6216 #\u3002");
    const url=new URL(s.base_url);
    if (!["http:","https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw new Error("Base URL \u9700\u4e3a\u4e0d\u542b\u5bc6\u94a5\u3001\u67e5\u8be2\u548c\u7247\u6bb5\u7684 HTTP(S) \u5730\u5740\u3002");
    for (const key of openCodeFields.slice(4)) if (!Number.isSafeInteger(s[key]) || s[key]<(["slack","workers","main_output","worker_output"].includes(key)?0:1)) throw new Error("OpenCode \u7684 "+key+" \u5fc5\u987b\u662f\u6709\u6548\u6574\u6570\u3002");
    if (s.workers>3) throw new Error("\u5f53\u524d\u65b9\u6848\u652f\u6301 0-3 \u4e2a\u5b50\u4ee3\u7406\u3002");
    if (s.main_output>=s.main_context || (s.workers>0 && s.worker_output>=s.worker_context)) throw new Error("\u8f93\u51fa\u9884\u7b97\u5fc5\u987b\u5c0f\u4e8e\u5bf9\u5e94\u4e0a\u4e0b\u6587\u9884\u7b97\u3002");
    const pool=openCodePool(s);
    if (pool>2147483392) throw new Error("\u5171\u4eab KV \u6c60\u8d85\u8fc7\u5f15\u64ce\u53c2\u6570\u8303\u56f4\u3002");
    return s;
}
function readOpenCodeSettings() {
    return validateOpenCodeSettings(Object.fromEntries(openCodeFields.map((key,i)=>[key,i<4?$("opencode-"+key).value:Number($("opencode-"+key).value)])));
}
function fillOpenCodeSettings(settings) {
    for (const key of openCodeFields) $("opencode-"+key).value=settings[key];
    previewOpenCode();
}
function openCodePool(s) {
    return Math.ceil((s.main_context+(s.workers?s.workers*s.worker_context+s.slack:0))/256)*256;
}
function openCodeConfig(s) {
    const result={$schema:"https://opencode.ai/config.json",model:s.provider+"/"+s.main_model,small_model:s.provider+"/"+s.worker_model,
        compaction:{auto:true,prune:true},
        provider:{[s.provider]:{npm:"@ai-sdk/openai-compatible",options:{baseURL:s.base_url},models:{
            [s.main_model]:{name:"\u4e3b\u4f1a\u8bdd "+number(s.main_context)+" token",tool_call:true,limit:{context:s.main_context,output:s.main_output || s.main_context}},
            [s.worker_model]:{name:"\u5b50\u4ee3\u7406 "+number(s.worker_context)+" token",tool_call:true,limit:{context:s.worker_context,output:s.worker_output || s.worker_context}}}}},
        agent:{build:{model:s.provider+"/"+s.main_model},plan:{model:s.provider+"/"+s.main_model},general:{model:s.provider+"/"+s.worker_model},explore:{model:s.provider+"/"+s.worker_model}}};
    if (s.workers===0) {
        result.small_model=result.model;
        delete result.provider[s.provider].models[s.worker_model];
        result.permission={task:"deny",subagent:"deny"};
        for (const name of ["build","plan"]) result.agent[name].permission={task:"deny",subagent:"deny"};
        for (const name of ["general","explore"]) result.agent[name]={disable:true};
    }
    return result;
}
function previewOpenCode() {
    if (isStrata()) $("opencode-workers").value="0";
    const single=Number($("opencode-workers").value)===0;
    for (const key of ["worker_model","worker_context","worker_output","slack"]) $("opencode-"+key).disabled=single;
    try {
        const s=readOpenCodeSettings(), pool=openCodePool(s);
        $("opencode-preview").textContent=JSON.stringify(openCodeConfig(s),null,2);
        $("opencode-budget").textContent="1 \u4e2a\u4e3b\u4f1a\u8bdd + "+s.workers+" \u4e2a\u5b50\u4ee3\u7406\uff0c"+(s.workers+1)+" \u4e2a\u63a8\u7406\u69fd\u4f4d\uff1b\u5171\u4eab KV \u6c60 "+number(pool)+" token\uff08\u542b\u9884\u7559 "+number(s.workers?s.slack:0)+"\uff09\u3002";
        if (single) $("opencode-budget").textContent+=" \u5355\u4f1a\u8bdd\u6a21\u5f0f\uff1a\u5bfc\u51fa\u914d\u7f6e\u7981\u7528\u5b50\u4ee3\u7406\u59d4\u6d3e\uff0c\u6458\u8981\u4f7f\u7528\u4e3b\u6a21\u578b\u3002";
        const args=argv();
        if (isStrata()) {
            $("opencode-budget").textContent="Strata：一个推理槽，请求串行排队；上下文 "+number(pool)+" token。导出配置仅启用主会话。";
            if (Number(flagValue(args,["--max-context"]))!==pool) $("opencode-budget").textContent+=" 当前引擎上下文与预算不同，可同步后重启生效。";
            return;
        }
        if (Number(flagValue(args,["--parallel","-np"]))!==s.workers+1 || Number(flagValue(args,["--ctx-size","-c"]))!==pool) $("opencode-budget").textContent+=" \u5f53\u524d argv \u4e0e\u6b64\u5e76\u53d1\u9884\u7b97\u4e0d\u540c\uff0c\u53ef\u4f7f\u7528\u4e0b\u65b9\u6309\u94ae\u540c\u6b65\u3002";
    } catch(error) { $("opencode-preview").textContent="\u8bf7\u5b8c\u5584\u4e0a\u65b9\u8bbe\u7f6e\u3002"; $("opencode-budget").textContent=error.message; }
}
for (const key of openCodeFields) $("opencode-"+key).addEventListener("input",()=>{edited();previewOpenCode();});
action("opencode-apply",()=>{
    const s=readOpenCodeSettings(), pool=openCodePool(s);
    let args=argv();
    if (isStrata()) {
        const settings=strataSettings();
        settings.aliases=[...new Set([...(settings.aliases || []),s.main_model])];
        $("strata-settings").value=JSON.stringify(settings,null,2);
        $("argv").value=JSON.stringify(replaceFlag(args,["--max-context"],"--max-context",[String(pool)]),null,2);
        edited();preview();toast("已同步 Strata 上下文与模型别名；保持单槽串行推理。");return;
    }
    const aliases=[...new Set([...flagValue(args,["--alias","-a"]).split(","),s.main_model,...(s.workers?[s.worker_model]:[])].map(x=>x.trim()).filter(Boolean))];
    for (const [names,flag,values,count] of [
        [["--parallel","-np"],"--parallel",[String(s.workers+1)],1],
        [["--ctx-size","-c"],"--ctx-size",[String(pool)],1],
        [["--kv-unified","-kvu","--no-kv-unified","-no-kvu"],"--kv-unified",[],0],
        [["--kv-unified-per-slot"],"--kv-unified-per-slot",[String(s.workers?Math.max(s.main_context,s.worker_context):s.main_context)],1],
        [["--alias","-a"],"--alias",[aliases.join(",")],1]]) args=replaceFlag(args,names,flag,values,false,count);
    $("argv").value=JSON.stringify(args,null,2);edited();preview();
    toast("\u5e76\u53d1\u3001\u5171\u4eab KV \u6c60\u548c\u6a21\u578b\u522b\u540d\u5df2\u5199\u5165 argv\u3002\u4fdd\u5b58\u540e\u91cd\u542f\u6a21\u578b\u751f\u6548\uff0c\u8bf7\u5148\u6838\u5bf9\u663e\u5b58\u9884\u7b97\u3002");
});
action("opencode-copy",async()=>{await navigator.clipboard.writeText(JSON.stringify(openCodeConfig(readOpenCodeSettings()),null,2));toast("OpenCode \u914d\u7f6e\u5df2\u590d\u5236\uff0c\u8bf7\u5408\u5e76\u5230\u9879\u76ee opencode.json\u3002");});
action("opencode-download",()=>{
    const url=URL.createObjectURL(new Blob([JSON.stringify(openCodeConfig(readOpenCodeSettings()),null,2)+"\n"],{type:"application/json"}));
    const link=document.createElement("a");link.href=url;link.download="opencode.json";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});

function codexContext(p) {
    return p.codex?.context || p.opencode?.main_context || Number(flagValue(p.argv,["--max-context","--ctx-size","-c"])) || 262144;
}
function fillCodexLimits(p) {
    const context=codexContext(p);
    $("codex-max-output").value=p.codex?.max_output ?? Math.min(8192,Math.max(1,Math.floor(context/4)));
    $("codex-reasoning-budget").value=p.codex?.reasoning_budget_tokens ?? p.strata?.reasoning_budget_tokens ?? 0;
    $("codex-max-output").max=context-1;
    $("codex-reasoning-budget").max=context-2;
    $("codex-limits-status").textContent="随当前模型配置保存，从下一次请求生效，无需重启模型或重新切换 Codex。";
}
function readCodexLimits(p) {
    const output=$("codex-max-output").value.trim(), thought=$("codex-reasoning-budget").value.trim();
    const maxOutput=Number(output), budget=Number(thought);
    if (!output || !Number.isSafeInteger(maxOutput) || maxOutput<1 || maxOutput>=codexContext(p)) throw new Error("生成总上限必须是小于上下文容量的正整数。");
    if (!thought || !Number.isSafeInteger(budget) || budget<0 || budget>=maxOutput) throw new Error("思考预算必须是小于生成总上限的非负整数；0 表示不单独限制思考。");
    return {...(p.codex || {}),max_output:maxOutput,reasoning_budget_tokens:budget};
}
for (const id of ["codex-max-output","codex-reasoning-budget"]) $(id).addEventListener("input",()=>{
    edited(); $("codex-limits-status").textContent="预算尚未保存，点击“保存生成预算”后生效。";
});
action("codex-save-limits",async()=>{
    await save();
    $("codex-limits-status").textContent="已保存到当前模型配置；下一次请求生效，无需重启模型。";
    toast("已保存生成预算；下一次本地 Codex 请求生效。");
});
let codexState=null;
function renderCodexState(state) {
    codexState=state;
    $("codex-panel").hidden=false;
    renderBackend();
    $("codex-status").textContent=state.path+"\n"+(state.valid?(state.configured?"当前使用本地启动器":"当前使用 "+(state.provider || "默认服务"))+" · "+(state.model || "默认模型"):state.error);
    $("codex-restore").disabled=!state.restore_id;
    $("codex-backups").innerHTML=(state.backups || []).map(b=>'<option value="'+esc(b.id)+'">'+esc(new Date(b.created*1000).toLocaleString("zh-CN")+" · "+({before_apply:"切换前",before_restore:"恢复前",manual:"手动备份",existing:"原有备份"}[b.reason] || b.reason))+'</option>').join("");
    $("codex-restore-selected").disabled=!state.backups?.length;
}
async function refreshCodex() {
    renderCodexState(await request("/admin/codex"));
    const preview=await request("/admin/codex/preview",{profile:collect()});
    $("codex-preview").textContent=preview.preview;
    return preview;
}
action("codex-refresh",refreshCodex);
action("codex-apply",async()=>{
    await save();
    const p=collect();
    const preview=await request("/admin/codex/preview",{profile:p});
    $("codex-preview").textContent=preview.preview;
    const result=await request("/admin/codex/apply",{profile:p,path:preview.path,expected_sha256:preview.expected_sha256});
    renderCodexState(result.state);
    toast("已备份并切换 Codex 配置；请新开会话，必要时重新打开 Codex。");
});
async function restoreCodex(id) {
    if (!codexState) await refreshCodex();
    const backup=codexState.backups.find(b=>b.id===id);
    if (!backup) throw new Error("请先选择一个备份。");
    const result=await request("/admin/codex/restore",{path:codexState.path,id:backup.id,backup_sha256:backup.sha256,expected_sha256:codexState.sha256});
    renderCodexState(result.state);toast("已恢复 Codex 配置；恢复前的文件也已备份。");
}
action("codex-restore",()=>restoreCodex(codexState?.restore_id));
action("codex-restore-selected",()=>restoreCodex($("codex-backups").value));
for (const id of ["start","attach","restart"]) action(id,async()=>{
    if(dirty)await save();
    status=await request(id==="restart"?"/admin/restart":"/admin/start",{profile:currentId,attach:id==="attach"});
    renderStatus();toast(id==="attach"?"\u5df2\u8fde\u63a5\uff1b\u4e0d\u4f1a\u505c\u6b62\u5916\u90e8\u670d\u52a1\u3002":"\u542f\u52a8\u8bf7\u6c42\u5df2\u63d0\u4ea4\uff0c\u8bf7\u67e5\u770b\u72b6\u6001\u548c\u65e5\u5fd7\u3002");
});
action("stop",async()=>{status=await request("/admin/stop",{profile:currentId});renderStatus();toast("\u670d\u52a1\u5df2\u505c\u6b62\u6216\u8fde\u63a5\u5df2\u65ad\u5f00\u3002");});
function costs(values) {
    const entries=Object.entries(values || {});
    return entries.length ? entries.map(([currency,value])=>currency+" "+Number(value).toFixed(6)).join(" / ") : "CNY 0.000000";
}
function rowTable(rows) {
    if(!rows.length)return '<div class="empty">\u8fd8\u6ca1\u6709\u8bf7\u6c42\u3002\u542f\u52a8\u6a21\u578b\u540e\uff0c\u5728 API \u8c03\u8bd5\u53f0\u53d1\u9001\u7b2c\u4e00\u6761\u8bf7\u6c42\u3002</div>';
    return '<table><thead><tr><th>\u65f6\u95f4 / \u8c03\u7528\u65b9</th><th>\u6a21\u578b</th><th>\u8f93\u5165</th><th>\u7f13\u5b58</th><th>\u8f93\u51fa</th><th>\u8d39\u7528</th><th>\u8017\u65f6</th><th>\u72b6\u6001</th></tr></thead><tbody>'+rows.map(r=>'<tr><td title="'+esc(r.id)+'">'+esc(new Date(r.started*1000).toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit"}))+'<br><span class="muted">'+esc(r.client)+'</span></td><td title="'+esc(r.endpoint+' / '+r.model)+'">'+esc(r.model)+'</td><td>'+tokenCount(r.input_tokens)+'</td><td>'+tokenCount(r.cached_tokens)+'</td><td>'+tokenCount(r.output_tokens)+'</td><td>'+(r.cost==null?"--":esc(r.currency)+" "+Number(r.cost).toFixed(6))+'</td><td>'+(r.latency_ms==null?"--":(r.latency_ms/1000).toFixed(2)+"s")+'</td><td title="'+esc(r.error || r.endpoint)+'"><span class="row-status '+(["complete","unmetered"].includes(r.state)?"":"bad")+'">'+esc(labels[r.state]||r.state)+'</span></td></tr>').join("")+'</tbody></table>';
}
function groupTable(rows) {
    return rows.length ? '<table><thead><tr><th>\u540d\u79f0</th><th>\u8bf7\u6c42</th><th>\u8f93\u5165 / \u7f13\u5b58 / \u8f93\u51fa</th><th>\u8d39\u7528</th></tr></thead><tbody>'+rows.map(r=>'<tr><td title="'+esc(r.name)+'">'+esc(r.name)+'</td><td>'+number(r.requests)+'</td><td>'+tokenCount(r.input)+' / '+tokenCount(r.cached)+' / '+tokenCount(r.output)+'</td><td>'+esc(costs(r.costs))+'</td></tr>').join("")+'</tbody></table>' : '<div class="empty">\u6b64\u8303\u56f4\u5185\u6682\u65e0\u7528\u91cf\u8bb0\u5f55\u3002</div>';
}
function chart(id, points, fields, colors, percent = false) {
    if(!points.length){$(id).innerHTML='<div class="empty">\u7b49\u5f85\u6570\u636e\u3002\u6a21\u578b\u8fd0\u884c\u540e\u5c06\u5728\u8fd9\u91cc\u663e\u793a\u8d8b\u52bf\u3002</div>';return;}
    const width=700,height=180,left=55,right=8,top=14,bottom=27,plotH=height-top-bottom,plotW=width-left-right;
    const max=percent?100:Math.max(1,...points.flatMap(p=>fields.map(k=>Number(p[k])||0)))*1.15;
    const x=i=>left+(points.length===1?plotW/2:i*plotW/(points.length-1)), y=v=>top+plotH*(1-Math.min(max,Math.max(0,Number(v)||0))/max);
    let svg='<svg viewBox="0 0 '+width+' '+height+'" preserveAspectRatio="none" role="img" aria-label="\u65f6\u95f4\u5e8f\u5217\u7edf\u8ba1\u56fe">';
    for(let i=0;i<4;i++){const value=max*i/3,yy=y(value);svg+='<line x1="'+left+'" x2="'+(width-right)+'" y1="'+yy+'" y2="'+yy+'" stroke="#ecf0e8" stroke-dasharray="3 4"/><text x="2" y="'+(yy+3)+'">'+esc(percent?value.toFixed(0):formatTokens(value))+(percent?"%":"")+'</text>';}
    fields.forEach((field,j)=>{
        const coords=points.map((p,i)=>x(i)+","+y(p[field])).join(" ");
        if(j===0)svg+='<polygon points="'+x(0)+','+y(0)+' '+coords+' '+x(points.length-1)+','+y(0)+'" fill="'+colors[j]+'" opacity=".08"/>';
        svg+='<polyline points="'+coords+'" fill="none" stroke="'+colors[j]+'" stroke-width="2" vector-effect="non-scaling-stroke"/>';
        if(points.length===1)svg+='<circle cx="'+x(0)+'" cy="'+y(points[0][field])+'" r="3" fill="'+colors[j]+'"/>';
    });
    const indices=[...new Set([0,Math.floor((points.length-1)/2),points.length-1])];
    indices.forEach(i=>{const label=points[i].label || new Date(points[i].timestamp*1000).toLocaleTimeString("zh-CN",{hour:"2-digit",minute:"2-digit"});svg+='<text text-anchor="'+(i===0?"start":i===points.length-1?"end":"middle")+'" x="'+x(i)+'" y="'+(height-3)+'">'+esc(label)+'</text>';});
    $(id).innerHTML=svg+'</svg>';
}
function occupancy(slot) {
    const used=slot.n_prompt_tokens;
    return {used:used==null?null:Number(used),capacity:Number(slot.n_ctx)||0,percent:used==null?null:Math.min(100,Number(used)/(Number(slot.n_ctx)||1)*100)};
}
function slotBar(slot) {
    const o=occupancy(slot);
    const bar=o.percent==null?'<div class="muted">占用未报告</div>':'<progress class="'+(o.percent>=95?"critical":o.percent>=80?"warning":"")+'" value="'+o.percent+'" max="100" aria-label="槽位占用"></progress>';
    return '<div class="slot"><div class="slot-top"><strong>Slot '+esc(slot.id)+'</strong><span>'+ (slot.is_processing?"处理中":o.used==null?"空闲":"空闲 / 保留缓存")+'</span></div>'+bar+'<div class="slot-meta"><span><b>'+tokenCount(o.used)+'</b> / '+tokenCount(o.capacity)+' token</span><span>'+(o.percent==null?"未知":o.percent.toFixed(1)+"%")+'</span></div></div>';
}
function renderStatus() {
    renderInstances(); renderDeployment();
    $("restart-notice").hidden=!status.pending_changes;
    renderBackend();
    const state=status.state || "stopped", model=status.model || status.active?.name || "\u7b49\u5f85\u542f\u52a8\u6a21\u578b";
    $("active-model").textContent=model; $("active-url").textContent=status.target?.url || "\u521b\u5efa\u914d\u7f6e\u6216\u8fde\u63a5\u5df2\u6709 llama-server";
    $("server-status").textContent=labels[state] || state; $("server-status").className="status "+state;
    const metrics=status.metrics || {}, slots=status.slots || [];
    $("speed-value").textContent=formatTokens(metrics.predicted_tokens_seconds); $("speed-value").title=number(metrics.predicted_tokens_seconds)+" token / s";
    $("prompt-speed").textContent="\u9884\u586b\u5145 "+formatTokens(metrics.prompt_tokens_seconds)+" token / s";
    $("context-mini").innerHTML=slots.slice(0,3).map(slotBar).join("") || '<div class="empty">'+(status.errors?.slots?"\u69fd\u4f4d\u6570\u636e\u4e0d\u53ef\u7528\uff0c\u8bf7\u68c0\u67e5 --slots \u548c\u8def\u7531\u6a21\u578b\u3002":"\u6682\u65e0\u69fd\u4f4d\u6570\u636e")+'</div>';
    $("context-errors").innerHTML=Object.entries(status.errors || {}).map(([endpoint,error])=>'<div class="notice error">'+esc(endpoint+": "+error)+'</div>').join("");
    $("context-cards").innerHTML=slots.map(slot=>{
        const o=occupancy(slot),next=Array.isArray(slot.next_token)?slot.next_token[0] || {}:slot.next_token || {};
        return '<article class="context-card"><h3>Slot '+esc(slot.id)+'<span class="status '+(slot.is_processing?"ready":"")+'">'+(slot.is_processing?"\u5904\u7406\u4e2d":"\u7a7a\u95f2")+'</span></h3><div class="context-big">'+tokenCount(o.used)+' <small>/ '+tokenCount(o.capacity)+' token</small></div>'+slotBar(slot)+'<div class="context-details"><span>\u5269\u4f59\u4e0a\u4e0b\u6587<strong>'+tokenCount(o.used==null?null:Math.max(0,o.capacity-o.used))+'</strong></span><span>\u672c\u6b21\u7f13\u5b58\u590d\u7528<strong>'+tokenCount(slot.n_prompt_tokens_cache)+'</strong></span><span>\u5df2\u751f\u6210 token<strong>'+tokenCount(next.n_decoded)+'</strong></span><span>\u751f\u6210\u9884\u7b97\u5269\u4f59<strong>'+(next.n_remain!=null && next.n_remain<0?"\u4e0d\u8bbe\u9650":tokenCount(next.n_remain))+'</strong></span><span>\u5df2\u5904\u7406\u8f93\u5165<strong>'+tokenCount(slot.n_prompt_tokens_processed)+'</strong></span><span>\u4efb\u52a1 ID<strong>'+esc(slot.id_task??"--")+'</strong></span></div></article>';
    }).join("") || '<div class="panel empty">\u542f\u52a8\u6216\u8fde\u63a5\u670d\u52a1\u540e\u663e\u793a\u771f\u5b9e\u69fd\u4f4d\u72b6\u6001\uff1b\u672a\u77e5\u5360\u7528\u4e0d\u4f1a\u6309 0 \u8ba1\u3002</div>';
    $("server-counters").innerHTML=[["\u975e\u7f13\u5b58\u8f93\u5165","prompt_tokens_total"],["\u7f13\u5b58\u590d\u7528","prompt_tokens_cached_total"],["\u8f93\u51fa token","tokens_predicted_total"],["\u6392\u961f\u8bf7\u6c42","requests_deferred"]].map(([name,key])=>'<span>'+name+'<strong>'+(key==="requests_deferred"?number(metrics[key]):tokenCount(metrics[key]))+'</strong></span>').join("");
    $("start").disabled=Boolean(status.running); $("attach").disabled=Boolean(status.running);
    $("stop").disabled=!status.running; $("restart").disabled=!status.running || !status.owned;
    if(currentView==="logs")renderLogs();
}
function renderLogs() {
    const text=(status.logs || []).map(x=>new Date(x.time*1000).toLocaleTimeString()+"  "+x.text).join("\n") || "\u7b49\u5f85\u8fdb\u7a0b\u65e5\u5fd7\u3002";
    if($("logs-output").textContent!==text){$("logs-output").textContent=text;if($("auto-scroll").checked)$("logs-output").scrollTop=$("logs-output").scrollHeight;}
}
function renderCharts() {
    const live=liveTokenRates(history), metrics=status.metrics || {};
    if (status.backend==="strata") {
        $("throughput-note").textContent="Strata 报告的生成与预填充速度；空闲时显示已完成请求的平均值。缓存复用不计作新预填充速度。";
    } else if (live && status.state==="ready") {
        $("speed-value").textContent=formatTokens(live.generated);
        $("speed-value").title=number(live.generated)+" token / s";
        $("prompt-speed").textContent="\u9884\u586b\u5145 "+formatTokens(live.prompted)+" token / s";
        $("throughput-note").textContent="\u6700\u8fd1 "+live.duration.toFixed(1)+" \u79d2\u69fd\u4f4d\u589e\u91cf\u4f30\u7b97\uff1b\u8bf7\u6c42\u5207\u6362\u8fb9\u754c\u53ef\u80fd\u4f4e\u4f30\uff0c\u4e0d\u7528\u4e8e\u8ba1\u8d39\u3002";
    } else $("throughput-note").textContent="\u5f15\u64ce\u5df2\u5b8c\u6210\u8bf7\u6c42\u7684\u901f\u5ea6\u7edf\u8ba1\uff1b\u6b63\u5728\u7b49\u5f85\u8fde\u7eed\u69fd\u4f4d\u6837\u672c\u3002";
    const draft=metrics.spec_decode_num_draft_tokens_total, accepted=metrics.spec_decode_num_accepted_tokens_total, rounds=metrics.spec_decode_num_drafts_total;
    $("scheduling-status").textContent="\u6d3b\u52a8 "+number(metrics.requests_processing)+" \u00b7 \u6392\u961f "+number(metrics.requests_deferred)+(draft>0 && Number.isFinite(accepted)?" \u00b7 \u6295\u673a\u7d2f\u8ba1\u63a5\u53d7 "+(100*accepted/draft).toFixed(1)+"%":"")+(rounds>0 && Number.isFinite(accepted)?" \u00b7 \u5e73\u5747 "+(1+accepted/rounds).toFixed(2)+" token / \u6821\u9a8c":"");
    $("slot-throughput").textContent=live?(status.slots || []).filter(slot=>slot.is_processing).map(slot=>"Slot "+slot.id+": "+formatTokens(live.slots[slot.id])+" token/s").join(" \u00b7 "):"";
    chart("throughput-chart",history.map((s,i)=>{const rate=s.backend==="strata"?null:liveTokenRates(history,i);return {timestamp:s.timestamp,output:rate?.generated ?? s.metrics?.predicted_tokens_seconds,input:rate?.prompted ?? s.metrics?.prompt_tokens_seconds};}).filter(s=>s.output!=null),["output","input"],["#397d59","#89a9c5"]);
    chart("context-chart",history.filter(s=>s.slots?.some(slot=>slot.n_prompt_tokens!=null)).map(s=>({timestamp:s.timestamp,percent:Math.max(0,...s.slots.map(slot=>occupancy(slot).percent||0))})),["percent"],["#397d59"],true);
}
function filterQuery() {
    const query=new URLSearchParams();
    if($("date-from").value)query.set("since",new Date($("date-from").value+"T00:00:00").getTime()/1000);
    if($("date-to").value){const date=new Date($("date-to").value+"T00:00:00");date.setDate(date.getDate()+1);query.set("until",date.getTime()/1000-.001);}
    if($("filter-model").value.trim())query.set("model",$("filter-model").value.trim());
    if($("filter-key").value)query.set("key_id",$("filter-key").value);
    return query.toString();
}
async function refreshReport() {
    const report=await request("/admin/report?"+filterQuery()),total=report.total;
    $("usage-totals").innerHTML='<span><strong>'+number(total.requests)+'</strong>\u8bf7\u6c42</span><span><strong>'+tokenCount(total.input)+'</strong>\u8f93\u5165</span><span><strong>'+tokenCount(total.cached)+'</strong>\u7f13\u5b58</span><span><strong>'+tokenCount(total.output)+'</strong>\u8f93\u51fa</span><span><strong>'+esc(costs(total.costs))+'</strong></span><span class="muted">\u672a\u5b8c\u6574\u8ba1\u91cf '+total.incomplete+'</span>';
    $("usage-table").innerHTML=rowTable(report.requests);$("client-table").innerHTML=groupTable(report.groups.client);$("model-table").innerHTML=groupTable(report.groups.model);
    chart("usage-chart",report.groups.day.map(r=>({label:r.name.slice(5),tokens:r.input+r.output})),["tokens"],["#397d59"]);
}
function renderPrices() {
    $("price-list").innerHTML=Object.entries(config.prices).map(([model,p])=>'<div class="price-row" data-model="'+esc(model)+'"><div class="price-name">'+esc(model==="*"?"* \u9ed8\u8ba4\u5355\u4ef7":model)+'</div>'+[["input","\u8f93\u5165"],["cached","\u7f13\u5b58\u8f93\u5165"],["output","\u8f93\u51fa"]].map(([k,label])=>'<label>'+label+'<input data-price="'+k+'" type="number" min="0" step="any" value="'+esc(p[k])+'"></label>').join("")+'<label>\u5e01\u79cd<input data-price="currency" maxlength="3" value="'+esc(p.currency)+'"></label><button class="text-button" data-remove-price="'+esc(model)+'" aria-label="\u5220\u9664\u4ef7\u683c">X</button></div>').join("");
}
function collectPrices() {
    const prices={};
    document.querySelectorAll(".price-row").forEach(row=>{const p={};row.querySelectorAll("[data-price]").forEach(input=>p[input.dataset.price]=input.value);prices[row.dataset.model]=p;});
    return prices;
}
action("add-price",()=>{const model=$("price-model").value.trim();if(!model)throw new Error("\u8bf7\u8f93\u5165\u6a21\u578b API \u540d\u79f0\u3002");config.prices=collectPrices();if(config.prices[model])throw new Error("\u8be5\u6a21\u578b\u5df2\u6709\u4ef7\u683c\u3002");config.prices[model]={input:"0",cached:"0",output:"0",currency:"CNY"};$("price-model").value="";renderPrices();});
$("price-list").addEventListener("click",event=>{const button=event.target.closest("[data-remove-price]");if(button){config.prices=collectPrices();delete config.prices[button.dataset.removePrice];renderPrices();}});
action("save-prices",async()=>{config.prices=collectPrices();await save();toast("\u4ef7\u683c\u5df2\u4fdd\u5b58\uff1b\u5386\u53f2\u8d26\u5355\u4fdd\u6301\u539f\u4ef7\u3002");});
action("apply-filter",refreshReport);
action("export-csv",async()=>{const response=await fetch("/admin/export?"+filterQuery(),{headers:{"X-Launcher-Token":token}});if(!response.ok)throw new Error("\u5bfc\u51fa\u5931\u8d25");const url=URL.createObjectURL(await response.blob()),a=document.createElement("a");a.href=url;a.download="llama-usage.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
async function loadKeys() {
    keys=await request("/admin/keys");
    const selected=$("filter-key").value;
    $("filter-key").innerHTML='<option value="">\u5168\u90e8\u8c03\u7528\u65b9</option><option value="playground">Playground</option>'+keys.map(k=>'<option value="'+esc(k.id)+'">'+esc(k.name)+(k.revoked?" (\u5df2\u64a4\u9500)":"")+'</option>').join("");
    $("filter-key").value=selected;
    $("key-table").innerHTML=keys.length?'<table><thead><tr><th>\u8c03\u7528\u65b9</th><th>\u5bc6\u94a5\u524d\u7f00</th><th>\u521b\u5efa\u65f6\u95f4</th><th>\u72b6\u6001</th><th></th></tr></thead><tbody>'+keys.map(k=>'<tr><td>'+esc(k.name)+'</td><td><code>'+esc(k.prefix)+'...</code><br><small>'+(k.manage_workers?"\u63a8\u7406 + \u5b50\u4ee3\u7406\u63a7\u5236":"\u4ec5\u63a8\u7406")+'</small></td><td>'+esc(new Date(k.created*1000).toLocaleString())+'</td><td>'+(k.revoked?"\u5df2\u64a4\u9500":"\u6709\u6548")+'</td><td>'+(k.revoked?"":'<button class="text-button" data-revoke="'+esc(k.id)+'">\u64a4\u9500</button>')+'</td></tr>').join("")+'</tbody></table>':'<div class="empty">\u4e3a\u4f60\u7684\u7b2c\u4e00\u4e2a\u5e94\u7528\u521b\u5efa API \u5bc6\u94a5\u3002</div>';
}
action("create-key",async()=>{const result=await request("/admin/keys",{name:$("key-name").value,manage_workers:$("key-workers").checked});$("new-key-value").textContent=result.token;$("new-key").hidden=false;$("key-name").value="";$("key-workers").checked=false;await loadKeys();});
$("key-table").addEventListener("click",async event=>{const button=event.target.closest("[data-revoke]");if(!button)return;if(!confirm("\u64a4\u9500\u540e\uff0c\u8be5\u5bc6\u94a5\u5c06\u65e0\u6cd5\u53d1\u8d77\u65b0\u8bf7\u6c42\u3002\u7ee7\u7eed\uff1f"))return;try{await request("/admin/revoke",{id:button.dataset.revoke});await loadKeys();toast("\u5bc6\u94a5\u5df2\u64a4\u9500\uff0c\u5386\u53f2\u7528\u91cf\u5df2\u4fdd\u7559\u3002");}catch(e){toast(e.message,true);}});
action("copy-url",async()=>{await navigator.clipboard.writeText(apiUrl);toast("API \u5730\u5740\u5df2\u590d\u5236\u3002");});
action("copy-key",async()=>{await navigator.clipboard.writeText($("new-key-value").textContent);toast("\u5bc6\u94a5\u5df2\u590d\u5236\u3002");});
action("hide-key",()=>{$("new-key").hidden=true;$("new-key-value").textContent="";});
action("send-play",async()=>{
    const payload=JSON.parse($("play-payload").value);
    playController=new AbortController();$("cancel-play").disabled=false;$("play-output").textContent="\u8fde\u63a5\u4e2d...\n";
    try {
        const response=await fetch("/play"+$("play-endpoint").value,{method:"POST",headers:{"X-Launcher-Token":token,"Content-Type":"application/json"},body:JSON.stringify(payload),signal:playController.signal});
        $("play-output").textContent="HTTP "+response.status+" | Request ID: "+(response.headers.get("X-Launcher-Request-Id")||"--")+"\n\n";
        const reader=response.body.getReader(),decoder=new TextDecoder();
        while(true){const {done,value}=await reader.read();if(done)break;$("play-output").textContent+=decoder.decode(value,{stream:true});$("play-output").scrollTop=$("play-output").scrollHeight;}
        $("play-output").textContent+=decoder.decode();
        if(!response.ok)throw new Error("\u8bf7\u6c42\u5931\u8d25\uff0c\u8be6\u60c5\u89c1\u54cd\u5e94\u3002");
    } catch(error) {
        if(error.name==="AbortError")$("play-output").textContent+="\n\u8bf7\u6c42\u5df2\u53d6\u6d88\uff1b\u7528\u91cf\u4ee5\u5b9e\u9645\u8fd4\u56de\u7684 usage \u4e3a\u51c6\u3002";
        else throw error;
    } finally {playController=null;$("cancel-play").disabled=true;await poll();}
});
action("cancel-play",()=>playController?.abort());
function localDate(date) {return date.getFullYear()+"-"+String(date.getMonth()+1).padStart(2,"0")+"-"+String(date.getDate()).padStart(2,"0");}
async function lifetimeTotals() {
    try { const data=await request(totalsEndpoint); return data.total || data; }
    catch (error) {
        if (error.status!==404 || totalsEndpoint!=="/admin/totals") throw error;
        totalsEndpoint="/admin/report?since=0";
        return (await request(totalsEndpoint)).total;
    }
}
async function poll() {
    if(busy || quitting || !config)return;busy=true;
    try {
        const inspectedId=currentId, saved=persistedIds.has(inspectedId);
        const today=new Date();today.setHours(0,0,0,0);
        const values=await Promise.allSettled([request("/admin/status"+(saved?"?profile="+encodeURIComponent(inspectedId):"")),request("/admin/report?since="+today.getTime()/1000),request("/admin/workers"),lifetimeTotals(),request("/admin/opencode/status")]);
        if(values[4].status==="fulfilled")renderOpenCodeStatus(values[4].value);
        if(values[2].status==="fulfilled"){workerStates=values[2].value.workers;updateWorkerControls();}
        if(values[0].status==="fulfilled"){if(inspectedId!==currentId)return;status=saved?values[0].value:{profile_id:currentId,state:"stopped",running:false,model:profile().name,instances:values[0].value.instances};renderStatus();history=await request("/admin/history?profile="+encodeURIComponent(status.active?.id || currentId));renderCharts();}
        else throw values[0].reason;
        if(values[1].status==="fulfilled"){const r=values[1].value,t=r.total;putTokens("today-input",t.input);putTokens("today-cache",t.cached,"\u5176\u4e2d\u7f13\u5b58\u547d\u4e2d ");putTokens("today-output",t.output);$("today-requests").textContent=number(t.requests);$("today-errors").textContent="\u5931\u8d25 "+t.errors+" \u00b7 \u672a\u5b8c\u6574\u8ba1\u91cf "+t.incomplete;$("today-cost").textContent=costs(t.costs);$("recent-table").innerHTML=rowTable(r.requests.slice(0,6));}
        else throw values[1].reason;
        if (values[3].status==="fulfilled") {
            const t=values[3].value;
            putTokens("lifetime-tokens",t.tokens ?? t.input+t.output);
            putTokens("lifetime-input",t.input); putTokens("lifetime-output",t.output); putTokens("lifetime-cache",t.cached);
            $("lifetime-detail").textContent="\u5168\u90e8\u5386\u53f2 \xb7 "+number(t.requests)+" \u6761\u8bf7\u6c42 \xb7 "+number(t.incomplete)+" \u6761\u672a\u5b8c\u6574\u8ba1\u91cf";
        } else throw values[3].reason;
        if(currentView==="usage")await refreshReport();
        $("clock").textContent=new Date().toLocaleTimeString("zh-CN")+" \u5df2\u66f4\u65b0";
    }catch(error){if(!quitting){$("clock").textContent="\u8fde\u63a5\u4e2d\u65ad";toast("\u63a7\u5236\u53f0\u8fde\u63a5\u5931\u8d25\uff1a"+error.message,true);}}
    finally{busy=false;}
}
window.addEventListener("beforeunload",event=>{if(dirty){event.preventDefault();event.returnValue="";}});
$("quit-notice").addEventListener("cancel", event => event.preventDefault());
action("quit-launcher", async () => {
    const message = "退出启动器并停止它启动的所有模型？本地 API 将关闭。";
    if (!window.confirm(message + (dirty ? "\n当前配置有未保存的修改。" : ""))) return;
    quitting = true;
    try {
        await request("/admin/shutdown", {});
    } catch (error) {
        quitting = false;
        throw error;
    }
    clearInterval(pollTimer);
    dirty = false;
    $("quit-notice").showModal();
});
async function init() {
    const data=await request("/admin/config");config=data.config;persistedIds=new Set(config.profiles.map(p=>p.id));currentId=config.selected;apiUrl=data.api_url;
    $("data-path").textContent=data.data_dir;$("api-url").textContent=apiUrl;
    $("api-example").textContent='from openai import OpenAI\n\nclient = OpenAI(base_url="'+apiUrl+'", api_key="YOUR_LAUNCHER_KEY")\nresponse = client.chat.completions.create(\n    model="YOUR_MODEL_ALIAS",\n    messages=[{"role": "user", "content": "Hello"}],\n    max_tokens=128,\n)\nprint(response.choices[0].message.content)\nprint(response.usage)';
    $("play-payload").value=JSON.stringify({model:"",messages:[{role:"user",content:"\u4f60\u597d\uff0c\u7528\u4e00\u53e5\u8bdd\u4ecb\u7ecd\u81ea\u5df1\u3002"}],max_tokens:64,stream:true,stream_options:{include_usage:true}},null,2);
    const today=new Date(),month=new Date();month.setDate(month.getDate()-29);$("date-from").value=localDate(month);$("date-to").value=localDate(today);
    fillProfile();renderPrices();await loadKeys();await poll();if(!quitting)pollTimer=setInterval(poll,2500);
    refreshCodex().catch(error=>$("codex-status").textContent=error.message);
}

function selectProfile(id) {
    updateDraft();
    currentId=id; config.selected=id; fillProfile(); edited();
    const instances=status.instances || [];
    status={...(instances.find(x=>x.profile_id===id) || {}),instances};
    renderStatus(); poll();
}
function nextPort(start) {
    const used=new Set(config.profiles.map(p=>{
        if(p.upstream_url){try{return Number(new URL(p.upstream_url).port);}catch{}}
        return Number(flagValue(p.argv,["--port"]));
    }));
    while(used.has(start))start++;
    return start;
}
function publicNames(p) {
    return p.api_models?.length?p.api_models:flagValue(p.argv,["--alias","-a"]).split(",").filter(Boolean);
}
function renderDeployment() {
    if(!lastDeployment)return;
    const field=$("deployment-result");field.hidden=false;
    field.className="notice"+(Object.keys(lastDeployment.errors).length?" error":"");
    field.textContent=Object.entries(lastDeployment.results).map(([id,initial])=>{
        const state=status.instances?.find(x=>x.profile_id===id)?.state || initial;
        return (config.profiles.find(p=>p.id===id)?.name || id)+": "+(labels[state] || state);
    }).concat(Object.entries(lastDeployment.errors).map(([id,error])=>(config.profiles.find(p=>p.id===id)?.name || id)+": "+error)).join("; ");
}
function renderInstances() {
    const instances=status.instances || [];
    $("running-count").textContent=instances.filter(x=>x.running && x.state!=="exited").length+" \u4e2a\u670d\u52a1\u5df2\u8fde\u63a5 / \u542f\u52a8";
    $("instances").innerHTML=instances.map(x=>'<article class="instance-card '+(x.profile_id===currentId?'current':'')+'"><h3>'+esc(x.name)+'<span class="status '+esc(x.state)+'">'+esc(labels[x.state] || x.state)+'</span></h3><p>'+esc((x.api_models || []).join(", ") || "\u5c1a\u672a\u8bbe\u7f6e API \u6a21\u578b\u540d")+'</p><p>'+esc(x.target?.url || "\u672a\u542f\u52a8")+(x.pid?' \xb7 PID '+x.pid:'')+'</p><div class="instance-actions"><button class="text-button" data-inspect="'+esc(x.profile_id)+'">\u67e5\u770b\u76d1\u63a7\u4e0e\u65e5\u5fd7</button></div></article>').join("");
}
$("instances").addEventListener("click",event=>{
    const button=event.target.closest("[data-inspect]");
    if(button){try{selectProfile(button.dataset.inspect);}catch(e){toast(e.message,true);}}
});
$("role-main").addEventListener("change",()=>{
    try {updateDraft();config.default_profile=$("role-main").value;edited();renderRoles();}
    catch(error){$("role-main").value=config.default_profile;toast(error.message,true);}
});
for(const actionName of ["start-deployment","stop-deployment"]) action(actionName,async()=>{
    if(dirty)await save();
    const result=await request("/admin/"+actionName,{});
    lastDeployment=result;renderDeployment();
    await poll();
});
action("create-workers",async()=>{
    updateDraft();
    const main=config.profiles.find(p=>p.id===config.default_profile), count=Number($("worker-count").value), first=$("worker-first-path").value.trim(), second=$("worker-second-path").value.trim();
    if(!first || (count===2 && !second))throw new Error("\u8bf7\u586b\u5199\u5b50\u4ee3\u7406\u6a21\u578b\u7684 GGUF \u8def\u5f84\u3002");
    const ids=[];
    for(let i=0;i<count;i++){
        const base=count===1?"t10-worker":"t10-worker-"+(i+1);
        const used=new Set(config.profiles.flatMap(publicNames));let alias=base,n=2;while(used.has(alias))alias=base+"-"+n++;
        const id=crypto.randomUUID(),port=nextPort(9001),parallel=count===1?2:1,context=count===1?65536:i===0?32768:16384;
        const env={};if(main.env?.PATH)env.PATH=main.env.PATH;
        config.profiles.push({id,name:count===1?"T10 \u5171\u4eab\u5b50\u6a21\u578b":"T10 \u5b50\u6a21\u578b "+(i+1),binary:main.binary,cwd:main.cwd,env,api_models:[alias],upstream_model:"",upstream_url:"",upstream_key:"",monitor_model:"",argv:["--model",i===0?first:second,"--host","127.0.0.1","--port",String(port),"--alias",alias,"--device","CUDA2","--split-mode","none","--gpu-layers","all","--ctx-size",String(context),"--parallel",String(parallel),"--cache-type-k","q8_0","--cache-type-v","q8_0","--flash-attn","on","--ubatch-size","128","--cache-ram","0","--jinja","--metrics","--slots"]});
        ids.push(id);
    }
    config.agents ||= {};config.agent_options ||= {};
    for(const id of ids){let n=1;while(Object.hasOwn(config.agents,"worker"+n))n++;const role="worker"+n;config.agents[role]=id;config.agent_options[role]={description:"",prompt:"",read_only:false};}
    currentId=ids[0];fillProfile();edited();
    toast("\u5df2\u521b\u5efa\u5b50\u4ee3\u7406\u8349\u7a3f\u3002\u8bf7\u786e\u8ba4\u4e3b\u6a21\u578b\u4ec5\u4f7f\u7528 CUDA0\u3001CUDA1\uff0c\u7136\u540e\u4fdd\u5b58\u5e76\u542f\u52a8\u7ec4\u5408\u3002");
});
action("export-opencode",async()=>{
    await save();
    const data=await request("/admin/opencode"),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}));
    const link=document.createElement("a");link.href=url;link.download="opencode-llamadesk.json";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    toast("\u5df2\u5bfc\u51fa\u6a21\u578b\u3001\u89d2\u8272\u548c MCP \u5de5\u5177\u3002\u8bbe\u7f6e LLAMA_DESK_API_KEY \u4e0e\u5177\u6709\u5b50\u4ee3\u7406\u63a7\u5236\u6743\u9650\u7684 LLAMA_DESK_WORKER_KEY\uff0c\u7136\u540e\u5408\u5e76\u5230 OpenCode\u3002");
});

async function loadOpenCodeStatus() {
    renderOpenCodeStatus(await request("/admin/opencode/status"));
}
function renderOpenCodeStatus(value) {
    if (value.error) {$("opencode-status").textContent=value.error;return;}
    $("opencode-status").textContent=(value.applied?"\u5df2\u5e94\u7528\uff1a":"\u914d\u7f6e\u6587\u4ef6\uff1a")+value.config_path+(value.backup_path?"\uff1b\u539f\u59cb\u5907\u4efd\uff1a"+value.backup_path:"");
    const follow=value.follow;
    if (!follow || follow.state==="disabled") return;
    $("opencode-status").textContent+="\uff1b\u672c\u5730\u4e3b\u4f1a\u8bdd\u81ea\u52a8\u8ddf\u968f\uff1a"+(follow.state==="synced"?"\u5df2\u540c\u6b65 "+follow.model+"\uff0c\u672c\u6b21\u542f\u52a8\u7d2f\u8ba1\u5207\u6362 "+follow.updated+" \u4e2a\u4f1a\u8bdd":follow.state==="reloading"?"\u6b63\u5728\u91cd\u8f7d OpenCode \u914d\u7f6e":follow.state==="error"?"\u540c\u6b65\u5931\u8d25\uff0c\u5c06\u81ea\u52a8\u91cd\u8bd5\uff1a"+follow.error:follow.reason==="model-not-ready"?"\u7b49\u5f85\u9ed8\u8ba4\u6a21\u578b\u5c31\u7eea":"\u7b49\u5f85 OpenCode \u670d\u52a1");
}
action("apply-opencode",async()=>{
    if(dirty)await save();
    await request("/admin/opencode/apply",{});
    await loadOpenCodeStatus();
    toast("OpenCode \u914d\u7f6e\u5df2\u5e94\u7528\u5e76\u5907\u4efd\u3002\u73b0\u6709\u672c\u5730\u4e3b\u4f1a\u8bdd\u4f1a\u81ea\u52a8\u8ddf\u968f\u9ed8\u8ba4\u6a21\u578b\uff0c\u8be6\u60c5\u89c1\u540c\u6b65\u72b6\u6001\u3002");
});
action("restore-opencode",async()=>{
    const value=await request("/admin/opencode/restore",{});
    await loadOpenCodeStatus();
    toast(value.restored?"\u5df2\u8fd8\u539f OpenCode \u539f\u59cb\u8bbe\u7f6e\uff0c\u5e76\u64a4\u9500\u4e13\u7528\u5bc6\u94a5\u3002\u8bf7\u91cd\u65b0\u52a0\u8f7d\u6216\u91cd\u542f OpenCode\u3002":"\u6ca1\u6709\u5f85\u8fd8\u539f\u7684 OpenCode \u914d\u7f6e\u3002");
});

function workerCapacity(p) {
    if (!p) return {count:0,context:0};
    const slots=status.instances?.find(x=>x.profile_id===p.id)?.slots || [];
    const parallel=Number(flagValue(p.argv,["--parallel","-np"]) || p.env?.LLAMA_ARG_N_PARALLEL);
    const count=p.backend==="strata"?1:parallel>0?parallel:slots.length;
    const pool=Number(flagValue(p.argv,p.backend==="strata"?["--max-context"]:["--ctx-size","-c"]) || p.env?.LLAMA_ARG_CTX_SIZE);
    const limit=p.backend==="strata"?0:Number(flagValue(p.argv,["--kv-unified-per-slot"]) || p.env?.LLAMA_ARG_KV_UNIFIED_PER_SLOT);
    return {count,context:limit || (count?Math.floor(pool/count):0) || slots[0]?.n_ctx || 0};
}
function setWorkerContext(role, value) {
    const context=Number(value), id=config.agents[role];
    if (!id || id===config.default_profile) throw new Error("\u8bf7\u7ed1\u5b9a\u72ec\u7acb\u5b50\u6a21\u578b\u670d\u52a1\u3002");
    if (!Number.isSafeInteger(context) || context<256 || context%256) throw new Error("\u6bcf\u8def\u4e0a\u4e0b\u6587\u5fc5\u987b\u662f\u4e0d\u5c0f\u4e8e 256 \u7684 256 \u6574\u6570\u500d\u3002");
    const p=config.profiles.find(x=>x.id===id), {count}=workerCapacity(p), pool=context*count;
    if (!Number.isSafeInteger(count) || count<1) throw new Error("\u8bf7\u5148\u5728\u5b50\u6a21\u578b\u53c2\u6570\u4e2d\u8bbe\u7f6e\u5e76\u53d1\u69fd\u4f4d\u6570\uff0c\u6216\u542f\u52a8\u670d\u52a1\u8bfb\u53d6\u5b9e\u9645\u69fd\u4f4d\u3002");
    if (!Number.isSafeInteger(pool) || pool>2147483392) throw new Error("\u603b\u4e0a\u4e0b\u6587\u8d85\u8fc7\u5f15\u64ce\u53c2\u6570\u8303\u56f4\u3002");
    const settings=validateOpenCodeSettings({...defaultOpenCodeSettings(p),...p.opencode,main_context:context});
    let args=p.argv;
    if (p.backend==="strata") args=replaceFlag(args,["--max-context"],"--max-context",[String(context)]);
    else {
        args=replaceFlag(args,["--parallel","-np"],"--parallel",[String(count)]);
        args=replaceFlag(args,["--ctx-size","-c"],"--ctx-size",[String(pool)]);
        if (Number(flagValue(args,["--kv-unified-per-slot"]) || p.env?.LLAMA_ARG_KV_UNIFIED_PER_SLOT)>0) args=replaceFlag(args,["--kv-unified-per-slot"],"--kv-unified-per-slot",[String(context)]);
    }
    p.argv=args; p.opencode=settings;
    if (id===currentId) {
        $("argv").value=JSON.stringify(args,null,2);
        fillOpenCodeSettings(settings); preview();
    }
}
function renderRoles() {
    const choices='<option value="">\u4e0d\u542f\u7528</option>'+config.profiles.map(p=>'<option value="'+esc(p.id)+'">'+esc(p.name)+'</option>').join("");
    $("worker-roles").innerHTML=Object.entries(config.agents || {}).map(([role,id])=>{
        const settings=config.agent_options?.[role] || {};
        return '<article class="worker-role" data-role-row="'+esc(role)+'"><div class="panel-title"><h3>'+esc(role)+'</h3><button class="text-button" data-remove-role="'+esc(role)+'">\u5220\u9664\u89d2\u8272</button></div><div class="role-fields"><label>\u6a21\u578b\u670d\u52a1<select data-role-profile="'+esc(role)+'">'+choices+'</select></label><label>\u89d2\u8272\u8bf4\u660e<input data-role-description="'+esc(role)+'" value="'+esc(settings.description || '')+'"></label></div><label class="checkbox"><input type="checkbox" data-role-readonly="'+esc(role)+'"'+(settings.read_only?' checked':'')+'>\u53ea\u8bfb\u89d2\u8272</label><details><summary>\u89d2\u8272\u63d0\u793a\u8bcd\uff08\u53ef\u9009\uff09</summary><textarea rows="3" data-role-prompt="'+esc(role)+'">'+esc(settings.prompt || '')+'</textarea></details><div class="worker-actions">'+[["start","\u542f\u52a8"],["stop","\u5173\u95ed"],["restart","\u91cd\u542f"]].map(([action,label])=>'<button class="button secondary" data-worker-role="'+esc(role)+'" data-worker-action="'+action+'">'+label+'</button>').join('')+'</div><p class="muted" data-worker-status="'+esc(role)+'"></p></article>';
    }).join('') || '<div class="empty">\u6dfb\u52a0\u89d2\u8272\u5e76\u7ed1\u5b9a\u6a21\u578b\u3002\u89d2\u8272\u540d\u79f0\u548c\u6570\u91cf\u7531\u4f60\u51b3\u5b9a\u3002</div>';
    $("worker-roles").querySelectorAll("[data-role-profile]").forEach(el=>el.value=config.agents[el.dataset.roleProfile]);
    $("worker-roles").querySelectorAll("[data-role-row]").forEach(row=>{
        const id=config.agents[row.dataset.roleRow];
        if (!id || id===config.default_profile) return;
        row.querySelector(".role-fields").insertAdjacentHTML("beforeend",'<label>\u6bcf\u8def\u4e0a\u4e0b\u6587\uff08token\uff09<input data-worker-context type="number" min="256" step="256"></label><button class="button secondary" data-save-worker-context>\u4fdd\u5b58\u4e0a\u4e0b\u6587</button><p class="muted" data-worker-capacity></p>');
    });
    updateWorkerControls();
}
function updateWorkerControls() {
    $("worker-roles").querySelectorAll("[data-role-row]").forEach(row=>{
        const role=row.dataset.roleRow, state=workerStates.find(x=>x.role===role && x.profile===config.agents[role]);
        const mainBound=config.agents[role]===config.default_profile;
        const input=row.querySelector("[data-worker-context]"), p=config.profiles.find(x=>x.id===config.agents[role]);
        if (input) {
            const {count,context}=workerCapacity(p), active=status.instances?.find(x=>x.profile_id===p.id)?.active;
            if (!input.dataset.edited) input.value=context || "";
            const live=active?workerCapacity(active).context:0, shown=Number(input.value) || 0;
            row.querySelector("[data-worker-capacity]").textContent=(input.dataset.edited?"\u5f85\u4fdd\u5b58\uff1a":"")+(count?number(count)+" \u8def\u5e76\u53d1\uff0c\u603b\u4e0a\u4e0b\u6587 "+number(count*shown)+" token\u3002":"\u9700\u5148\u786e\u5b9a\u5e76\u53d1\u69fd\u4f4d\u6570\u3002")+(live && live!==shown?" \u8fd0\u884c\u4e2d\u6bcf\u8def "+number(live)+" token\uff0c\u4fdd\u5b58\u5e76\u91cd\u542f\u540e\u751f\u6548\u3002":"")+" \u5171\u7528\u6b64\u670d\u52a1\u7684\u89d2\u8272\u5171\u4eab\u8be5\u8bbe\u7f6e\u3002";
        }
        row.querySelectorAll("[data-worker-action]").forEach(button=>button.disabled=mainBound || !state?.["can_"+button.dataset.workerAction]);
        const text=mainBound?"\u7ed1\u5b9a\u7684\u662f\u4e3b\u6a21\u578b\uff0c\u4e0d\u80fd\u901a\u8fc7\u5b50\u4ee3\u7406\u63a7\u5236\u64cd\u4f5c\u3002":!state?"\u4fdd\u5b58\u89d2\u8272\u914d\u7f6e\u540e\u53ef\u64cd\u4f5c\u3002":(labels[state.state] || state.state)+(state.shared_roles.length>1?"\uff1b\u5171\u4eab\u89d2\u8272\uff1a"+state.shared_roles.join(", "):"")+(state.reason?"\uff1b"+state.reason:"");
        row.querySelector("[data-worker-status]").textContent=text;
    });
}
action("add-role",()=>{
    updateDraft();
    const role=$("new-role-name").value.trim();
    if(!/^[\p{L}\p{N}_.-]{1,64}$/u.test(role))throw new Error("\u89d2\u8272\u540d\u8bf7\u4f7f\u7528 1-64 \u4e2a\u6587\u5b57\u3001\u6570\u5b57\u3001\u4e0b\u5212\u7ebf\u3001\u70b9\u6216\u8fde\u5b57\u7b26\u3002");
    config.agents ||= {};config.agent_options ||= {};
    if(Object.hasOwn(config.agents,role))throw new Error("\u89d2\u8272\u540d\u5df2\u5b58\u5728\u3002");
    config.agents={...config.agents,[role]:""};config.agent_options={...config.agent_options,[role]:{description:"",prompt:"",read_only:false}};
    $("new-role-name").value="";renderRoles();edited();
});
$("worker-roles").addEventListener("input",event=>{
    const el=event.target;
    if (el.hasAttribute("data-worker-context")) {
        const id=config.agents[el.closest("[data-role-row]").dataset.roleRow];
        $("worker-roles").querySelectorAll("[data-worker-context]").forEach(input=>{
            if (config.agents[input.closest("[data-role-row]").dataset.roleRow]===id) {input.value=el.value;input.dataset.edited="true";}
        });
        edited();updateWorkerControls();
    }
    const role=el.dataset.roleDescription || el.dataset.rolePrompt;
    if(role){config.agent_options ||= {};if(!Object.hasOwn(config.agent_options,role))config.agent_options={...config.agent_options,[role]:{}};config.agent_options[role][el.dataset.roleDescription?"description":"prompt"]=el.value;edited();}
});
$("worker-roles").addEventListener("change",event=>{
    const el=event.target;
    if(el.dataset.roleProfile){
        try {updateDraft();config.agents[el.dataset.roleProfile]=el.value;edited();renderRoles();}
        catch(error){el.value=config.agents[el.dataset.roleProfile];toast(error.message,true);}
    }
    if(el.dataset.roleReadonly){config.agent_options ||= {};if(!Object.hasOwn(config.agent_options,el.dataset.roleReadonly))config.agent_options={...config.agent_options,[el.dataset.roleReadonly]:{}};config.agent_options[el.dataset.roleReadonly].read_only=el.checked;edited();}
});
$("worker-roles").addEventListener("click",async event=>{
    const contextButton=event.target.closest("[data-save-worker-context]");
    if (contextButton) {
        contextButton.disabled=true;
        try {
            const input=contextButton.closest("[data-role-row]").querySelector("[data-worker-context]");
            input.dataset.edited="true";
            await save();
            toast("\u4e0a\u4e0b\u6587\u5df2\u4fdd\u5b58\uff0c\u91cd\u542f\u8be5\u5b50\u6a21\u578b\u540e\u751f\u6548\uff1b\u4f7f\u7528 OpenCode \u65f6\u518d\u70b9\u51fb\u4e00\u952e\u914d\u7f6e\u540c\u6b65\u3002");
        } catch(error) {toast(error.message,true);}
        finally {contextButton.disabled=false;}
        return;
    }
    const remove=event.target.closest("[data-remove-role]");
    if(remove){
        try {updateDraft();delete config.agents[remove.dataset.removeRole];delete (config.agent_options || {})[remove.dataset.removeRole];renderRoles();edited();}
        catch(error){toast(error.message,true);}
        return;
    }
    const button=event.target.closest("[data-worker-action]");
    if(!button)return;
    button.disabled=true;
    try{
        if(dirty)await save();
        const value=await request("/admin/workers/control",{role:button.dataset.workerRole,action:button.dataset.workerAction});
        toast(value.detached?"\u5df2\u65ad\u5f00\u8fde\u63a5\uff1b\u5916\u90e8\u670d\u52a1\u4ecd\u5728\u8fd0\u884c\u3002":value.affected_roles.join(", ")+": "+(labels[value.state] || value.state));
        workerStates=(await request("/admin/workers")).workers;updateWorkerControls();await poll();
    }catch(error){toast(error.message,true);updateWorkerControls();}
});

init().then(loadOpenCodeStatus).catch(error=>toast(error.message,true));
