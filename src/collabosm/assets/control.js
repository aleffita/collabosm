"use strict";
const uiRevision = document.querySelector?.('meta[name="collabosm-ui"]')?.content;
let needsReload = false;
const panelParams = new URLSearchParams(location.search);
const panelView = panelParams.get("panel");
const initialPanel = ["session", "history", "keys", "settings"].includes(panelView) ? panelView : null;
const resumeRoom = /^[a-f0-9-]{36}$/i.test(panelParams.get("room")) ? panelParams.get("room") : null;
const liveId = !initialPanel && location.pathname === "/" ? panelParams.get("live") : null;
let sharedThread = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(liveId) ? liveId : null;
const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const num = (n, d = 1) =>
  Number.isFinite(Number(n)) && n !== null
    ? Number(n).toLocaleString("pt-BR", {
        maximumFractionDigits: d,
        minimumFractionDigits: d,
      })
    : "—";
const time = (n) =>
  n
    ? new Date(n * 1000).toLocaleTimeString("pt-BR", {
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";
const duration = (n) => {
  n = Math.max(0, Math.floor(n || 0));
  return `${Math.floor(n / 3600)
    .toString()
    .padStart(2, "0")}:${Math.floor((n / 60) % 60)
    .toString()
    .padStart(2, "0")}:${(n % 60).toString().padStart(2, "0")}`;
};
const steps = [
  ["Modelo", "Pesos e runtime"],
  ["Hardware", "GPU e alocação"],
  ["Memória", "Contexto e execução"],
  ["Controle", "As suas preferências"],
  ["Revisão", "Tudo antes de iniciar"],
];
const phases = [
  ["requesting", "Alocação", "Identidade criada pela CLI do Colab."],
  ["uploading", "Sincronização", "Só os arquivos diferentes são enviados."],
  [
    "bootstrapping",
    "Ambiente e artefatos",
    "Runtime verificado e pesos na revisão fixada.",
  ],
  ["loading", "Carregamento", "Distribuição entre GPU, RAM e disco."],
  ["gateway", "Conexão local", "SSH multiplexado e autenticação do gateway."],
  ["ready", "Pronto para conversar", "Modelo acessível pelo endereço local."],
];
let state = null,
  offline = false,
  busy = false,
  step = 0,
  view = "setup",
  review = null,
  publicKeys = null;
let cfg;
try {
  cfg = JSON.parse(localStorage.getItem("collabosm.workspace.v2") || "null");
} catch {
  cfg = null;
}
cfg ||= {};
cfg.specTokens ??= 1;
const save = () =>
  localStorage.setItem("collabosm.workspace.v2", JSON.stringify(cfg));
const recipes = () => (state?.recipes || []).filter((r) => r.runnable);
const recipe = () => recipes().find((r) => r.id === cfg.recipe);
const model = () => state?.models.find((m) => m.id === cfg.model);
const profile = () => model()?.wizard_profile;
const isVllm = () => profile() === "orca-vllm";
const isBasalt = () => profile() === "orca-basalt";
const isStrata = () =>
  profile() === "orca-gguf" && cfg.runtimeBackend === "strata-qwen4";
const pair = () =>
  recipe()?.gpu === cfg.gpu && recipe()?.model_id === cfg.model;
const contextOf = (env) =>
  Number(
    env.BASALT_CONTEXT ||
      env.LLAMA_CONTEXT ||
      env.VLLM_CONTEXT ||
      env.STRATA_CONTEXT ||
      env.CACHE_SIZE ||
      env.MAYA_CONTEXT,
  ) || null;
const contextLabel = (value) =>
  value ? `${num(value, 0)} tokens` : "Conforme o runtime";
const gpuSupported = (g) =>
  !state.accelerators ||
  state.accelerators.includes(g.accelerator) ||
  g.id === allocatedGpu();
const replacementEndpoint = () =>
  allocatedGpu() && allocatedGpu() !== cfg.gpu
    ? state.allocation.endpoint
    : null;
const isActive = () =>
  !!state &&
  ([
    "requesting",
    "uploading",
    "bootstrapping",
    "loading",
    "stopping",
    "ready",
    "attached",
  ].includes(state.stage) ||
    !!state.allocation);
const live = () => state && ["ready", "attached"].includes(state.stage);
const base = () => `${location.origin}/v1`;
const badge = (text, kind = "") =>
  `<span class="chip ${kind}">${esc(text)}</span>`;
const setting = (title, description, input) =>
  `<div class="setting-row"><div class="setting-copy"><b>${title}</b><p>${description}</p></div>${input}</div>`;
const field = (key, label, options) =>
  `<select class="field" aria-label="${label}" data-setting="${key}">${options.map(([v, t]) => `<option value="${v}" ${String(cfg[key]) === String(v) ? "selected" : ""}>${t}</option>`).join("")}</select>`;
const input = (key, label, min, max, step = 1) =>
  `<input class="field number" type="number" aria-label="${label}" data-setting="${key}" min="${min}" ${max == null ? "" : `max="${max}"`} step="${step}" value="${cfg[key] ?? ""}">`;
const allocatedGpu = () =>
  state?.recipes.find((r) => r.id === state?.allocation?.recipe)?.gpu;
function useRecipe(r, runtime = {}) {
  const env = { ...r.env, ...runtime };
  const argv = `${env.VLLM_EXTRA_ARGV || ""} ${env.VLLM_EXTRA_ARGS || ""}`;
  const llama = env.LLAMA_ENGINE_ARGS || "";
  const argNumber = (flag, fallback) =>
    Number(
      llama.match(new RegExp(`(?:^|\\s)${flag}\\s+(\\d+)`))?.[1] ?? fallback,
    );
  const memoryProfile = argv.includes("HiSparseConnector")
    ? "hisparse"
    : env.VLLM_KV_DTYPE === "nvfp4"
      ? "nvfp4"
      : "device";
  let engram = {},
    limits = {},
    spec = {};
  try {
    engram = JSON.parse(env.VLLM_ENGRAM_CONFIG || "{}");
    limits = JSON.parse(env.VLLM_LIMIT_MM || "{}");
    spec = JSON.parse(env.VLLM_SPEC_CONFIG || "{}");
  } catch {
    /* Defaults apply to older profiles. */
  }
  const imageLimit = limits.image?.count ?? limits.image;
  cfg = {
    model: r.model_id,
    gpu: r.gpu,
    recipe: r.id,
    context: contextOf(env) ?? r.native_ctx,
    diskCacheMiB: Number(env.BASALT_DISK_CACHE_MIB || 0),
    cpuLayers: argNumber("--n-cpu-moe", 0),
    kv: env.LLAMA_KV || env.VLLM_KV_DTYPE || "auto",
    kvLocation: /(?:^|\s)-nkvo(?:\s|$)/.test(llama) ? "ram" : "vram",
    drafting: env.LLAMA_DRAFTING || env.VLLM_DRAFTING || "off",
    specTokens: Number(spec?.num_speculative_tokens ?? 1),
    vision:
      env.LLAMA_VISION || (r.vision && imageLimit !== 0 ? "gpu" : "none"),
    imageLimit: imageLimit > 0 ? imageLimit : undefined,
    ubatch: argNumber("-ub", 512),
    threads: argNumber("-t", 0),
    expertCache: argNumber("--moe-cache-mib", 0),
    cpuOffload: Number(argv.match(/--cpu-offload-gb[",\s]+(\d+(?:\.\d+)?)/)?.[1] ?? 0),
    memoryProfile,
    pleStorage: engram.cpu_offload ? "ram" : "disk",
    hostPool: Number(argv.match(/host_pool_gib[\\":\s]+(\d+(?:\.\d+)?)/)?.[1] ?? 12),
    runtimeBackend: env.ENGINE === "strata-qwen4" ? "strata-qwen4" : "llamacpp",
    maxSeqs: Number(env.VLLM_MAX_NUM_SEQS || env.LLAMA_PARALLEL || 1),
    maxBatch: Number(env.VLLM_MAX_BATCHED_TOKENS || 2048),
    gpuMemUtil: Number(env.VLLM_GPU_MEM_UTIL || 0.92),
    kvLayout: env.VLLM_KV_CACHE_LAYOUT || "auto",
  };
  save();
  review = null;
}
function chooseModel(id) {
  const candidates = recipes().filter((r) => r.model_id === id);
  const candidate = candidates.find((r) => r.gpu === cfg.gpu);
  if (candidate) useRecipe(candidate);
  else if (candidates.length) {
    cfg.model = id;
    cfg.recipe = null;
    review = null;
    save();
  }
}
function overrides() {
  const r = recipe();
  if (!profile() || isBasalt()) {
    const settings = Number(cfg.context) === (contextOf(r.env) ?? r.native_ctx)
      ? {}
      : { context: Number(cfg.context) };
    const diskCacheMiB = Number(cfg.diskCacheMiB || 0);
    if (isBasalt() && diskCacheMiB !== Number(r.env.BASALT_DISK_CACHE_MIB || 0))
      settings.disk_cache_mib = diskCacheMiB;
    return settings;
  }
  const common = {
    context: Number(cfg.context),
    drafting: cfg.drafting,
    vision: cfg.vision,
    kv: cfg.kv,
  };
  if (isStrata()) {
    return {
      context: common.context,
      runtime_backend: "strata-qwen4",
      drafting: cfg.drafting,
      vision: "cpu",
      parallel_slots: 1,
    };
  }
  return isVllm()
    ? {
        ...common,
        ...(cfg.vision === "gpu" && cfg.imageLimit != null ? { image_limit: cfg.imageLimit } : {}),
        cpu_offload_gb: Number(cfg.cpuOffload),
        memory_profile: cfg.memoryProfile,
        ple_storage: cfg.pleStorage,
        hisparse_host_gib: Number(cfg.hostPool),
        ...(cfg.drafting !== "off" ? { spec_tokens: Number(cfg.specTokens ?? 1) } : {}),
        max_num_seqs: Number(cfg.maxSeqs),
        max_batched_tokens: Number(cfg.maxBatch),
        gpu_mem_util: cfg.gpuMemUtil ?? Number(r.env.VLLM_GPU_MEM_UTIL || 0.92),
        kv_layout: cfg.kvLayout || "auto",
        indexer_workspace_mb: 64,
        expandable_segments: true,
      }
    : {
        ...common,
        runtime_backend: cfg.runtimeBackend,
        engine_source: "release",
        parallel_slots: Number(cfg.maxSeqs),
        moe_offload_layers: Number(cfg.cpuLayers),
        kv_offload: cfg.kvLocation,
        moe_cache_mib: Number(cfg.expertCache),
        load_mode: "mmap",
        threads: Number(cfg.threads),
        ubatch: Number(cfg.ubatch),
      };
}
function rail() {
  return `<aside class="rail"><div class="rail-kicker">${state?.allocation ? "RECONFIGURAR RUNTIME" : "NOVA SESSÃO"}</div>${steps.map(([title, caption], i) => `<button class="rail-step ${step === i ? "active" : i < step ? "done" : ""}" data-action="step" data-step="${i}" aria-current="${step === i ? "step" : "false"}" ${i >= 2 && !pair() ? "disabled" : ""}><span class="step-index">${i + 1}</span><span><b>${title}</b><small>${caption}</small></span></button>`).join("")}<div class="rail-note">Seu harness continua no mesmo endereço.<br><strong>${esc(base())}</strong></div></aside>`;
}
function cards() {
  const catalog = state.gpus.filter(gpuSupported);
  return catalog.concat(
    (state.accelerators || [])
      .filter(
        (accelerator) => !catalog.some((g) => g.accelerator === accelerator),
      )
      .map((accelerator) => ({
        id: accelerator,
        accelerator,
        card: accelerator,
      })),
  );
}
function modelPicker(gpu) {
  const models = state.models.filter((m) =>
    recipes().some((r) => r.model_id === m.id),
  );
  const hardware = new Set(cards().map((g) => g.id));
  const choices = (rows) =>
    rows
      .map((m) => {
        const available = recipes().filter(
          (r) => r.model_id === m.id && hardware.has(r.gpu),
        );
        const compatible = available.find((r) => r.gpu === gpu?.id);
        const sample = compatible || available[0];
        return `<button class="option ${m.id === cfg.model ? "selected" : ""}" data-action="model" data-value="${esc(m.id)}" aria-pressed="${m.id === cfg.model}" ${!available.length ? "disabled" : ""}>
      <span class="format">${esc(sample?.engine || m.engine)} · ${esc(m.short)}</span><h3>${esc(m.name)}</h3><p>${esc(m.params)} · ${contextLabel(m.native_ctx)} nativos</p>
      <footer><span>${compatible ? `Compatível com ${esc(gpu.card)}` : available.length ? `${available.length} opção(ões) de GPU` : "Sem perfil para a CLI atual"}</span><span class="choice-dot"></span></footer></button>`;
      })
      .join("");
  const featured = models.filter((m) => m.wizard_profile);
  const others = models.filter((m) => !m.wizard_profile);
  return `<h1>Escolha seu modelo</h1><p class="intro">Gwen em destaque. O catálogo mostra as combinações que podem ser iniciadas pelo Colab.</p>
    <div class="option-grid">${choices(featured)}</div>
    ${others.length ? `<details ${model() && !profile() ? "open" : ""}><summary>Mais modelos · ${others.length}</summary><div class="option-grid" style="margin-top:16px">${choices(others)}</div></details>` : ""}`;
}
function hardwarePicker(gpu) {
  return `<h1>Escolha sua GPU</h1><p class="intro">${esc(model()?.name)} · ${esc(model()?.short)}</p>
    <div class="option-grid hardware-grid">${cards()
      .map((g) => {
        const candidates = recipes().filter((r) => r.gpu === g.id);
        const selected = g.id === cfg.gpu;
        const r = candidates.find((row) => row.model_id === cfg.model);
        const rate =
          r?.cu_per_hour ?? candidates[0]?.cu_per_hour ?? g.cu_per_hour;
        const specs = [
          g.vram_gb != null ? `${num(g.vram_gb, 0)} GB VRAM` : null,
          g.ram_gb != null ? `${num(g.ram_gb, 0)} GB RAM` : null,
          rate != null ? `${num(rate, 2)} CU/h` : "Taxa após alocar",
        ];
        return `<button class="option ${selected ? "selected" : ""}" data-action="gpu" data-value="${esc(g.id)}" aria-pressed="${selected}">
        <span class="format">${g.id === allocatedGpu() ? "VM ATUAL" : esc(g.accelerator)}</span><h3>${esc(g.card)}</h3><p>${specs.filter(Boolean).join(" · ")}</p>
        <footer><span>${r ? (r.rate_observation ? "Taxa observada" : "Perfil compatível") : candidates.length ? "Escolha outro modelo" : "Perfil de inferência pendente"}</span><span class="choice-dot"></span></footer></button>`;
      })
      .join("")}</div>
    ${gpu && !pair() ? `<div class="notice warn">${esc(gpu.card)} ainda não tem um perfil para este modelo. <button class="quiet" data-action="step" data-step="0">Ver modelos do catálogo</button></div>` : ""}
    <p class="intro" style="font-size:12px">O Colab confirma a disponibilidade por conta ao solicitar a alocação.</p>`;
}
function wizard() {
  const r = recipe();
  if (!state.models?.length)
    return `<div class="empty">Carregando o catálogo de modelos…</div>`;
  const g = cards().find((x) => x.id === cfg.gpu);
  const replacing = !!replacementEndpoint();
  let body = "";
  if (step === 0) body = modelPicker(g);
  if (step === 1) body = hardwarePicker(g);
  if (step === 2 && !profile()) {
    body = `<h1>Configure o runtime</h1><p class="intro">${esc(r.model)} · ${esc(r.engine)} · ${esc(r.short)}</p>
      <div class="settings">${setting("Janela de contexto", "O valor efetivo será conferido na revisão antes de iniciar.", input("context", "Tokens de contexto", 4096, Math.max(r.native_ctx || 0, cfg.context || 0)))}</div>
      <details><summary>Configuração do catálogo</summary><pre class="log">${esc(JSON.stringify(r.env, null, 2))}</pre></details>`;
  }
  if (step === 2 && isBasalt())
    body = `<h1>Configure o Basalt</h1><p class="intro">Orca Mix-33G · DFlash2 · visão multimodal</p><div class="settings">${setting("Janela de contexto", "Limite em tokens por conversa. O runtime aplica a janela na próxima inicialização.", input("context", "Tokens de contexto", 4096, r.native_ctx))}${setting("Conversas simultâneas", "O pool KV compartilhado admite pedidos conforme o espaço disponível.", badge("Até 4 conversas"))}${setting("Engram", "A tabela permanece residente durante a leitura do contexto.", badge("RAM"))}${setting("Cache no disco da VM", "Guarda históricos para retomar conversas depois de liberar VRAM. Use zero para desativar.", input("diskCacheMiB", "Cache em disco (MiB)", 0, 1048576))}${setting("Admissão durante prefill", "O runtime pode pausar uma leitura longa para atender um pedido curto.", badge("K8V5"))}</div>`;
  if (step === 2 && profile() && !isBasalt())
    body = `<div class="eyebrow">CONTEXTO SEM ABRIR MÃO DO MODELO</div><h1>Configure o contexto</h1><div class="window"><b>${new Intl.NumberFormat("pt-BR", { notation: "compact", maximumFractionDigits: 1 }).format(cfg.context)}</b><span>${contextLabel(cfg.context)}<br>de contexto configurado</span></div><div class="memory-plan"><div><span>VRAM</span><p>Trabalho ativo e cache quente</p><strong>GPU</strong></div><div><span>RAM</span><p>${isVllm() ? "Pesos com offload e tabelas do modelo" : "Experts e KV fora da VRAM"}</p><strong>Host</strong></div><div><span>DISCO</span><p>Pesos persistidos e ${isVllm() ? "cache de artefatos" : "Engram sob demanda"}</p><strong>SSD / mmap</strong></div></div><div class="settings">${
      isVllm()
        ? setting(
            "Estratégia de memória",
            "O runtime informa a capacidade efetiva depois de carregar o modelo.",
            field("memoryProfile", "Estratégia de memória", [
              ["nvfp4", "KV compacto na GPU"],
              ["hisparse", "KV ativo na RAM · HiSparse"],
              ["device", "FP8 na GPU"],
            ]),
          ) +
          setting(
            "Pesos em RAM",
            "Offload de pesos para liberar VRAM para o contexto.",
            input("cpuOffload", "Offload em GB", 0, 48, 0.25),
          ) +
          `<p class="muted">Uma conversa ou várias usam o mesmo runtime. O escalonador agrupa os pedidos e enfileira o excesso quando o pool está ocupado.</p>`
        : setting(
            "Runtime",
            "Strata é uma opção experimental para o mesmo Orca Mix-33G.",
            field("runtimeBackend", "Runtime GGUF", [
              ["llamacpp", "llama.cpp"],
              ["strata-qwen4", "Strata · experimental"],
            ]),
          ) +
          (isStrata()
            ? '<p class="muted">Perfil de ensaio com visão na CPU, KV híbrido e um slot de execução.</p>'
            : setting(
                "Experts na RAM",
                "Camadas com experts em RAM. Atenção e shared experts continuam na GPU.",
                input("cpuLayers", "Camadas com experts na RAM", 0, 40),
              ) +
              setting(
                "Local do KV",
                "VRAM mantém a atenção na GPU. RAM também move seu cálculo para a CPU e pode reduzir muito a velocidade.",
                field("kvLocation", "Local do KV", [
                  ["ram", "RAM do host"],
                  ["vram", "VRAM"],
                ]),
              ))
    }${isStrata() ? "" : setting(
      "Janela de contexto",
      "O limite efetivo será conferido na revisão antes de iniciar.",
      input("context", "Tokens de contexto", 4096, Math.max(r.native_ctx || 0, cfg.context || 0)),
    )}${setting(
      "Visão",
      isVllm()
        ? "A torre multimodal na GPU processa anexos e imagens que o cliente reenvia do histórico."
        : "Encoder na CPU preserva VRAM; o perfil inclui a torre multimodal.",
      field(
        "vision",
        "Visão",
        isStrata()
          ? [["cpu", "CPU"]]
          : [
              ...(isVllm() ? [] : [["cpu", "CPU"]]),
              ["gpu", "GPU"],
              ["none", "Desativada"],
            ],
      ),
    )}${isVllm() && cfg.vision === "gpu" ? setting(
      "Imagens por requisição",
      "Opcional. Deixe em branco para usar o limite nativo do vLLM, incluindo todo o histórico reenviado.",
      input("imageLimit", "Limite de imagens por requisição", 1),
    ) : ""}${setting(
      "Drafter",
      isStrata()
        ? "DFlash2 é um drafter externo, sem trocar o modelo alvo."
        : "MTP usa o drafter do próprio modelo.",
      field(
        "drafting",
        "Drafting",
        isStrata()
          ? [
              ["mtp", "MTP"],
              ["dflash2", "DFlash2"],
            ]
          : [
              ["off", "Desativado"],
              ["mtp", "MTP"],
            ],
      ),
    )}</div><details><summary>Ajustes avançados do runtime</summary><div class="settings">${setting(
      "Formato do KV",
      "Escolha compatível com o runtime selecionado.",
      field(
        "kv",
        "Formato do KV",
        isVllm()
          ? [
              ["nvfp4", "NVFP4 · GPU compacta"],
              ["fp8_e4m3", "FP8 · HiSparse"],
              ["fp8", "FP8"],
              ["auto", "Automático"],
            ]
          : [
              ["q8_0", "Q8_0"],
              ["q4_0", "Q4_0"],
              ["f16", "F16"],
            ],
      ),
    )}${
      isVllm()
        ? setting(
            "Batch de prefill",
            "Tokens por lote de processamento.",
            input("maxBatch", "Batch tokens", 128, 8192),
          ) +
          (cfg.drafting === "mtp"
            ? setting(
                "Tokens por proposta MTP",
                "Mais tokens podem reduzir o número de passos de geração quando o modelo aceita a proposta.",
                input("specTokens", "Tokens por proposta MTP", 1, 8),
              )
            : "") +
          setting(
            "Layout do KV",
            "BLHNC permite comparar a fidelidade do backend com a seleção automática.",
            field("kvLayout", "Layout do KV", [["auto", "Automático"], ["BLHNC", "BLHNC · ensaio"]]),
          ) +
          setting(
            "Engram",
            "Armazenamento da tabela do próprio modelo.",
            field("pleStorage", "Armazenamento Engram", [
              ["disk", "SSD · páginas sob demanda"],
              ["ram", "RAM · tabela residente"],
            ]),
          ) +
          setting(
            "Pool KV em RAM",
            "Capacidade total compartilhada entre os pedidos ativos, em GiB.",
            input("hostPool", "Pool KV em GiB", 10, 32, 0.25),
          )
        : setting(
            "Microbatch",
            "Um lote menor reduz os buffers temporários de prefill.",
            input("ubatch", "Microbatch", 32, 2048),
          ) +
          setting(
            "Cache de experts na GPU",
            "Cache de experts do runtime. Zero mantém o perfil sem cache adicional.",
            input("expertCache", "Cache experts MiB", 0, 8192),
          ) +
          setting(
            "Threads de CPU",
            "Zero permite que o runtime escolha.",
            input("threads", "Threads", 0, 64),
          )
    }</div></details><div class="notice">Este é o perfil configurado. Carregamento, contexto efetivamente disponível e desempenho são verificados na sessão; estimativas não recebem selo de medição.</div>`;
  if (step === 3)
    body = `<div class="eyebrow">VOCÊ CONTROLA A ALOCAÇÃO</div><h1>Uma falha não leva sua VM.</h1><p class="intro">Defina o que acontece durante a sessão. Recuperação, publicação e liberação são decisões separadas.</p><div class="settings">${setting("Se a inicialização falhar", "Preservar permite ajustar e tentar novamente na mesma alocação.", `<select class="field" id="failure-policy"><option value="preserve" ${state.on_start_failure === "preserve" ? "selected" : ""}>Preservar a VM</option><option value="release_created" ${state.on_start_failure === "release_created" ? "selected" : ""}>Liberar VM criada aqui</option></select>`)}${setting("Conexão local", "SSH multiplexado. O endereço e a chave do seu harness continuam iguais.", badge("SSH · loopback", "positive"))}${setting("Publicar via Cloudflare", "Opcional. Chaves próprias, rotacionadas a cada novo túnel.", `<input type="checkbox" class="switch" aria-label="Publicar via Cloudflare" id="public-policy" ${state.public_tunnel ? "checked" : ""}>`)}${setting("Limite de consumo", "No serviço contínuo, o valor é uma referência para acompanhar o uso.", `<input class="field number" id="budget-policy" aria-label="Orçamento em CU" type="number" min="1" value="${state.budget_cu}">`)}${setting("Saldo no início da rodada", "Preencha para usar o consumo medido pelo Colab. Com o campo vazio, o limite usa o histórico local estimado.", `<input class="field number" id="budget-start-balance" aria-label="Saldo inicial em CU" type="number" min="0" step="0.01" value="${state.budget_start_balance_cu ?? ""}">`)}${setting("Manter a VM alocada", "Sem o serviço contínuo, os limites de orçamento e duração continuam valendo.", `<input type="checkbox" class="switch" aria-label="Manter a VM alocada" id="warm-policy" ${state.keep_warm ? "checked" : ""}>`)}${setting("Inatividade", "Minutos sem uso até a liberação automática quando a opção acima estiver desligada.", `<input class="field number" id="idle-policy" aria-label="Inatividade em minutos" type="number" min="1" value="${state.idle_stop_min}">`)}</div><div class="notice">A chave local é persistente. A publicação pública usa outra geração de credenciais e pode falhar sem derrubar o acesso por SSH.</div>`;
  if (step === 4) {
    const w = review?.warning;
    body = `<h1>Revise sua sessão</h1><p class="intro">${replacing ? "A VM atual será liberada e seus arquivos locais serão descartados. O Colab tentará alocar a GPU escolhida após confirmar a liberação." : w?.resume_runtime ? "O Colab vai retomar a inicialização nesta VM, preservando o progresso disponível." : w?.reuse_runtime ? "Este perfil já está em execução. O modelo e o cache permanecem na memória." : state.allocation ? "A VM e seus arquivos serão preservados. O runtime atual será reiniciado com o perfil escolhido." : "A cobrança começa ao iniciar a alocação."}</p><div class="review-head">${badge(isBasalt() ? "Basalt-Ada" : isStrata() ? "Strata" : r.engine)}${badge(contextLabel(w?.context ?? cfg.context))}${badge(state.on_start_failure === "preserve" ? "VM preservada em falhas" : "Liberação automática configurada")}</div>${[
      ["Modelo", `${r.model} · ${r.short}`],
      ["GPU", r.card],
      ["Conexão", `SSH multiplexado · ${base()}`],
      [
        "Memória",
        isVllm()
          ? `${cfg.cpuOffload} GB de pesos em RAM`
          : isBasalt()
            ? `Engram em RAM · pool KV compartilhado K8V5${cfg.diskCacheMiB ? ` · disco ${num(cfg.diskCacheMiB, 0)} MiB` : ""}`
            : !profile()
            ? contextLabel(w?.context ?? cfg.context)
            : `${cfg.cpuLayers} camadas de experts na CPU · KV ${cfg.kvLocation === "ram" ? "RAM" : "VRAM"}`,
      ],
      [
        "Publicação",
        state.public_tunnel ? "Cloudflare opcional" : "Somente acesso local",
      ],
    ]
      .map(
        ([a, b]) =>
          `<div class="summary-row"><span>${a}</span><strong>${esc(b)}</strong></div>`,
      )
      .join(
        "",
      )}<div class="price">${num(w?.cu_per_hour ?? r.cu_per_hour, 2)} <small>CU / hora</small></div><p class="intro" style="margin:0;font-size:12px">${w?.rate_observation || r.rate_observation ? "Última taxa observada nessa GPU; será conferida na alocação." : r.cu_per_hour != null ? "Estimativa inicial. O painel registra a taxa observada na sessão." : "Taxa informada pelo Colab após alocar."}</p>${w?.reuse_runtime ? `<div class="notice">Pronto para usar na VM atual.</div>` : w ? `<div class="notice warn">${esc(w.card)} · ${esc(w.model)} · início estimado em ${num(w.eta_min, 0)} min.<br>${w.replace_endpoint ? `Liberação de ${esc(w.allocation_card)}, seguida de uma nova alocação.` : w.resume_runtime ? "Retomar confere o processo na VM antes de iniciar." : w.reuse_allocation ? "Aplicar reinicia o runtime e preserva a VM." : "Iniciar solicita a GPU ao Colab."} A estimativa de tempo não é uma medição desta sessão.</div>` : ""}<details><summary>Configuração efetiva e revisão</summary><pre class="log">${esc(JSON.stringify(w?.env_overrides || overrides(), null, 2))}</pre></details>`;
  }
  const canStart =
    pair() &&
    !offline &&
    state.colab?.stage === "connected" &&
    (r.gate !== "hf" || state.hf);
  return `<div class="setup-layout">${rail()}<section class="content">${state.allocation ? `<div class="notice" style="margin:0 0 24px"><strong>VM ${esc(state.allocation.session)} · ${esc(state.gpus.find((x) => x.id === allocatedGpu())?.card || "Colab")}</strong><br>${replacing ? "Você selecionou outra GPU. A troca de VM será confirmada na revisão." : "Alterar o modelo ou os ajustes mantém esta VM e sua cobrança."}</div>` : ""}<div class="mobile-step"><span>ETAPA ${step + 1} DE 5</span><div class="mobile-bars">${steps.map((_, i) => `<i class="${i <= step ? "active" : ""}"></i>`).join("")}</div></div>${body}${step === 4 && !canStart ? `<div class="notice warn">${state.colab?.stage !== "connected" ? "Conecte a conta Colab para iniciar." : "O acesso Hugging Face precisa estar disponível no WSL."}<button class="quiet" data-action="auth-check">Verificar conexão</button></div>` : ""}<footer class="actions"><button class="quiet" data-action="back" ${step === 0 ? "hidden" : ""}>← Voltar</button><span class="trailing">${step < 4 ? `<button class="primary" data-action="next" ${busy || (step === 1 && !pair()) ? "disabled" : ""}>${step === 0 && !pair() ? "Escolher GPU" : "Continuar"} <span>→</span></button>` : `<button class="primary" data-action="${wExists() ? "start" : "review"}" ${busy || !canStart ? "disabled" : ""}>${busy ? "Preparando…" : wExists() ? (replacing ? "Liberar VM e trocar GPU" : review?.warning?.reuse_runtime ? "Usar sessão ativa" : state.allocation ? "Aplicar na mesma VM" : "Iniciar sessão") : state.allocation ? "Conferir alterações" : "Conferir alocação"} <span>→</span></button>`}</span></footer></section></div>`;
}
function wExists() {
  return !!review?.warning;
}
function statusText() {
  return (
    {
      idle: "Sem GPU alocada",
      requesting: state?.allocation
        ? "Preparando o próximo runtime"
        : "Solicitando sua GPU",
      uploading: "Sincronizando os arquivos",
      bootstrapping: "Preparando o ambiente",
      loading: "Carregando o modelo",
      ready: "Sua sessão está pronta",
      stopping: "Liberando a alocação",
      stopped: "Alocação encerrada",
      runtime_stopped: "VM pronta para outro runtime",
      runtime_stopping: "Descarregando o modelo",
      failed: state?.allocation
        ? "A sessão precisa de atenção"
        : "O procedimento precisa de atenção",
      attached: "Endpoint conectado",
    }[state?.stage] || "Conferindo estado"
  );
}
function resource(title, used, total, unit) {
  const known = used != null && total;
  const pct = known ? Math.min(100, (used / total) * 100) : 0;
  return `<div class="metric"><div class="row"><span>${title}</span><span>${known ? `${num(used)} / ${num(total)} ${unit}` : "Aguardando leitura"}</span></div><div class="track"><i style="width:${pct}%"></i></div></div>`;
}
function schedulerStats(scheduler) {
  if (!scheduler || scheduler.num_requests_running == null) return "";
  const queries = scheduler.prefix_cache_queries_total;
  const hits = scheduler.prefix_cache_hits_total;
  return `<div class="pair" style="margin-top:18px"><div><small class="muted">Fila do runtime</small><p>${num(scheduler.num_requests_running, 0)} ativos · ${num(scheduler.num_requests_waiting, 0)} aguardando</p></div><div><small class="muted">Reuso de prefixo</small><p>${queries ? num((100 * hits) / queries, 1) + "%" : "—"}</p></div></div>`;
}
function session() {
  const s = state.stage,
    r = recipes().find((r) => r.id === state.selected),
    m = state.machine || {},
    gpu = m.gpu || {},
    ram = m.ram || {},
    disk = m.disk || {},
    events = state.events || [];
  let current = phases.findIndex((p) => p[0] === s);
  if (s === "ready") current = 5;
  if (current < 0) current = 0;
  const endpoint = state.allocation?.endpoint;
  const rc = state.runtime_configuration || {};
  const drafting = rc.VLLM_DRAFTING || rc.LLAMA_DRAFTING;
  const slots =
    rc.VLLM_MAX_NUM_SEQS ||
    rc.LLAMA_PARALLEL ||
    r?.env?.VLLM_MAX_NUM_SEQS ||
    r?.env?.CONCURRENCY ||
    1;
  return `<div class="live-top"><div class="live-title"><div class="eyebrow"><span class="dot ${live() ? "ok" : "warn pulse"}"></span>${live() ? "CONECTADO PELO GATEWAY LOCAL" : "OPERAÇÃO EM ANDAMENTO"} ${badge(r?.card || "Colab")}</div><h1>${statusText()}</h1><div class="review-head" style="margin:12px 0">${badge(`VM ${state.allocation ? "alocada" : "incerta"}`)}${badge(`MTP ${drafting === "mtp" ? "ativo" : drafting || "conferindo"}`)}${badge(`${slots || 1} slot(s) de execução`)}${badge(`${state.active_requests || 0} pedido(s) em andamento`)}</div><p class="intro" style="margin:0">${esc(r?.model || state.live_model || "Colab")} · ${contextLabel(contextOf({ ...r?.env, ...rc }))}${endpoint ? `<br><span class="mono" style="font-size:11px">${esc(state.allocation.session)} / ${esc(endpoint)}</span>` : ""}</p></div><div style="display:flex;gap:10px;flex-wrap:wrap">${live() ? '<button class="primary" data-action="chat">Abrir conversa →</button>' : ""}${state.allocation && ["ready", "failed", "runtime_stopped"].includes(s) ? `<button class="secondary" data-action="configure">Alterar configuração</button>` : ""}${live() ? `<button class="quiet" data-action="runtime-stop">Parar runtime</button>` : ""}<button class="secondary" data-action="reconnect">Reconectar</button>${state.allocation ? '<button class="danger" data-action="stop">Liberar VM</button>' : '<button class="secondary" data-action="abort">Cancelar procedimento</button>'}</div></div><div class="live-grid"><section class="surface"><div class="surface-head"><h2>Uma sessão, do início ao fim</h2>${badge(live() ? "Runtime verificado" : s === "runtime_stopped" ? "Runtime parado · VM alocada" : "Em preparação", live() ? "positive" : "")}</div><details ${live() || s === "runtime_stopped" ? "" : "open"}><summary>Etapas verificadas desta inicialização</summary><div class="timeline">${phases.map(([key, title, caption], i) => `<div class="phase ${i < current ? "done" : i === current ? "current" : ""}"><b>${title}</b><small>${i === 0 && endpoint ? `Sessão ${esc(state.allocation.session)} · ${esc(r?.card || "GPU")}` : i === 1 && s === "uploading" ? esc((state.log_tail || []).at(-1) || caption) : caption}</small></div>`).join("")}</div></details><div class="session-facts"><div><small>Tempo contabilizado</small><b>${duration(state.session_hours * 3600)}</b></div><div><small>Consumo integrado</small><b>${state.session_cu != null ? num(state.session_cu, 3) + " CU" : "—"}</b></div><div><small>Taxa ${state.balance?.assignments === 1 ? "observada" : "estimada"}</small><b>${num(state.balance?.assignments === 1 ? state.balance.rate : r?.cu_per_hour, 2)} <span style="font-size:11px">CU/h</span></b></div></div>${s === "failed" ? `<div class="notice warn">${endpoint ? "A alocação foi preservada. A falha do runtime não comprova encerramento da cobrança." : "A identidade da alocação ainda precisa ser reconciliada."}<br>${esc((state.log_tail || []).filter((l) => l.includes("!!")).at(-1) || "Confira os eventos e tente reconectar.")}<button class="quiet" data-action="configure">Ajustar perfil →</button></div>` : ""}</section><div class="stack"><section class="surface"><div class="surface-head"><h2>GPU, memória e disco</h2><span class="muted" style="font-size:10px">${state.machine_at ? "Leitura " + time(state.machine_at) : "Aguardando telemetria"}</span></div>${resource("VRAM", gpu.used_mib != null ? gpu.used_mib / 1024 : null, gpu.total_mib ? gpu.total_mib / 1024 : null, "GiB")}${resource("RAM", ram.used_gib, ram.total_gib, "GiB")}${resource("Disco", disk.total_gib != null ? disk.total_gib - disk.free_gib : null, disk.total_gib, "GiB")}<div class="pair" style="margin-top:18px"><div><small class="muted">${state.metrics?.prefill != null ? "Prefill" : "Primeiro token"}</small><p style="margin:7px 0 0">${state.metrics?.prefill != null ? num(state.metrics.prefill, 0) : num(state.metrics?.ttft_s, 2)} <small class="muted">${state.metrics?.prefill != null ? "t/s" : "s"}</small></p></div><div><small class="muted">Decode ${state.metrics?.decode_source === "client_observed" ? "· observado" : ""}</small><p style="margin:7px 0 0">${num(state.metrics?.decode)} <small class="muted">t/s</small></p></div></div>${schedulerStats(m.scheduler)}</section><section class="surface"><div class="surface-head"><h2>Seu harness</h2>${badge(live() ? "Autenticado" : "Aguardando", live() ? "positive" : "")}</div>${connection("Base URL", base(), "base")}${connection("Chave local fixa", `${state.local_key?.slice(0, 9) || ""}••••${state.local_key?.slice(-4) || ""}`, "key")}${connection("Modelo", state.live_model || r?.served_id || "Após carregar", "model")}<p class="muted" style="font-size:11px;line-height:1.7;margin:18px 0 0">Endereço e chave persistem entre sessões.<br>Transporte: ${esc(state.transport || "ssh")} · latência ${num(state.link?.latency_ms, 0)} ms.</p></section></div></div><section class="surface" style="margin-top:22px"><div class="surface-head"><h2>O que está acontecendo</h2><button class="quiet" data-action="history">Ver histórico →</button></div><pre class="log">${esc(
    (state.log_tail || [])
      .filter((l) => /^\[(up|restore|serve|fe|bootstrap) /.test(l))
      .slice(-8)
      .join("\n") || "Aguardando os primeiros eventos…",
  )}</pre></section>`;
}
function connection(label, value, kind) {
  return `<div class="connection-row"><span class="muted">${label}</span><span><code>${esc(value)}</code><button class="copy" data-action="copy" data-kind="${kind}" aria-label="Copiar ${label}">Copiar</button></span></div>`;
}
function activityPage() {
  const rows = state.ledger || [];
  return `<div class="page-heading"><div><div class="eyebrow">CONTINUIDADE</div><h1>Histórico e diagnóstico.</h1></div>${badge(`${rows.length} sessões no histórico`)}</div><section class="surface"><div class="surface-head"><h2>Alocações contabilizadas</h2><span class="muted" style="font-size:11px">Estimativas e observações do aplicativo</span></div>${
    rows.length
      ? `<table class="history"><thead><tr><th>Data</th><th>Perfil</th><th>Consumo</th><th>Encerramento</th></tr></thead><tbody>${rows
          .slice()
          .reverse()
          .map(
            (r) =>
              `<tr><td>${new Date(r.start * 1000).toLocaleDateString("pt-BR")}<br><span class="muted">${time(r.start)}</span></td><td>${esc(r.recipe)}</td><td>${num(r.cu, 3)} CU</td><td>${esc(r.reason)}</td></tr>`,
          )
          .join("")}</tbody></table>`
      : '<div class="empty">As sessões e seus receipts vão aparecer aqui.</div>'
  }</section><div class="live-grid" style="margin-top:22px"><section class="surface"><h2 style="font-size:16px">Eventos da operação</h2><div class="event-list">${(state.events || []).map((e) => `<div class="event-line"><time>${time(e.at)}</time><span>${esc(e.kind)}${e.session ? ` · <code>${esc(e.session)}</code>` : ""}${e.reason ? `<br><small class="muted">${esc(e.reason)}</small>` : ""}</span></div>`).join("") || '<div class="empty">Nenhuma operação registrada.</div>'}</div></section><section class="surface"><h2 style="font-size:16px">Log do procedimento</h2><pre class="log">${esc((state.log_tail || []).join("\n"))}</pre></section></div>`;
}
function credentials() {
  return `<div class="page-heading"><div><div class="eyebrow">ACESSO</div><h1>Uma chave para cada contexto.</h1></div></div><div class="live-grid"><section class="surface"><h2 style="font-size:16px">Acesso local</h2><p class="intro" style="font-size:12px;margin-top:14px">Configure uma vez. A mesma chave local funciona após reiniciar o painel, trocar a pasta de estado, reconectar o SSH ou usar outra VM.</p>${connection("Base URL", base(), "base")}${connection("Chave local fixa", `${state.local_key.slice(0, 9)}••••${state.local_key.slice(-4)}`, "key")}${connection("Modelo", state.live_model || recipe()?.served_id || "Após carregar", "model")}</section><section class="surface"><h2 style="font-size:16px">Publicação Cloudflare</h2><p class="intro" style="font-size:12px;margin-top:14px">${state.publication?.url ? esc(state.publication.url) : "Publicação desativada. O acesso local por SSH continua independente."}</p><div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:20px">${state.publication?.url ? `<button class="secondary small" data-action="publication" data-kind="rotate">Novo túnel e chaves</button><button class="quiet" data-action="publication" data-kind="stop">Desativar publicação</button>` : `<button class="secondary small" data-action="publication" data-kind="start" ${!live() ? "disabled" : ""}>Publicar agora</button>`}</div><div class="credential-form"><input class="field" id="key-label" placeholder="Nome da nova chave" aria-label="Nome da nova chave"><button class="primary small" data-action="key-create">Gerar</button></div><div style="margin-top:16px;display:flex;gap:10px"><button class="secondary small" data-action="keys">Atualizar</button><button class="quiet" data-action="default-key">Copiar chave automática</button></div><div class="key-list">${publicKeys?.keys?.map((k) => `<div class="key-item"><div>${esc(k.label)}<small>${esc(k.prefix)}… · ${k.revoked_at ? "Revogada" : "Ativa"}</small></div><button class="quiet" data-action="revoke" data-id="${esc(k.id)}" ${k.revoked_at ? "disabled" : ""}>Revogar</button></div>`).join("") || ""}</div><p class="muted" style="font-size:11px;line-height:1.7">O segredo é copiado uma vez na criação. O painel guarda somente identificação e fingerprint. Novo túnel, nova geração de chaves.</p></section></div>`;
}
function render() {
  if (!state) {
    $("app").innerHTML =
      '<div class="empty">Conectando ao seu control plane…</div>';
    return;
  }
  $("offline").hidden = !offline;
  $("connection-state").innerHTML =
    `<span class="dot ${live() ? "ok" : state.allocation ? "warn" : ""}"></span>${live() ? "Pronto" : state.allocation ? "GPU alocada" : state.colab?.stage === "connected" ? "Colab conectado" : "Colab desconectado"}`;
  $("account").innerHTML =
    `<span class="account-name">${esc((state.colab?.account || "Colab").split("@")[0])}</span><strong>${num(state.balance?.cu, 1)} CU</strong>`;
  document
    .querySelectorAll("[data-nav]")
    .forEach((b) =>
      b.classList.toggle(
        "active",
        b.dataset.nav === view ||
          (b.dataset.nav === "setup" && view === "session"),
      ),
    );
  const app = $("app");
  const conversation = $("conversation");
  const showChat = view === "chat";
  app.hidden = showChat;
  conversation.hidden = !showChat;
  if ($("live-toggle")) $("live-toggle").hidden = !showChat || !live();
  if ($("invite-open")) $("invite-open").hidden = !(showChat && sharedThread && sharedThread === visibleThread);
  renderRoomBar();

  if (!showChat && $("draft-state")) $("draft-state").hidden = true;
  if (showChat) {
    if (live() && !conversation.querySelector("iframe")) {
      const frame = document.createElement("iframe");
      frame.src = sharedThread ? `/?embed=1&live=${sharedThread}#/chat/${sharedThread}` : resumeRoom ? `/?embed=1#/chat/${resumeRoom}` : "/?embed=1";
      frame.title = "Conversa com o modelo ativo";
      frame.allow = "clipboard-write; clipboard-read";
      conversation.replaceChildren(frame);
    } else if (!conversation.hasChildNodes()) {
      conversation.innerHTML =
        '<div class="empty">O chat fica disponível depois que o runtime estiver pronto.<br><button class="secondary" data-action="session" style="margin-top:20px">Acompanhar sessão</button></div>';
    }
    return;
  }
  if(view==="settings"){if(!$("preferences"))app.innerHTML=settingsPage();return;}
  app.innerHTML =
    view === "history"
      ? activityPage()
      : view === "keys"
        ? credentials()
        : view === "session" || (isActive() && view !== "setup")
          ? session()
          : wizard();
}
async function refresh(force = false) {
  const previous = state;
  const wasOffline = offline;
  try {
    const res = await fetch("/control/status", { cache: "no-store" });
    if (!res.ok) throw Error("status");
    const next = await res.json();
    if (
      (!state && next.allocation) ||
      (view === "setup" &&
        state &&
        next.stage !== state.stage &&
        ["requesting", "ready"].includes(next.stage))
    )
      view = "session";
    if (!state && (sharedThread || resumeRoom)) view = "chat";
    else if (!state && initialPanel) view = initialPanel;
    const display = s => typeof s === "string" ? s.replace(/^Qwen4(?=$|[- ])/i, "Gwen") : s;
    next.live_model = next.display_model || display(next.live_model);
    for (const m of next.models || []) m.name = display(m.name);
    for (const r of next.recipes || []) {
      r.model = display(r.model);
      r.served_id = display(r.served_id);
    }
    state = next;
    if(next.gwen_color)chatFrame()?.postMessage({kind:"gwen-color",color:next.gwen_color},location.origin);
    if (uiRevision && next.ui_revision && uiRevision !== next.ui_revision && !busy &&
        !next.active_requests && !document.querySelector("dialog[open]") &&
        !["INPUT","SELECT","TEXTAREA"].includes(document.activeElement?.tagName)) {
      needsReload = true;
      const frame = chatFrame();
      if (frame) frame.postMessage({kind:"collabosm-upgrade"}, location.origin);
      else location.reload();
    }
    if (!cfg.model || !cfg.gpu) {
      const initial =
        recipes().find(
          (r) =>
            r.id ===
            (cfg.recipe ||
              state.selected ||
              state.allocation?.recipe ||
              state.default_recipe),
        ) ||
        recipes().find((r) => r.id === state.default_recipe) ||
        recipes()[0];
      if (initial)
        useRecipe(
          initial,
          state.selected === initial.id
            ? state.runtime_configuration || {}
            : {},
        );
    }
    offline = false;
  } catch {
    offline = true;
  }
  if (
    !force &&
    view === "setup" &&
    previous &&
    wasOffline === offline &&
    previous.colab?.stage === state?.colab?.stage
  )
    return;
  if (
    force ||
    !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)
  )
    render();
}
async function post(path, body = {}) {
  busy = true;
  try {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      toast(
        data.err ||
          data.error?.message ||
          {
            busy: "Uma operação já está em andamento. Acompanhe a sessão antes de aplicar outro perfil.",
            hf_token: "O acesso Hugging Face não está disponível no WSL.",
            budget:
              "O saldo ou o limite configurado não cobre a margem deste perfil.",
            allocation_hardware_mismatch:
              "A VM alocada tem outra GPU. Ajustes de runtime preservam o hardware atual.",
            publication_busy:
              "A publicação está sendo atualizada. Aguarde antes de alterar suas chaves.",
            publication_disabled:
              "Ative uma publicação para gerenciar suas chaves.",
            no_allocation: "Não há VM alocada para esta operação.",
            allocation_changed:
              "A identidade da VM mudou. Atualize o estado antes de liberar.",
          }[data.code] ||
          data.code ||
          "Não foi possível concluir.",
      );
      return data;
    }
    return data;
  } catch {
    toast("O servidor local não respondeu. A VM pode continuar ativa.");
    return null;
  } finally {
    busy = false;
  }
}
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => ($("toast").hidden = true), 5500);
}
async function copy(value) {
  try {
    await navigator.clipboard.writeText(value || "");
    toast("Copiado.");
  } catch {
    toast("O navegador não permitiu copiar.");
  }
}
async function savePolicies() {
  const startBalance = $("budget-start-balance")?.value;
  const p = {
    on_start_failure: $("failure-policy")?.value || state.on_start_failure,
    public_tunnel: $("public-policy")?.checked ?? state.public_tunnel,
    transport: "ssh",
    budget_cu: Number($("budget-policy")?.value || state.budget_cu),
    budget_start_balance_cu: startBalance === undefined ? state.budget_start_balance_cu : startBalance === "" ? null : Number(startBalance),
    keep_warm: $("warm-policy")?.checked ?? state.keep_warm,
    idle_stop_min: Number($("idle-policy")?.value || state.idle_stop_min),
  };
  const result = await post("/control/preferences", p);
  if (result?.ok) {
    await refresh();
    return true;
  }
  return false;
}
document.addEventListener("click", async (event) => {
  const nav = event.target.closest("[data-nav]");
  if (nav) {
    if (nav.tagName === "A" && (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey)) return;
    event.preventDefault();
    view = nav.dataset.nav;
    if (view === "setup" && isActive()) view = "session";
    if (!sharedThread && view !== "chat") {
      window.history.replaceState(null, "", view === "setup" ? "/" : "/shell?panel=" + view);
    }
    render();
    return;
  }
  const button = event.target.closest("[data-action]");
  if (!button || busy) return;
  const action = button.dataset.action;
  if(action==="profile-open"){$("chat-profile").click();return;}
  if(action==="save-prefs"){
    const amount=Number($("pref-cu").value),continuous=$("pref-continuous").checked;
    if(!Number.isFinite(amount)||amount<=0){toast("Escolha uma meta positiva.");return;}
    const notice=$("pref-notice").checked, prefill=$("pref-prefill").checked;
    const changed=amount!==state.budget_cu||continuous!==state.continuous;
    if(changed && !continuous && state.allocation && !confirm("Os limites voltam a valer e a VM pode ser liberada. Continuar?"))return;
    if(changed && !(await post("/control/preferences",{budget_cu:amount,continuous}))?.ok)return;
    localStorage.setItem("gwen.showBudget",notice?"on":"off");
    localStorage.setItem("gwen.prefill",prefill?"on":"off");
    localStorage.removeItem("gwen.noticeClosed");
    await refresh(true);toast("Configurações salvas.");return;
  }
  if (action === "model") {
    if (cfg.model !== button.dataset.value) chooseModel(button.dataset.value);
    render();
    return;
  }
  if (action === "gpu") {
    const id = button.dataset.value;
    if (id !== cfg.gpu) {
      const candidate = recipes().find(
        (r) => r.gpu === id && r.model_id === cfg.model,
      );
      if (candidate) useRecipe(candidate);
      else {
        cfg.gpu = id;
        cfg.recipe = null;
      }
      save();
      review = null;
      render();
    }
    return;
  }
  if (action === "step") {
    if (Number(button.dataset.step) > 1 && !pair()) return;
    if (step === 3 && !(await savePolicies())) return;
    step = Number(button.dataset.step);
    render();
    return;
  }
  if (action === "next") {
    if (step === 1 && !pair()) return;
    if (step === 3 && !(await savePolicies())) return;
    step = Math.min(4, step + 1);
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
    return;
  }
  if (action === "back") {
    step = Math.max(0, step - 1);
    review = null;
    render();
    return;
  }
  if (action === "review") {
    review = await post("/control/select", {
      recipe: cfg.recipe,
      overrides: overrides(),
      replace_endpoint: replacementEndpoint(),
    });
    await refresh(true);
    return;
  }
  if (action === "start") {
    const result = await post("/control/select", {
      recipe: cfg.recipe,
      overrides: overrides(),
      confirm: true,
      replace_endpoint: review?.warning?.replace_endpoint,
    });
    if (result?.ok) {
      view = "session";
      review = null;
    }
    await refresh(true);
    return;
  }
  if (action === "configure") {
    const current = recipes().find(
      (r) => r.id === (state.selected || state.allocation?.recipe),
    );
    if (current) useRecipe(current, state.runtime_configuration || {});
    view = "setup";
    step = 0;
    review = null;
    render();
    return;
  }
  if (["session", "history", "chat"].includes(action)) {
    view = action;
    render();
    return;
  }
  if (action === "auth-check") {
    await post("/control/colab/check");
    await refresh(true);
    return;
  }
  if (action === "reconnect") {
    await post("/control/couple");
    toast("Conferindo alocação, runtime e conexão…");
    return;
  }
  if (action === "runtime-stop") {
    await post("/control/runtime/stop");
    toast("Descarregando o runtime. A VM e os arquivos serão preservados.");
    await refresh(true);
    return;
  }
  if (action === "publication") {
    await post("/control/publication", { action: button.dataset.kind });
    publicKeys = null;
    toast("Atualizando a publicação. O acesso local continua independente.");
    await refresh(true);
    return;
  }
  if (action === "abort") {
    await post("/control/abort");
    await refresh(true);
    return;
  }
  if (action === "stop") {
    if (confirm("Liberar esta VM e encerrar sua alocação?")) {
      await post("/control/stop", {
        expected_endpoint: state.allocation?.endpoint,
      });
      await refresh(true);
    }
    return;
  }
  if (action === "copy") {
    await copy(
      button.dataset.kind === "base"
        ? base()
        : button.dataset.kind === "key"
          ? state.local_key
          : state.live_model || recipe()?.served_id,
    );
    return;
  }
  if (action === "keys" || action === "key-create" || action === "revoke") {
    const data = await post(
      "/control/public-keys",
      action === "key-create"
        ? { label: $("key-label").value || "Harness" }
        : action === "revoke"
          ? { revoke: button.dataset.id }
          : {},
    );
    if (data?.ok) {
      if (data.secret) await copy(data.secret);
      publicKeys = data;
      render();
    }
    return;
  }
  if (action === "default-key") {
    const data = await post("/control/public-default");
    if (data?.secret) await copy(data.secret);
    return;
  }
  if (action === "retry") {
    await refresh(true);
    return;
  }
});
document.addEventListener("change", (event) => {
  const key = event.target.dataset.setting;
  if (!key) return;
  cfg[key] =
    event.target.type === "number"
      ? key === "imageLimit" && event.target.value === "" ? undefined : Number(event.target.value)
      : event.target.value;
  if (key === "memoryProfile")
    cfg.kv = cfg.memoryProfile === "nvfp4" ? "nvfp4" : "fp8_e4m3";
  if (key === "runtimeBackend") {
    cfg.drafting = "mtp";
    cfg.vision = "cpu";
  }
  review = null;
  save();
  render();
});
const identityDialog = $("identity-dialog");
if (identityDialog) {
  let generation = 0, editing = null, saving = false, current;
  const panel = $("identity-content");
  const say = text => { $("identity-message").textContent = text; };
  const date = timestamp => new Date(timestamp).toLocaleString("pt-BR", {dateStyle:"medium",timeStyle:"short"});
  const element = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    return el;
  };
  const action = (label, click, cls="secondary") => {
    const el = element("button",label,cls);
    el.type = "button";
    el.onclick = click;
    return el;
  };
  async function request(path="",body) {
    const options = {cache:"no-store"};
    if (body) Object.assign(options,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const result = await fetch("/control/identity"+path,options);
    if (!result.ok) throw Error(result.status===409 ?
      "Outra versão foi salva. Seu texto continua no editor. Copie o que quiser manter antes de recarregar." :
      result.status===422 ? "Confira o tamanho do texto ou use palavras na busca." :
      "Não foi possível ler ou gravar os dados. Tente novamente.");
    return result.json();
  }
  function leave() {
    if (saving || (editing && editing.value !== current.identity &&
        !window.confirm("Descartar as alterações ainda não salvas?"))) return false;
    editing = null;
    generation++;
    return true;
  }
  function close() {
    if (!leave()) return;
    identityDialog.close();
    panel.replaceChildren();
    current = null;
  }
  identityDialog.addEventListener("cancel",e=>{e.preventDefault();close();});
  $("identity-close").onclick = close;
  window.addEventListener("beforeunload",e=>{
    if (editing && editing.value !== current.identity) {e.preventDefault();e.returnValue=true;}
  });
  async function save(path,body) {
    if (saving) return;
    const field = editing;
    saving=true;
    if (field) field.readOnly=true;
    say("Salvando…");
    try {
      await request(path,body);
    } catch(e) {
      say(e.message);
      return;
    } finally {
      saving=false;
      if (field) field.readOnly=false;
    }
    editing=null;
    await view("identity");
    if (current) say(path==="/edit" || body.approve ? "Identidade salva. Vale a partir da próxima solicitação." : "Proposta arquivada.");
  }
  function edit(text) {
    if (saving) return;
    const field=element("textarea",null,"identity-editor");
    field.setAttribute("aria-label","Texto da identidade compartilhada");
    field.maxLength=12000;
    field.spellcheck=false;
    field.value=text;
    editing=field;
    const count=element("span",null,"identity-meta");
    const apply=action("Salvar identidade",()=>{
      if (window.confirm("Aplicar o texto a todas as instâncias da Gwen? A versão anterior ficará no histórico."))
        void save("/edit",{revision:current.revision,identity:field.value});
    },"primary");
    const update=()=>{
      count.textContent=field.value.length+" / 12.000";
      apply.disabled=!field.value.trim() || field.value.trim()===current.identity || field.value.length>12000;
    };
    field.oninput=update;
    update();
    const footer=element("footer");
    footer.append(count,action("Cancelar",()=>view("identity"),"quiet"),apply);
    panel.replaceChildren(element("p","Texto compartilhado pelo painel e pela API. Use Markdown.","identity-meta"),field,footer);
    say("");
    field.focus();
  }
  function showProposals() {
    if (!current.proposals.length) panel.append(element("p","Nenhuma proposta aguardando sua revisão."));
    for (const p of current.proposals) {
      const row=element("details");
      const footer=element("footer");
      const decide=approve=>{
        if (window.confirm(approve ? "Aplicar esta proposta a todas as instâncias?" : "Arquivar sem aplicar?"))
          void save("/"+encodeURIComponent(p.id),{approve});
      };
      footer.append(action("Recusar",()=>decide(false),"quiet"));
      if (current.revision===p.revision) footer.append(action("Aprovar",()=>decide(true),"primary"));
      else footer.append(element("span","Proposta para uma versão anterior","identity-meta"));
      row.append(element("summary",p.date.slice(0,10)+" · "+p.reason),element("div",p.identity,"identity-text"),footer);
      panel.append(row);
    }
  }
  function expandable(label,path,history=false) {
    const row=element("details");
    const body=element("div",null,"identity-text");
    row.append(label,body);
    row.ontoggle=async()=>{
      if (!row.open || row.dataset.loaded) return;
      body.textContent="Carregando…";
      try {
        const data=await request(path);
        body.textContent=history ? data.identity : data.markdown;
        if (history) row.append(action("Abrir esta versão no editor",()=>edit(data.identity)));
        row.dataset.loaded="1";
      } catch(e) {body.textContent=e.message;}
    };
    return row;
  }
  function notes(ticket) {
    const search=element("form",null,"note-search");
    const field=element("input");
    field.type="search";
    field.maxLength=512;
    field.placeholder="Buscar nas memórias da Gwen";
    field.setAttribute("aria-label",field.placeholder);
    const list=element("div");
    let queryNo=0;
    const run=async(page=0)=>{
      const seq=++queryNo;
      const query=field.value.trim();
      list.replaceChildren(element("p","Buscando…"));
      try {
        const result=await request("/notes?page="+page,{query});
        if (seq!==queryNo || ticket!==generation) return;
        list.replaceChildren(element("p",query ? "Resultados por relevância · BM25" :
          "Mais recentes · "+result.total+" registro(s)","identity-meta"));
        if (!result.matches.length) list.append(element("p",query?"Nenhuma memória encontrada.":"O caderno ainda está vazio."));
        for (const item of result.matches) {
          const label=element("summary",item.title);
          if (item.modified) label.append(element("small",date(item.modified)));
          label.append(element("span",item.excerpt,"note-excerpt"));
          list.append(expandable(label,"/notes/"+item.id));
        }
        const footer=element("footer");
        if (page) footer.append(action("Anteriores",()=>run(page-1)));
        if ((page+1)*20<result.total) footer.append(action("Próximas",()=>run(page+1)));
        list.append(footer);
      } catch(e) {if (seq===queryNo) list.replaceChildren(element("p",e.message));}
    };
    search.onsubmit=e=>{e.preventDefault();void run();};
    field.onsearch=()=>{if (!field.value) void run();};
    search.append(field,element("button","Buscar","primary"),action("Todas",()=>{field.value="";void run();},"quiet"));
    panel.append(search,list);
    void run();
  }
  async function view(tab) {
    if (!leave()) return;
    const ticket=generation;
    say("");
    for (const button of identityDialog.querySelectorAll("[data-gwen-view]"))
      button.setAttribute("aria-pressed",String(button.dataset.gwenView===tab));
    panel.replaceChildren();
    current=null;
    if (tab==="notes") {notes(ticket);return;}
    panel.textContent="Carregando…";
    try {
      const data=await request();
      if (ticket!==generation) return;
      current=data;
      $("proposal-count").textContent=data.proposals.length ? " ("+data.proposals.length+")" : "";
      panel.replaceChildren();
      if (tab==="proposals") {showProposals();return;}
      if (tab==="history") {
        const rows=await request("/history");
        if (ticket!==generation) return;
        panel.append(element("p","Versões arquivadas. Abra uma delas para revisar e editar antes de aplicar.","identity-meta"));
        for (const r of rows) panel.append(expandable(element("summary",date(r.modified)+" · "+
          (r.id.startsWith("gwen-")?"Gwen v0.1 · original":r.id.slice(0,10))),"/history/"+r.id,true));
        return;
      }
      const bar=element("footer");
      bar.append(element("span","Em uso · "+data.revision.slice(0,10),"identity-meta"),
                 action("Editar identidade",()=>edit(data.identity)));
      panel.append(bar,element("div",data.identity,"identity-text"));
    } catch(e) { if (ticket===generation) panel.textContent=e.message; }
  }
  for (const button of identityDialog.querySelectorAll?.("[data-gwen-view]") || [])
    button.onclick=()=>view(button.dataset.gwenView);
  $("gwen-panel").onclick=()=>{identityDialog.showModal();void view("identity");};
}
let workers=[],workersDeadline=0;
function settingsPage() {
  const check=(id,value)=>`<input id="${id}" class="switch" type="checkbox" ${value?"checked":""}>`;
  return `<section id="preferences" class="surface"><div class="eyebrow">GWEN · CONFIGURAÇÕES</div>
    <h1>Sessão e avisos</h1>
    <p class="intro">Consumo registrado de ${num(state.cu_used,2)} CU nesta rodada.</p>
    <div class="settings">
    ${setting("Meta em CU","Em serviço contínuo, a meta ajuda a acompanhar o consumo.",`<input id="pref-cu" aria-label="Meta em CU" class="field number" type="number" min="0.01" step="0.01" value="${state.budget_cu}">`)}
    ${setting("Avisar ao atingir a meta","Mostra um aviso dispensável neste navegador.",check("pref-notice",showBudget()))}
    ${setting("Avisar sobre a primeira resposta","Explica a demora do primeiro processamento após recuperar a GPU.",check("pref-prefill",localStorage.getItem("gwen.prefill")!=="off"))}
    ${setting("Serviço contínuo","Mantém a cobrança além da meta e recupera a sessão após perda da VM. Desligar restaura os limites e pode liberar a GPU.",check("pref-continuous",state.continuous))}
    ${setting("Perfil de conversa","Ajuste seu nome e sua cor.",'<button class="secondary" data-action="profile-open">Editar perfil</button>')}
    </div><footer class="actions"><button class="primary" data-action="save-prefs">Salvar configurações</button></footer>
    </section>`;
}
function showBudget(){return localStorage.getItem("gwen.showBudget")==="on";}
function renderRoomBar(){
  const service=$("gwen-service"),work=$("gwen-working"),bar=$("gwen-live-info");
  if(!service || !work || !bar || !state || !document.body)return;
  let message="";
  if(state.renewal){
    const phase=state.renewal.phase;
    const steps={requesting:"Solicitando outra GPU ao Colab",uploading:"Enviando o ambiente",bootstrapping:"Preparando o runtime",loading:"Carregando a Gwen"};
    const waits={checking:"Conferindo a alocação",lost:"A VM foi encerrada pelo provedor",budget:"Aguardando saldo disponível no Colab",colab_setup:"Confira o login do Colab",reconcile:"Conferindo cobranças antes de solicitar outra GPU",budget_balance_pending:"Aguardando o saldo do Colab"};
    const wait=Math.max(0,Math.ceil(state.renewal.retry_at-Date.now()/1000));
    message=(steps[state.stage] || waits[phase] || "Recuperando a sessão")+
      (steps[state.stage]?" · "+Math.round(state.progress || 0)+"%":wait?" · nova consulta em "+wait+"s":"")+
      " · Seu chat continua aqui.";
  }else if(state.continuous && state.stage==="ready" && state.link?.ok===false)
    message="Reconectando ao runtime · Conferindo a VM antes de pedir outra.";
  else if(localStorage.getItem("gwen.prefill")!=="off" && state.restored_at && Date.now()/1000-state.restored_at < 240)
    message="Gwen disponível · A primeira resposta pode levar mais tempo para processar o histórico.";
  else if(showBudget() && state.continuous && state.cu_left===0)
    message="Referência de CU alcançada · Serviço contínuo ativo. A cobrança continua.";
  const close=$("dismiss-notice");
  const dismissible=message && !state.renewal && (message.startsWith("Referência")||message.startsWith("Gwen disponível"));
  const key=message+":"+state.budget_cu+":"+(state.restored_at||state.allocation?.session);
  if(dismissible && localStorage.getItem("gwen.noticeClosed")===key)message="";
  if(close){
    close.hidden=!dismissible||!message;
    close.onclick=()=>{localStorage.setItem("gwen.noticeClosed",key);renderRoomBar();};
  }
  service.textContent=message;
  if(Date.now()>workersDeadline || view!=="chat" || sharedThread!==visibleThread)workers=[];
  work.replaceChildren();
  for(const w of workers){
    const label=document.createElement("span");
    label.textContent=(w.kind==="human"?w.name:w.handle)+" · "+w.status;
    if(/^#[0-9a-f]{6}$/i.test(w.color))label.style.setProperty("--person",w.color);
    work.append(label);
  }
  bar.hidden=!message && !workers.length;
  document.body.style?.setProperty("--room-bar",bar.hidden?"0px":bar.offsetHeight+"px");
}
let inviteRoom, invitePath, links;
$("invite-open").onclick=async()=>{
  if(!sharedThread||sharedThread!==visibleThread)return;
  const target=inviteRoom=sharedThread;
  const dialog=$("invite-dialog"),note=$("invite-help");
  links=null;
  $("invite-copy").value="";
  $("invite-copy").hidden=$("invite-watch").hidden=$("invite-join").hidden=true;
  $("invite-cloud").hidden=false;
  $("invite-local").disabled=$("invite-cloud").disabled=true;
  note.textContent="Preparando convite…";dialog.showModal();
  try{
    const r=await fetch("/control/live/"+target+"/invite",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
    if(!r.ok||target!==sharedThread)throw Error();
    invitePath=(await r.json()).path;
    $("invite-local").disabled=$("invite-cloud").disabled=false;
    note.textContent="Gere links temporários para convidar outras pessoas pela internet. Compartilhe apenas com quem você confia.";
  }catch{note.textContent="Reconecte a conversa à API para gerar um convite.";}
};
$("invite-close").onclick=()=>$("invite-dialog").close();
$("invite-local").onclick=()=>window.open(invitePath,"_blank","noopener,noreferrer");
$("invite-cloud").onclick=async()=>{
  const room=inviteRoom,note=$("invite-help");
  $("invite-cloud").disabled=true;
  note.textContent="Abrindo um túnel exclusivo para convidados…";
  try{
    const r=await fetch("/control/live/"+room+"/share",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
    if(!r.ok)throw Error();
    if(room!==inviteRoom)return;
    links=await r.json();
    $("invite-watch").hidden=$("invite-join").hidden=false;
    $("invite-cloud").hidden=true;
    note.textContent="O endereço pode levar alguns segundos para abrir. Mantenha a sala conectada. Quem participa pode enviar mensagens à Gwen e acionar suas ferramentas.";
  }catch{
    note.textContent="Não foi possível abrir o túnel. Confira a conexão com a sala e a Cloudflare e tente novamente.";
  }finally{$("invite-cloud").disabled=false;}
};
for (const mode of ["watch","join"]) $("invite-"+mode).onclick=async()=>{
  const field=$("invite-copy");
  field.hidden=true;
  try{
    await navigator.clipboard.writeText(links[mode]);
    $("invite-help").textContent=mode==="watch"?"Link de leitura copiado. Mantenha esta aba aberta.":"Link de participação copiado. Compartilhe apenas com quem você confia e mantenha esta aba aberta.";
  }catch{
    field.value=links[mode];field.hidden=false;field.select();$("invite-help").textContent="Copie o endereço selecionado.";
  }
};
$("invite-revoke").onclick=async()=>{
  if(!inviteRoom)return;
  const r=await fetch("/control/live/"+inviteRoom+"/invite?revoke=true",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
  if(r.ok){links=invitePath=null;$("invite-dialog").close();toast("Acesso dos convidados encerrado.");}
  else $("invite-help").textContent="Falha ao encerrar o acesso. Tente de novo.";
};
const profileDialog = $("profile-dialog");
function paintProfile(){
  let person;
  try{person=JSON.parse(localStorage.getItem("collabosm.profile")||"null");}catch{}
  if(!person?.name || !/^#[0-9a-f]{6}$/i.test(person.color)){
    // Migrate the original operator profile only in browsers that used the previous release.
    const migrated=localStorage.getItem("collabosm-gwen-local-configured")==="1";
    person={name:migrated?"Alefita":"Pessoa",color:"#FF1493"};
    try{localStorage.setItem("collabosm.profile",JSON.stringify(person));}catch{}
  }
  $("chat-profile").textContent=person.name+" ⚙";
  $("chat-profile").style.color=person.color;
  $("profile-name").value=person.name;
  $("profile-color").value=person.color;
  $("profile-continuous").checked=!!state?.continuous;
  $("profile-note").textContent="";
}
if (profileDialog) {
  paintProfile();
  $("chat-profile").onclick=()=>{paintProfile();profileDialog.showModal();};
  $("profile-form").addEventListener("submit",async event=>{
    event.preventDefault();
    const name=$("profile-name").value.trim(),color=$("profile-color").value;
    const note=$("profile-note");
    if(!/^[\p{L}\p{N}][\p{L}\p{N} _.-]{0,31}$/u.test(name)){
      note.textContent="Escolha um nome de até 32 caracteres com letras ou números.";return;
    }
    if(color.slice(0,5).toUpperCase()===(state.gwen_color||"#110E3F").slice(0,5)){note.textContent="Essa cor identifica a Gwen. Escolha outra.";return;}
    const continuous=$("profile-continuous").checked;
    if(continuous!==!!state?.continuous){
      const result=await post("/control/preferences",{continuous});
      if(!result?.ok){note.textContent="Aguarde a operação atual terminar para mudar a política.";return;}
      state.continuous=continuous;
    }
    localStorage.setItem("collabosm.profile",JSON.stringify({name,color}));
    paintProfile();profileDialog.close();
  });
  $("profile-cancel").onclick=()=>profileDialog.close();
  window.addEventListener("storage",e=>{if(e.key==="collabosm.profile"&&!profileDialog.open)paintProfile();});
}
const toggle = $("live-toggle");
const chatFrame = () => $("conversation").querySelector("iframe")?.contentWindow;
let visibleThread;
window.addEventListener("message", event => {
  if (!event.source || event.origin !== location.origin || event.source !== chatFrame()) return;
  if (event.data?.kind === "collabosm-upgrade-ready" && needsReload && !state?.active_requests && !busy && !document.querySelector("dialog[open]")) {
    const url = new URL(location.href);
    if (view === "chat" && event.data.room && !sharedThread) url.searchParams.set("room",event.data.room);
    location.replace(url);
    if (url.href === location.href) location.reload();
    return;
  }
  if (event.data?.kind === "collabosm-draft" && $("draft-state")) {
    const node = $("draft-state");
    node.textContent = event.data.status;
    node.hidden = !event.data.status || view !== "chat";
    clearTimeout(node.hideTimer);
    if (["Rascunho salvo","Rascunho recuperado"].includes(event.data.status))
      node.hideTimer = setTimeout(()=>node.hidden=true,2300);
    return;
  }
  if(event.data?.kind==="gwen-profile-color" && sharedThread && event.data.thread===sharedThread){
    paintProfile();toast("Sua cor estava em uso. Escolhemos outra para esta conversa.");return;
  }
  if(event.data?.kind==="gwen-activity" && sharedThread && event.data.thread===sharedThread){
    workers=event.data.working||[];workersDeadline=Date.now()+5200;renderRoomBar();return;
  }
  if (event.data?.kind !== "collabosm-thread") return;
  visibleThread = event.data.id;
  const on = sharedThread && sharedThread === visibleThread;
  if ($("invite-open")) $("invite-open").hidden = !(view==="chat" && on);
  if (!toggle) return;
  toggle.textContent = on && event.data.typing ? "Sua vez · agentes em espera" :
    on ? (event.data.online ? "API conectada · desligar" : "API aguardando · desligar") : "Conectar API";
  toggle.classList.toggle("active", !!on);
  toggle.disabled = !visibleThread;
});
toggle?.addEventListener("click", () => {
  if (!visibleThread) return;
  sharedThread = sharedThread === visibleThread ? null : visibleThread;
  const url = new URL("/", location.origin);
  if (sharedThread) url.searchParams.set("live", sharedThread);
  else url.searchParams.delete("live");
  window.history.replaceState(null, "", url);
  chatFrame()?.postMessage({kind: "collabosm-share", id: sharedThread}, location.origin);
});
refresh(true);
let pendingRefresh = false;
setInterval(async () => {
  if (pendingRefresh) return;
  pendingRefresh = true;
  try { await refresh(); } finally { pendingRefresh = false; }
}, 2000);
