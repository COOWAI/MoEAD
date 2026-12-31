(() => {
  'use strict';

  /* 1. Interactive Expert Architecture Inspector */
  const EXPERTS = {
    progress: {
      kicker: 'Expert 01 · Longitudinal Efficiency',
      title: 'Progress Expert',
      pill: 'BEV + Ego Status · Agents Isolated',
      desc: 'Focuses exclusively on forward drivable corridors and ego kinematics. Scales candidate waypoints forward into 24 lookahead sampling points (1.0×, 1.15×, 1.30×) and fuses 17-D longitudinal kinematics plus ego status before deformable BEV cross-attention.',
      specs: [
        ['Spatial Probe', '24-pt lookahead (1.0× / 1.15× / 1.30×)'],
        ['Modality Input', 'High-res BEV + 17-D Kin. + Ego Status'],
        ['Router Usage', '31.6% across 12,146 navtest scenes'],
      ],
      metrics: 'Single-Branch 20c Eval · <strong>#1 Ego Progress (85.71, +1.22 vs. Base)</strong> · NC 97.72 · DAC 97.18 · PDMS 89.21',
    },
    turn: {
      kicker: 'Expert 02 · Corridor Geometry',
      title: 'Turn Expert',
      pill: 'BEV Geometry Only · Agents & Status Isolated',
      desc: 'Specializes in curve negotiation and intersection turning. Offsets every waypoint symmetrically along its unit tangent normal by ±1.5 m to form 24 bilateral road-boundary probes, sensing curb clearance without distraction from unrelated traffic.',
      specs: [
        ['Spatial Probe', '24-pt bilateral tangent-normal (±1.5 m)'],
        ['Modality Input', 'High-res BEV Geometry Only'],
        ['Router Usage', '14.3% across 12,146 navtest scenes'],
      ],
      metrics: 'Single-Branch 20c Eval · <strong>Best Single Branch (89.70 PDMS — beats 120c 6-Decoder Ensemble)</strong> · TTC 94.31 · DAC 97.20',
    },
    yield: {
      kicker: 'Expert 03 · Dynamic Traffic Interaction',
      title: 'Yield Expert',
      pill: 'Dynamic Agents + Ego Status · Static BEV Isolated',
      desc: 'Dedicated to deceleration and reactive yielding in cut-ins and merges. Omits static BEV clutter entirely, modulating shared trajectory features with 16-D speed/acceleration kinematics and ego status before attending directly to dynamic agent tokens.',
      specs: [
        ['Attention Target', '30 Dynamic Agent Tokens (BEV-isolated)'],
        ['Modality Input', 'Agent Queries + 16-D Kin. + Ego Status'],
        ['Router Usage', '22.1% across 12,146 navtest scenes'],
      ],
      metrics: 'Single-Branch 20c Eval · <strong>#1 Comfort (99.99)</strong> · PDMS 89.60 · NC 98.16 · DAC 97.27',
    },
    lanechange: {
      kicker: 'Expert 04 · Cascaded Corridor & Gap Check',
      title: 'Lane-Change Expert',
      pill: 'BEV → Agents Two-Stage Cascade',
      desc: 'Couples road geometry with inter-vehicle gap clearance. Stage 1 samples target-corridor BEV features along candidate waypoints; Stage 2 queries dynamic agent tokens conditioned on the corridor representation to identify high-clearance lateral paths.',
      specs: [
        ['Architecture', 'Two-Stage Cascade (BEV Attn → Agent Attn)'],
        ['Modality Input', 'Target Corridor BEV → Dynamic Agents'],
        ['Router Usage', '31.9% across 12,146 navtest scenes'],
      ],
      metrics: 'Single-Branch 20c Eval · <strong>#1 NC (98.33) & #1 DAC (97.54)</strong> · High-clearance corridor fallback',
    },
    shared: {
      kicker: 'Always-Active Anchor · Warm-Started',
      title: 'Shared Diffusion Base',
      pill: 'BEV → Agent → Ego Cascade · 4.23M Params',
      desc: 'Initialized 1-to-1 from the pretrained DiffusionDrive decoder layer (CrossBEV → CrossAgent → CrossEgo → FFN). Because all four behavior experts terminate in zero-initialized linear projections, Epoch-0 behavior matches the pretrained baseline to machine precision (0.00e+00).',
      specs: [
        ['Initialization', '1-to-1 Official DiffusionDrive Warm-Start'],
        ['Routing Policy', 'Always Active + Per-Traj Top-2 Residuals'],
        ['Parallel Output', '6 × 20 = 120 candidates in 1 DDIM rollout'],
      ],
      metrics: 'Single-Branch 20c Eval · <strong>#1 TTC (94.48) & #1 DDC (97.48)</strong> · Conservative safety anchor (89.35 PDMS)',
    },
  };

  const expertTabs = document.querySelectorAll('.expert-tab');
  const expertCard = document.getElementById('expert-detail-card');
  if (expertTabs.length && expertCard) {
    const renderExpert = (key) => {
      const e = EXPERTS[key];
      if (!e) return;
      expertTabs.forEach((btn) => {
        const active = btn.dataset.expert === key;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      });
      expertCard.innerHTML = `
        <div>
          <div class="expert-detail-top">
            <div>
              <p class="section-kicker" style="margin-bottom:4px">${e.kicker}</p>
              <h3>${e.title}</h3>
            </div>
            <span class="expert-pill">${e.pill}</span>
          </div>
          <p class="expert-desc">${e.desc}</p>
        </div>
        <div class="expert-specs">
          ${e.specs.map(([k, v]) => `<div class="expert-spec-box"><span>${k}</span><strong>${v}</strong></div>`).join('')}
        </div>
        <div class="expert-metrics-row">${e.metrics}</div>
      `;
    };
    expertTabs.forEach((btn) => btn.addEventListener('click', () => renderExpert(btn.dataset.expert)));
    renderExpert('progress');
  }

  /* 2. Interactive Closed-Loop Benchmark Chart */
  const METRIC_VIEWS = {
    pdms: {
      desc: 'NAVSIM v1.1 navtest (12,146 scenes) · Higher is better (↑) · All local models share the exact frozen ResNet-34 backbone & 435K Ranker',
      unit: '',
      min: 87.5,
      max: 90.3,
      rows: [
        { label: 'DiffusionDrive (Native 20c)', sub: 'Frozen R34 · local official repro.', val: 88.09 },
        { label: 'DiffusionDrive + Ranker (6-draw)', sub: '120 candidates · repeated sampling', val: 88.80 },
        { label: 'DiffusionDrive + Ranker (1-draw)', sub: '20 candidates · single rollout', val: 88.88 },
        { label: 'External Multi-Expert (6 decoders)', sub: '25.4M decoder params · 120c', val: 89.39 },
        { label: 'Homogeneous MoE (4×FFN)', sub: '13.10M params · AnchorGrad · 120c', val: 89.41 },
        { label: 'MoEAD-20 (Fused + Selector)', sub: '12.56M · 20c · single rollout', val: 89.69, ours: true },
        { label: 'MoEAD-120 (All 6 Branches)', sub: '12.56M · 120c + Selector', val: 89.96, ours: true },
        { label: 'MoEAD (SafeBank-100 · Full)', sub: '3-seed mean 89.98 ± 0.06 · Peak', val: 90.04, ours: true, best: true },
      ],
    },
    dac: {
      desc: 'Drivable Area Compliance (DAC, %) on 12,146 navtest scenes · Higher is better (↑)',
      unit: '%',
      min: 95.5,
      max: 98.0,
      rows: [
        { label: 'DiffusionDrive (Native 20c)', sub: 'Local official reproduction', val: 96.25 },
        { label: 'DiffusionDrive + Ranker (6-draw)', sub: '120 candidates', val: 96.92 },
        { label: 'DiffusionDrive + Ranker (1-draw)', sub: '20 candidates', val: 97.01 },
        { label: 'Homogeneous MoE (4×FFN)', sub: '13.10M params · 120c', val: 97.09 },
        { label: 'External Multi-Expert (6 decoders)', sub: '25.4M decoder params · 120c', val: 97.45 },
        { label: 'MoEAD-20 (Fused + Selector)', sub: '20 candidates', val: 97.46, ours: true },
        { label: 'MoEAD-120 (All 6 Branches)', sub: '120 candidates', val: 97.70, ours: true },
        { label: 'MoEAD (SafeBank-100 · Full)', sub: '+1.47 pp over DiffusionDrive', val: 97.72, ours: true, best: true },
      ],
    },
    ep: {
      desc: 'Ego Progress (EP, %) on 12,146 navtest scenes · Higher is better (↑)',
      unit: '%',
      min: 81.0,
      max: 86.2,
      rows: [
        { label: 'DiffusionDrive (Native 20c)', sub: 'Local official reproduction', val: 82.23 },
        { label: 'DiffusionDrive + Ranker (1-draw)', sub: '20 candidates', val: 84.29 },
        { label: 'DiffusionDrive + Ranker (6-draw)', sub: '120 candidates', val: 84.34 },
        { label: 'External Multi-Expert (6 decoders)', sub: '120 candidates', val: 85.29 },
        { label: 'Homogeneous MoE (4×FFN)', sub: '13.10M params · 120c', val: 85.48 },
        { label: 'MoEAD-20 (Fused + Selector)', sub: '20 candidates', val: 85.52, ours: true },
        { label: 'MoEAD (SafeBank-100 · Full)', sub: '+3.45 pp over DiffusionDrive', val: 85.68, ours: true, best: true },
        { label: 'MoEAD-120 (All 6 Branches)', sub: '120 candidates', val: 85.77, ours: true },
      ],
    },
    fps: {
      desc: 'Single-frame throughput (FPS, batch_size=1) on NVIDIA RTX PRO 6000 · Higher is better (↑)',
      unit: ' FPS',
      min: 0,
      max: 118,
      rows: [
        { label: 'WAM-Diff (8.4B VLA MoE)*', sub: 'Default reduced precision · 26.4 GB VRAM', val: 0.23 },
        { label: 'DriveMoE (3B VLA MoE)*', sub: 'Default reduced precision · 7.6 GB VRAM', val: 3.8 },
        { label: 'DiffusionDrive (5-Draw 100c)', sub: 'Eager FP32 · 36.7 ms · +23.0 ms expansion', val: 27.3 },
        { label: 'MoEAD (SafeBank-100 · Eager)', sub: 'Eager FP32 · 25.5 ms · 322 MB VRAM', val: 39.2, ours: true },
        { label: 'MoEAD-20 (Eager FP32)', sub: 'Eager FP32 · 24.5 ms · 322 MB VRAM', val: 40.9, ours: true },
        { label: 'MoEAD (SafeBank-100 · CUDA Graph)', sub: 'Lossless FP32 Graph · 9.06 ms · 100% parity', val: 110.4, ours: true, best: true },
        { label: 'MoEAD-20 (CUDA Graph FP32)', sub: 'Lossless FP32 Graph · 8.79 ms', val: 113.8, ours: true },
      ],
    },
  };

  const chartEl = document.getElementById('benchmark-chart');
  const descEl = document.getElementById('metric-description');
  const metricBtns = document.querySelectorAll('.segmented button[data-metric]');

  if (chartEl && metricBtns.length) {
    const renderMetric = (key) => {
      const view = METRIC_VIEWS[key];
      if (!view) return;
      metricBtns.forEach((b) => {
        const active = b.dataset.metric === key;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', String(active));
      });
      if (descEl) descEl.textContent = view.desc;
      chartEl.innerHTML = view.rows
        .map((r) => {
          const pct = Math.max(4, Math.min(100, ((r.val - view.min) / (view.max - view.min)) * 100));
          const cls = ['bar-row', r.ours ? 'ours' : '', r.best ? 'best' : ''].filter(Boolean).join(' ');
          const formatted = key === 'fps' ? (r.val < 1 ? r.val.toFixed(2) : r.val.toFixed(1)) : r.val.toFixed(2);
          return `
            <div class="${cls}">
              <div class="bar-label">${r.label}<small>${r.sub}</small></div>
              <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
              <div class="bar-value">${formatted}<small>${view.unit}</small></div>
            </div>
          `;
        })
        .join('');
    };
    metricBtns.forEach((b) => b.addEventListener('click', () => renderMetric(b.dataset.metric)));
    renderMetric('pdms');
  }

  /* 3. Interactive Qualitative Scenario Switcher */
  const SCENES = {
    '1': {
      img: 'assets/scenes/scene-1-left-turn.webp',
      alt: 'Unprotected left turn closed-loop comparison: Human GT, DiffusionDrive, and MoEAD',
      caption: '<strong>01 · Unprotected left turn:</strong> Monolithic DiffusionDrive under-steers toward oncoming traffic, whereas MoEAD leverages bilateral road-boundary sampling (±1.5 m) in its Turn expert to track the target-lane arc smoothly.',
    },
    '2': {
      img: 'assets/scenes/scene-2-cut-in.webp',
      alt: 'Dynamic vehicle cut-in closed-loop comparison: Human GT, DiffusionDrive, and MoEAD',
      caption: '<strong>02 · Dynamic vehicle cut-in:</strong> The agent-focused Yield expert anticipates the neighboring SUV merge early and maintains a clean, conservative longitudinal safety buffer.',
    },
    '3': {
      img: 'assets/scenes/scene-3-narrow-corridor.webp',
      alt: 'Narrow parked-vehicle corridor closed-loop comparison: Human GT, DiffusionDrive, and MoEAD',
      caption: '<strong>03 · Narrow parked-vehicle corridor:</strong> High-clearance lateral candidates from the Lane-Change expert paired with the zero-parameter 0.25 m Safety Check avoid right-curb encroachment.',
    },
    '4': {
      img: 'assets/scenes/scene-4-sharp-right.webp',
      alt: 'Yield-controlled sharp right turn closed-loop comparison: Human GT, DiffusionDrive, and MoEAD',
      caption: '<strong>04 · Yield-controlled sharp right turn:</strong> MoEAD follows the tight intersection geometry cleanly without the inner-curb grazing observed in the monolithic baseline.',
    },
    all: {
      img: 'assets/figures/fig4_qualitative.webp',
      alt: 'Full 2x2 qualitative closed-loop comparison across four urban navtest scenarios',
      caption: '<strong>All four urban navtest scenarios (Figure 4):</strong> Stitched front-view camera images (top) and BEV trajectories (bottom) comparing Human GT, DiffusionDrive, and Ours (MoEAD).',
    },
  };

  const roadBtns = document.querySelectorAll('.road-selector button[data-scene]');
  const qualImg = document.getElementById('qual-image');
  const qualCap = document.getElementById('qual-caption');
  const qualZoom = document.getElementById('qual-zoom');
  const qualAllBtn = document.getElementById('qual-all-btn');
  let activeScene = '1';

  const setScene = (key) => {
    const sc = SCENES[key];
    if (!sc || !qualImg) return;
    activeScene = key;
    qualImg.src = sc.img;
    qualImg.alt = sc.alt;
    if (qualCap) qualCap.innerHTML = sc.caption;
    if (qualZoom) {
      qualZoom.dataset.image = sc.img;
      qualZoom.dataset.alt = sc.alt;
    }
    roadBtns.forEach((b) => {
      const on = b.dataset.scene === key;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    if (qualAllBtn) {
      const isAll = key === 'all';
      qualAllBtn.setAttribute('aria-pressed', String(isAll));
      qualAllBtn.textContent = isAll ? 'Single scene' : 'View 2×2 grid';
    }
  };

  roadBtns.forEach((b) => b.addEventListener('click', () => setScene(b.dataset.scene)));
  if (qualAllBtn) {
    qualAllBtn.addEventListener('click', () => setScene(activeScene === 'all' ? '1' : 'all'));
  }

  /* 4. Image Lightbox Dialog */
  const dialog = document.getElementById('media-dialog');
  const dialogImg = document.getElementById('dialog-image');
  const dialogCap = document.getElementById('dialog-caption');
  const closeBtn = document.getElementById('close-dialog');

  const openLightbox = (src, alt) => {
    if (!dialog || !dialogImg) return;
    dialogImg.src = src;
    dialogImg.alt = alt || '';
    if (dialogCap) dialogCap.textContent = alt || '';
    dialog.showModal();
  };

  document.querySelectorAll('.zoom-button').forEach((btn) => {
    btn.addEventListener('click', () => openLightbox(btn.dataset.image, btn.dataset.alt));
  });
  document.querySelectorAll('img.zoomable').forEach((img) => {
    img.addEventListener('click', () => openLightbox(img.currentSrc || img.src, img.alt));
  });
  if (closeBtn && dialog) {
    closeBtn.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) dialog.close();
    });
  }

  /* 5. Copy-to-Clipboard Helpers (Inference Snippet & BibTeX) */
  const wireCopy = (btnId, sourceId, statusId) => {
    const btn = document.getElementById(btnId);
    const src = document.getElementById(sourceId);
    const status = document.getElementById(statusId);
    if (!btn || !src) return;
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(src.textContent.trim());
        if (status) {
          status.textContent = 'Copied to clipboard.';
          setTimeout(() => { status.textContent = ''; }, 2400);
        }
      } catch {
        if (status) status.textContent = 'Select and copy manually.';
      }
    });
  };
  wireCopy('copy-bibtex', 'bibtex-code', 'bibtex-status');
  wireCopy('copy-infer', 'infer-code', 'infer-status');

  /* 6. Active Nav Highlight on Scroll */
  const navLinks = Array.from(document.querySelectorAll('.site-header nav a[href^="#"]'));
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute('href')))
    .filter(Boolean);

  if (sections.length && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            navLinks.forEach((a) => {
              const match = a.getAttribute('href') === `#${entry.target.id}`;
              if (match) a.setAttribute('aria-current', 'location');
              else a.removeAttribute('aria-current');
            });
          }
        });
      },
      { rootMargin: '-25% 0px -65% 0px' }
    );
    sections.forEach((sec) => io.observe(sec));
  }
})();
